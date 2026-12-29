//! [`CurveAStar`]: a hybrid A* over x, y and heading for a box on a differential drive. It drives
//! straight and on arcs, ahead and back, and turns on the spot, so it finds the way out of a spot
//! with no room for a whole turn and into a door beside a wall, where a planner that only goes
//! straight and turns finds none.
//!
//! The outline is looked at all along every leg, a curved one along its curve, against the points
//! and cells the guard judges and against floor nobody has seen.

mod field;
mod hold;
mod moves;
mod site;
mod straighten;
mod things;

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::check::{non_negative, positive};
use crate::costmap::centre_blocked;
use crate::follow::Limits;
use crate::footprint::{Footprint, Points};
use crate::{Grid, Pose2, wrap_pi};

use super::{Leg, PlanError};
pub use hold::CurveHold;
use moves::{AHEAD, BACK, HEADINGS, LEFT, MOVES, STEP_M, change_s};
use site::Site;
use straighten::{Few, Kind, Straighten, onto};
use things::Stand;

/// The side of a place that holds one state a heading, m.
const PLACE_M: f64 = 0.03;
/// The heading asked for at the goal is turned to from this near, rad: whole steps rarely meet it.
const ONTO_RAD: f64 = 0.3;
/// A search that has looked at so many states and got no nearer is held up at a place that costs more
/// than the way left says, a door it has to turn into: it would first look at all the floor before it.
const STALLED: usize = 1000;
/// Then every other state is the one with the least left, whatever it took to get there, but only so
/// many in all: each takes from the states allowed what a search in turn might need of them.
const ONWARD: usize = 1000;
/// No state.
const NONE: u32 = u32::MAX;

/// What a [`CurveAStar`] plans with.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct CurveParams {
    /// Kept clear, exactly: any room to spare is the caller's to add.
    pub footprint: Footprint,
    pub limits: Limits,
    /// Top speed going back, m/s.
    pub back_m_s: f64,
    /// The most it goes back before it goes ahead or turns, m. Of the ways to a place the search
    /// keeps the fastest, not the one that may still go back: out of a dead end deeper than this,
    /// and too narrow to turn in at all, it finds none.
    pub back_max_m: f64,
    /// What a stop between two legs costs beside braking and speeding up, s.
    pub change_s: f64,
    /// How much longer a way takes near things: `1 + near_weight * cost / 252` times. Of the ways
    /// along the one it finds, by as much again for each of 6, 4 and 2 cm from the outline that
    /// something is within: so a way through a door keeps to its middle.
    pub near_weight: f64,
    /// Over 1 the search runs for the goal and looks at less; the way may then be as much slower
    /// than the best one, and slower still where it is held up on the way and has to run on.
    pub haste: f64,
    /// A search that has made so many states ends. The memory is taken for them, once.
    pub max_states: usize,
}

impl Default for CurveParams {
    fn default() -> Self {
        Self {
            footprint: Footprint::default(),
            limits: Limits::default(),
            back_m_s: 0.1,
            back_max_m: 1.5,
            change_s: 0.0,
            near_weight: 1.0,
            haste: 1.5,
            max_states: 50_000,
        }
    }
}

impl CurveParams {
    /// Refuse a set the planner cannot run.
    pub fn validate(&self) -> Result<(), String> {
        self.footprint.validate()?;
        self.limits.validate()?;
        positive(&[("back_m_s", self.back_m_s)])?;
        non_negative(&[
            ("back_max_m", self.back_max_m),
            ("change_s", self.change_s),
            ("near_weight", self.near_weight),
            ("haste", self.haste),
        ])?;
        if !(1..=10_000_000).contains(&self.max_states) {
            return Err(format!(
                "max_states {} must be in 1..=10000000",
                self.max_states
            ));
        }
        Ok(())
    }
}

/// What a [`CurveAStar`] plans over.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct CurveFloor<'a> {
    /// No part of the outline may be over a [`LETHAL`](crate::costmap::LETHAL) or a
    /// [`NO_INFORMATION`](crate::costmap::NO_INFORMATION) cell, nor off the grid: build it with
    /// [`UnknownPolicy::Forbid`](crate::costmap::UnknownPolicy), or floor nobody has seen is floor.
    pub cost: &'a Grid<u8>,
    /// What the sensors see now, by the cells of `cost`: see
    /// [`Areas::points`](crate::guard::Areas::points), whose rule holds here too.
    pub points: Option<&'a Points>,
    /// Where the base may go back, by the cells of `cost`: no part of the outline over what is
    /// occupied or not seen in this one either. `None`: it never goes back.
    pub back: Option<&'a Grid<u8>>,
}

impl<'a> CurveFloor<'a> {
    /// Cells alone, and no way back.
    pub fn new(cost: &'a Grid<u8>) -> Self {
        Self {
            cost,
            points: None,
            back: None,
        }
    }
}

/// Where a [`CurveAStar`] goes.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct CurveGoal<'a> {
    pub at: (f64, f64),
    /// The heading there, `None` for any.
    pub yaw: Option<f64>,
    /// A way that ends this near will do; it ends on `at` itself where that is clear and no slower.
    /// The search looks at places 3 cm apart: under about 5 cm it may miss a goal it could reach.
    pub within_m: f64,
    pub within_rad: f64,
    /// In place of both, whether a pose will do. `at` and `yaw` still say where to look for one.
    pub accepts: Option<&'a dyn Fn(Pose2) -> bool>,
}

impl std::fmt::Debug for CurveGoal<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CurveGoal")
            .field("at", &self.at)
            .field("yaw", &self.yaw)
            .field("within_m", &self.within_m)
            .field("within_rad", &self.within_rad)
            .field("accepts", &self.accepts.is_some())
            .finish()
    }
}

impl<'a> CurveGoal<'a> {
    /// A place, at any heading.
    pub fn place(at: (f64, f64), within_m: f64) -> Self {
        Self {
            at,
            yaw: None,
            within_m,
            within_rad: 0.05,
            accepts: None,
        }
    }

    /// A place and a heading, to 0.05 rad. NaN is any heading.
    pub fn pose(at: Pose2, within_m: f64) -> Self {
        Self {
            yaw: (!at.theta_rad.is_nan()).then_some(at.theta_rad),
            ..Self::place((at.x_m, at.y_m), within_m)
        }
    }

    /// The first pose that `accepts`, looked for near `at`.
    pub fn first(at: (f64, f64), yaw: Option<f64>, accepts: &'a dyn Fn(Pose2) -> bool) -> Self {
        Self {
            yaw,
            accepts: Some(accepts),
            ..Self::place(at, 0.0)
        }
    }

    /// Whether a way that ends at `pose` is one to this goal.
    pub fn will_do(&self, pose: Pose2) -> bool {
        if let Some(accepts) = self.accepts {
            return accepts(pose);
        }
        (pose.x_m - self.at.0).hypot(pose.y_m - self.at.1) <= self.within_m
            && self
                .yaw
                .is_none_or(|yaw| wrap_pi(yaw - pose.theta_rad).abs() <= self.within_rad)
    }
}

/// No way to the goal, and how near to it the base gets.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CurveUnreached {
    pub error: PlanError,
    /// The search ended at [`CurveParams::max_states`]: there may be a way, and a nearer pose.
    pub gave_up: bool,
    /// `None` when no search began: a start off the grid or on an obstacle, a goal that is not
    /// finite.
    pub nearest: Option<CurveNearest>,
}

/// The pose nearest to a goal of those a [`CurveAStar`] found.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CurveNearest {
    /// The way there, empty where the base already stands on it.
    pub legs: Vec<Leg>,
    pub at: Pose2,
    /// What is left to the goal from there, m.
    pub left_m: f64,
    /// `left_m` is the way for a disc as wide as the base, floor nobody has seen taken for floor.
    /// Otherwise no such way exists and it is the one through the gap that lacks the least. To a goal
    /// that is shut in it is that to the floor nearest to it, and the line from there.
    pub by_way: bool,
}

/// What [`CurveAStar::go_on`] comes back with.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CurveProgress {
    /// Call it again.
    GoesOn,
    Done(Result<Vec<Leg>, CurveUnreached>),
}

/// A state: a pose and how the base came to it.
#[derive(Clone, Copy, Debug)]
struct State {
    x: f64,
    y: f64,
    time_s: f32,
    /// Gone back without a change up to here.
    back_m: f32,
    before: u32,
    heading: u8,
    /// Of the moves, [`MOVES`] onto the goal's heading, or [`FIRST`].
    by: u8,
    /// What it still stands on: see [`site`].
    on: u8,
    is_done: bool,
    /// Done before its turn, as one of the [`ONWARD`]: a cheaper way there still counts.
    is_early: bool,
}

/// In [`State::by`]: the start.
const FIRST: u8 = u8::MAX;

/// A place in the table of states: whose it is, in which plan, and its cheapest state.
#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    key: u64,
    plan: u32,
    state: u32,
}

/// The lists of a search, kept for their allocations.
#[derive(Clone, Debug, Default)]
struct Work {
    states: Vec<State>,
    slots: Vec<Slot>,
    plan: u32,
    /// The lowest first: the time, then the state.
    open: BinaryHeap<Reverse<u64>>,
    /// The same by the time left alone.
    onward: BinaryHeap<Reverse<u64>>,
}

/// What the next [`CurveAStar::go_on`] goes on with.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Stage {
    #[default]
    Idle,
    Search,
    Straighten {
        is_there: bool,
    },
}

/// The planner. Keep it from one plan to the next: it keeps its memory, and takes no more, but for
/// the way it returns, on a map no larger than one it has seen with no more on it, from a start
/// that is clear.
///
/// It is no [`Planner`](super::Planner): that returns points, which cannot say where the base goes
/// back, nor that it has room on the arc and none on the lines beside it.
///
/// ```
/// use nav_rs::Pose2;
/// use nav_rs::costmap::{CostParams, costmap};
/// use nav_rs::footprint::REFERENCE_BOX;
/// use nav_rs::planner::{CurveAStar, CurveFloor, CurveGoal, CurveParams};
/// use nav_rs::sim::room;
///
/// let params = CurveParams { footprint: REFERENCE_BOX, ..CurveParams::default() };
/// let cost = CostParams { footprint: REFERENCE_BOX, ..CostParams::default() };
/// let map = costmap(&room(6.0, 0.05, &[]), &cost);
/// let mut planner = CurveAStar::new(params);
/// let goal = CurveGoal::place((2.0, 1.0), 0.1);
/// let legs = planner.plan(&CurveFloor::new(&map), Pose2::default(), &goal).unwrap();
/// assert!(goal.will_do(legs.last().unwrap().to()));
/// ```
#[derive(Clone, Debug)]
pub struct CurveAStar {
    params: CurveParams,
    site: Site,
    work: Work,
    straighten: Straighten,
    stage: Stage,
    /// The fastest way found that ends with a few legs onto the goal: its state, those legs and
    /// what all of it takes, s.
    last: Option<(u32, Few, f64)>,
    /// States looked at since such an end was tried.
    since: usize,
    /// The state nearest to the goal and what is left from it, m.
    best: (u32, f64),
    /// States looked at since the last that got nearer, and whether they ever were [`STALLED`].
    held: usize,
    is_stalled: bool,
    /// How many it has looked at before their turn.
    early: usize,
    gave_up: bool,
}

impl CurveAStar {
    pub fn new(params: CurveParams) -> Self {
        // The start is a state whatever the limit.
        let n = params.max_states.max(1);
        let work = Work {
            states: Vec::with_capacity(n),
            slots: vec![Slot::default(); (2 * n).next_power_of_two()],
            plan: 0,
            open: BinaryHeap::with_capacity(n),
            onward: BinaryHeap::with_capacity(n),
        };
        Self {
            site: Site::new(&params),
            params,
            work,
            straighten: Straighten::default(),
            stage: Stage::Idle,
            last: None,
            since: 0,
            best: (0, 0.0),
            held: 0,
            is_stalled: false,
            early: 0,
            gave_up: false,
        }
    }

    pub fn params(&self) -> &CurveParams {
        &self.params
    }

    /// How many states the last search has made.
    pub fn states(&self) -> usize {
        self.work.states.len()
    }

    /// The whole search in one call: the way from `start` to `goal`, or how near it gets. The way
    /// is empty where the start will do.
    ///
    /// A start that touches something, or stands partly on floor nobody has seen, may leave it by
    /// the rule of the guard, driving, and gets no nearer to it.
    pub fn plan(
        &mut self,
        floor: &CurveFloor,
        start: Pose2,
        goal: &CurveGoal,
    ) -> Result<Vec<Leg>, CurveUnreached> {
        self.begin(floor, start, goal)?;
        loop {
            if let CurveProgress::Done(end) = self.go_on(goal, usize::MAX) {
                return end;
            }
        }
    }

    /// Read the map for a search in slices, which [`CurveAStar::go_on`] then makes. The floor is
    /// copied: it may change meanwhile, and what comes out is to be looked at on the new one.
    ///
    /// Refused as off the grid too where the points, or the floor to go back over, are not by the
    /// cells of the map.
    pub fn begin(
        &mut self,
        floor: &CurveFloor,
        start: Pose2,
        goal: &CurveGoal,
    ) -> Result<(), CurveUnreached> {
        self.stage = Stage::Idle;
        let refuse = |error| {
            Err(CurveUnreached {
                error,
                gave_up: false,
                nearest: None,
            })
        };
        let place = |g: &Grid<u8>| (g.origin_x, g.origin_y, g.res, g.width, g.height);
        let cost = floor.cost;
        let here = cost.at_xy(start.x_m, start.y_m);
        let is_fit = cost.res > 0.0
            && start.theta_rad.is_finite()
            && floor.points.is_none_or(|p| p.fits(cost))
            && floor.back.is_none_or(|b| place(b) == place(cost));
        let Some(here) = here.filter(|_| is_fit) else {
            return refuse(PlanError::StartOffGrid);
        };
        if centre_blocked(here) {
            return refuse(PlanError::StartInLethal);
        }
        let yaw = goal.yaw.unwrap_or(start.theta_rad);
        if !(goal.at.0.is_finite() && goal.at.1.is_finite() && yaw.is_finite()) {
            return refuse(PlanError::GoalOffGrid);
        }
        let on = self.site.read(floor, start, goal, &self.params);
        self.work.clear();
        self.gave_up = false;
        (self.last, self.since) = (None, 0);
        (self.held, self.is_stalled, self.early) = (0, false, 0);
        let left_m = self.site.left_m(start.x_m, start.y_m).unwrap_or(0.0);
        self.best = (0, left_m);
        self.work.push(
            self.site.key(start.x_m, start.y_m, 0),
            State {
                x: start.x_m,
                y: start.y_m,
                time_s: 0.0,
                back_m: 0.0,
                before: NONE,
                heading: 0,
                by: FIRST,
                on,
                is_done: false,
                is_early: false,
            },
            0.0,
        );
        self.stage = Stage::Search;
        Ok(())
    }

    /// Look at `states` more states of the search begun, for the same `goal`, and come back. What
    /// comes out at the end is what [`CurveAStar::plan`] returns. Without a search begun it is a
    /// refusal, [`PlanError::NoPath`] with no nearest pose.
    pub fn go_on(&mut self, goal: &CurveGoal, states: usize) -> CurveProgress {
        let mut left = states.max(1);
        while left > 0 {
            match self.stage {
                Stage::Idle => {
                    return CurveProgress::Done(Err(CurveUnreached {
                        error: PlanError::NoPath,
                        gave_up: false,
                        nearest: None,
                    }));
                }
                Stage::Search => {
                    left -= 1;
                    self.look(goal);
                }
                Stage::Straighten { is_there } => {
                    let goal = is_there.then_some(goal);
                    if !self
                        .straighten
                        .go_on(&self.site, &self.params, goal, &mut left)
                    {
                        continue;
                    }
                    self.stage = Stage::Idle;
                    let legs = self.straighten.legs(&self.site, &self.params);
                    return CurveProgress::Done(if is_there {
                        Ok(legs)
                    } else {
                        Err(self.unreached(legs))
                    });
                }
            }
        }
        CurveProgress::GoesOn
    }

    fn unreached(&self, legs: Vec<Leg>) -> CurveUnreached {
        // Straightened, the way ends at the same place at any heading.
        let at = legs.last().map_or(self.pose(self.best.0), Leg::to);
        CurveUnreached {
            error: self.site.why(),
            gave_up: self.gave_up,
            nearest: Some(CurveNearest {
                legs,
                at,
                left_m: self.best.1,
                by_way: self.site.by_way(),
            }),
        }
    }

    /// Where the search in hand, or the last one, began.
    fn from(&self) -> (f64, f64) {
        let first = self.work.states.first();
        first.map_or((f64::NAN, f64::NAN), |s| (s.x, s.y))
    }

    fn pose(&self, state: u32) -> Pose2 {
        let s = &self.work.states[state as usize];
        Pose2 {
            x_m: s.x,
            y_m: s.y,
            theta_rad: self.site.headings.rad(usize::from(s.heading)),
        }
    }

    /// Take the most promising state and look at every move from it.
    fn look(&mut self, goal: &CurveGoal) {
        self.held += 1;
        self.is_stalled |= self.held >= STALLED;
        let onward = (self.is_stalled && self.early < ONWARD && self.held.is_multiple_of(2))
            .then(|| self.work.onward.pop())
            .flatten();
        let Some(Reverse(next)) = onward.or_else(|| self.work.open.pop()) else {
            return self.end_best();
        };
        // It is worth no more than what is found already.
        if let Some((state, _, all_s)) = self.last
            && onward.is_none()
            && f64::from(f32::from_bits((next >> 32) as u32)) >= all_s
        {
            return self.end(state, true);
        }
        let i = next as u32;
        let from = &mut self.work.states[i as usize];
        if std::mem::replace(&mut from.is_done, true) {
            return;
        }
        from.is_early = onward.is_some();
        self.early += usize::from(from.is_early);
        let from = *from;
        let at = self.pose(i);
        if goal.will_do(at) {
            self.last = None;
            return self.end(i, true);
        }
        self.try_onto(goal, i, &from, at);
        let heading = usize::from(from.heading);
        let (sin, cos) = self.site.headings.sin_cos(heading);
        let stand = Stand {
            x: from.x,
            y: from.y,
            sin,
            cos,
        };
        let backs =
            self.site.goes_back() && f64::from(from.back_m) + STEP_M <= self.params.back_max_m;
        if from.on != 0 {
            self.site.come_to(stand, from.on);
        }
        for m in AHEAD..MOVES {
            if (BACK..LEFT).contains(&m) && !backs {
                continue;
            }
            let there = self.site.step(at, stand, from.on, m);
            let to = self.site.headings.turned(heading, self.site.moves[m].turns);
            let time_s = self.site.moves[m].time_s;
            if let Some((x, y, on)) = there {
                self.reach(i, &from, m, (x, y, to), on, time_s);
            }
        }
        if goal.yaw.is_none() || heading == HEADINGS {
            return;
        }
        // As the search has it from its beginning: that is what the leg then turns to.
        let by = wrap_pi(self.site.headings.rad(HEADINGS) - at.theta_rad);
        if by.abs() > 1e-6 && by.abs() < ONTO_RAD && self.site.turns(stand, from.on, by) {
            let time_s = by.abs() / self.params.limits.w_max;
            let there = (from.x, from.y, HEADINGS);
            self.reach(i, &from, MOVES, there, from.on, time_s);
        }
    }

    /// Note the state a clear move leads to, where no cheaper one is.
    fn reach(
        &mut self,
        before: u32,
        from: &State,
        by: usize,
        (x, y, heading): (f64, f64, usize),
        on: u8,
        time_s: f64,
    ) {
        let site = &self.site;
        let Some(left_m) = site.left_m(x, y) else {
            return;
        };
        let change = if from.by == FIRST {
            0.0
        } else {
            change_s(site.kind(usize::from(from.by)), site.kind(by), &self.params)
        };
        let near = site.near(x, y, site.headings.sin_cos(heading));
        let time_s = from.time_s + (change + time_s * near) as f32;
        let key = site.key(x, y, site.headings.bin(heading));
        if !self.work.is_cheaper(key, time_s) {
            return;
        }
        if self.work.states.len() >= self.params.max_states {
            self.gave_up = true;
            return self.end_best();
        }
        let is_back = (BACK..LEFT).contains(&by);
        let state = State {
            x,
            y,
            time_s,
            back_m: if is_back {
                from.back_m + STEP_M as f32
            } else {
                0.0
            },
            before,
            heading: heading as u8,
            by: by as u8,
            on,
            is_done: false,
            is_early: false,
        };
        let yaw = self.site.headings.rad(heading);
        let rest_s = self.params.haste * self.site.rest_s(x, y, yaw, left_m, &self.params);
        let i = self.work.push(key, state, rest_s as f32);
        if left_m < self.best.1 {
            self.best = (i, left_m);
            self.held = 0;
        }
    }

    /// From the state at hand, the last legs onto the goal. The farther off it is the more seldom:
    /// they are longer then, and more is in their way.
    fn try_onto(&mut self, goal: &CurveGoal, state: u32, from: &State, at: Pose2) {
        self.since += 1;
        let far_m = (at.x_m - goal.at.0).hypot(at.y_m - goal.at.1);
        if from.on & site::LEAVES != 0 || (self.since as f64) < far_m / STEP_M {
            return;
        }
        self.since = 0;
        let before: Option<Kind> = (from.by != FIRST).then(|| self.site.kind(usize::from(from.by)));
        let so_far_s = f64::from(from.time_s);
        let most_s = self.last.map_or(f64::INFINITY, |l| l.2) - so_far_s;
        if let Some((legs, legs_s)) = onto(&self.site, &self.params, before, at, goal, most_s) {
            self.last = Some((state, legs, so_far_s + legs_s));
        }
    }

    /// Nothing more to look at, or no room for it: what has been found.
    fn end_best(&mut self) {
        match self.last {
            Some((state, ..)) => self.end(state, true),
            None => self.end(self.best.0, false),
        }
    }

    /// The search is over: the way to state `last` goes on to be straightened.
    fn end(&mut self, last: u32, is_there: bool) {
        self.straighten.clear();
        if let Some((_, legs, _)) = &self.last {
            for leg in legs.all().iter().rev() {
                self.straighten.put_before(*leg, false);
            }
        }
        let mut i = last;
        while self.work.states[i as usize].by != FIRST {
            let s = self.work.states[i as usize];
            let from = self.pose(s.before);
            let leg = match self.site.moves.get(usize::from(s.by)) {
                Some(m) => m.leg(from),
                None => Leg::turn(from, wrap_pi(self.pose(i).theta_rad - from.theta_rad)),
            };
            // A leg begun on something is not looked at again: it is judged by other rules.
            let is_held = self.work.states[s.before as usize].on & site::LEAVES != 0;
            self.straighten.put_before(leg, is_held);
            i = s.before;
        }
        self.straighten.begin();
        self.stage = Stage::Straighten { is_there };
    }
}

impl Work {
    fn clear(&mut self) {
        self.states.clear();
        self.open.clear();
        self.onward.clear();
        self.plan = self.plan.wrapping_add(1);
        if self.plan == 0 {
            self.slots.fill(Slot::default());
            self.plan = 1;
        }
    }

    /// The slot of `key`, or the free one where it goes. There are twice as many as states.
    fn slot(&self, key: u64) -> usize {
        let last = self.slots.len() - 1;
        let mixed = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut i = (mixed >> 32) as usize & last;
        while self.slots[i].plan == self.plan && self.slots[i].key != key {
            i = (i + 1) & last;
        }
        i
    }

    fn is_cheaper(&self, key: u64, time_s: f32) -> bool {
        let slot = &self.slots[self.slot(key)];
        if slot.plan != self.plan {
            return true;
        }
        let old = &self.states[slot.state as usize];
        (!old.is_done || old.is_early) && time_s < old.time_s
    }

    fn push(&mut self, key: u64, state: State, rest_s: f32) -> u32 {
        let i = self.states.len() as u32;
        let slot = self.slot(key);
        self.slots[slot] = Slot {
            key,
            plan: self.plan,
            state: i,
        };
        self.states.push(state);
        // Floats that are not negative order like their bits.
        let worth = |s: f32| Reverse(u64::from(s.to_bits()) << 32 | u64::from(i));
        self.open.push(worth(state.time_s + rest_s));
        self.onward.push(worth(rest_s));
        i
    }
}
