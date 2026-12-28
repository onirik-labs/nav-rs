//! [`SpinAStar`]: A* over cells and headings for a box on a differential drive, which goes
//! straight and turns on the spot. Every heading and every turn is checked with the whole
//! outline, so a way out of a tight spot made of short legs and part turns is found where a
//! whole turn does not fit.

mod cells;
mod mask;
mod way;

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::costmap::centre_blocked;
use crate::follow::{FollowParams, Limits};
use crate::footprint::Footprint;
use crate::guard::{GuardParams, TRIM_MARGIN_RAD, arc_hit, spare};
use crate::{Grid, Pose2, wrap};

use super::astar::{price, snap_goal};
use super::check::{box_hits, escape_ok, segment_cells};
use super::turning::LEAD_MAX_M;
use super::{PlanError, PlanOpts, Planner, clear, plan, simplify};
use cells::{Cells, HEADINGS, Prices, STEPS, ToGoal, entry, gap_rad, heading_rad};
pub(crate) use mask::both_ways;
use mask::{BIN_RAD, Bins, blocked_at};
use way::Way;

/// A leg this close to the heading the base already holds needs no turn on the spot. Half the
/// margin a turn is swept with ([`TRIM_MARGIN_RAD`]).
pub(crate) const LEG_YAW_TOL_RAD: f64 = TRIM_MARGIN_RAD / 2.0;

/// How far off the start, in cells each way, a first straight leg may end after a turn: as far as
/// the longest step.
const JOIN_CELLS: isize = 2;

/// Rounding room on the outline: it only blocks more.
const EPS_M: f64 = 1e-9;

/// In [`Node::from`]: the step before was the first straight leg.
const JOINED: u8 = u8::MAX;

/// A [`Planner`] for a box that turns on the spot and drives straight, and never backwards: each
/// vertex of the path is where it stops and turns, each leg is driven facing along it. Sixteen
/// headings, whose steps end on cell centres.
///
/// The goal's heading is honoured: the last turn onto it must be clear too, though it costs
/// nothing. NaN means that any heading will do. A start less than half a cell from the goal gives
/// the start twice, as a navigator takes one point for no path.
///
/// It keeps its working memory, and what it read of the map while the map stays the same: keep
/// the planner from one plan to the next. A circle turns freely, so for one it is [`plan`],
/// [`simplify`]d.
#[derive(Clone, Debug)]
pub struct SpinAStar {
    /// [`PlanOpts::max_expansions`] counts a cell once per heading.
    pub opts: PlanOpts,
    /// What a turn costs beside a metre: the time it takes, at the top speed.
    pub limits: Limits,
    /// Kept free ahead of where a leg ends, metres: see [`SpinAStar::guarded_by`].
    run_on_m: f64,
    /// See [`SpinAStar::nearest_by_way`].
    half_width_m: Option<f64>,
    map: Option<Map>,
    work: Work,
}

/// No plan to the goal, and how near to it the base can get.
#[derive(Clone, Debug, PartialEq)]
pub struct Unreached {
    pub error: PlanError,
    /// `None` when no search ended: a start off the grid or in an obstacle, a goal that is not
    /// finite, a circular base, more than [`PlanOpts::max_expansions`].
    pub nearest: Option<Nearest>,
}

/// The spot nearest to a goal that the base can reach at some heading: in a straight line, or by the
/// way left from there ([`SpinAStar::nearest_by_way`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Nearest {
    /// The way there, the start twice when the base already stands on it.
    pub path: Vec<(f64, f64)>,
    /// From its end to the goal in a straight line, metres.
    pub short_m: f64,
}

/// A cell at one heading, reached along it.
#[derive(Clone, Copy, Debug, Default)]
struct Node {
    g: f32,
    /// The cheapest a base may face this heading here by a turn, its stop left out: what is left
    /// of it to turn for a state no cheaper than this.
    spun: f32,
    /// The plan that wrote it: an older one's is not there.
    plan: u32,
    /// The heading the base arrived with on the cell before, or [`JOINED`].
    from: u8,
    closed: bool,
}

/// A first straight leg from the exact start to a cell's centre.
#[derive(Clone, Copy, Debug)]
struct Join {
    cell: usize,
    bearing: f64,
    g: f32,
}

/// What holds from one plan to the next while the map does.
#[derive(Clone, Debug)]
struct Map {
    cells: Cells,
    prices: Prices,
    to_goal: ToGoal,
}

/// What a [`SpinAStar`] knows of each cell at each heading while it plans, 256 bytes a cell: far the most of what it
/// holds. Planners that take turns can do with one: see [`SpinAStar::with_table`].
#[derive(Clone, Debug, Default)]
pub struct SpinTable {
    nodes: Vec<Node>,
    /// The newest plan that wrote in it.
    plan: u32,
}

/// One plan's lists, kept for their allocations.
#[derive(Clone, Debug, Default)]
struct Work {
    table: SpinTable,
    open: BinaryHeap<Reverse<u64>>,
    joins: Vec<Join>,
    /// Per cell, the headings the base can reach there, and past [`HEADINGS`] bits those among
    /// them not looked at yet.
    reach: Vec<u32>,
    way: Way,
    path: Vec<(f64, f64)>,
}

/// Every spot and heading the base can drive to from one start.
#[derive(Clone, Debug)]
pub(super) struct Reached {
    joins: Vec<Join>,
    reach: Vec<u32>,
}

/// The state a search goes to and its distance to the goal.
#[derive(Clone, Copy, Debug)]
struct Spot {
    off_m: f64,
    /// `None`: the start.
    cell: Option<usize>,
}

impl SpinAStar {
    pub fn new(opts: PlanOpts, limits: Limits) -> Self {
        Self {
            opts,
            limits,
            run_on_m: 0.0,
            half_width_m: None,
            map: None,
            work: Work::default(),
        }
        .guarded_by(&GuardParams::default(), &FollowParams::default())
    }

    /// For a base that `guard` judges and a follower with `follow` drives, where those are not the
    /// defaults. The guard sweeps a base at a crawl so far ahead that what is nearer to the end of
    /// a leg would hold it short of there, so no leg ends as near to anything.
    pub fn guarded_by(mut self, guard: &GuardParams, follow: &FollowParams) -> Self {
        let v = follow.v_min;
        self.run_on_m = v * (v / self.limits.a_lin + guard.extra_horizon_s + guard.sample_s);
        self
    }

    /// Take for nearest the spot with the shortest way left to the goal, not the shortest line: the
    /// way for a disc of `half_width_m`, over floor seen or not, round what is occupied. With the
    /// body's own half width, no padding, the base ends at the door it cannot plan through and not
    /// at the wall beside the goal. Where no spot has such a way, it is the straight line again.
    pub fn nearest_by_way(mut self, half_width_m: f64) -> Self {
        self.half_width_m = Some(half_width_m);
        self
    }

    /// Lets `plan` use `table` in place of the planner's own, which then stays empty. What it answers does not depend on
    /// what is in there.
    pub fn with_table<T>(&mut self, table: &mut SpinTable, plan: impl FnOnce(&mut Self) -> T) -> T {
        std::mem::swap(&mut self.work.table, table);
        let answer = plan(self);
        std::mem::swap(&mut self.work.table, table);
        answer
    }

    /// The outline a leg is driven with: what may stand no nearer to its end is ahead of its nose.
    pub(super) fn legs_outline(&self) -> Footprint {
        self.opts.footprint.run_on(self.run_on_m)
    }

    /// Searches begun so far.
    #[cfg(test)]
    pub(super) fn searches(&self) -> u32 {
        self.work.table.plan
    }

    #[cfg(test)]
    fn table_bytes(&self) -> usize {
        self.work.table.nodes.capacity() * size_of::<Node>()
    }

    /// Where a plan just refused with [`PlanError::NoPath`] looked, which was everywhere. Taken:
    /// the next plan writes over it.
    pub(super) fn take_reached(&mut self) -> Reached {
        Reached {
            joins: std::mem::take(&mut self.work.joins),
            reach: std::mem::take(&mut self.work.reach),
        }
    }

    /// Whether a plan from the same start on the same map drives to the cell of `to` and turns onto
    /// its heading there.
    pub(super) fn gets_to(&self, reached: &Reached, to: Pose2) -> bool {
        let Some(cells) = self.map.as_ref().map(|m| &m.cells) else {
            return false;
        };
        let Some((x, y)) = cells.cost.cell_of(to.x_m, to.y_m) else {
            return false;
        };
        let i = y * cells.cost.width + x;
        let blocked = cells.blocked(i);
        let onto = |yaw| arrives(&blocked, yaw, to.theta_rad);
        (0..HEADINGS).any(|k| reached.reach[i] >> k & 1 == 1 && onto(heading_rad(k)))
            || reached.joins.iter().any(|j| j.cell == i && onto(j.bearing))
    }

    /// [`Planner::plan`], which on a refusal also says how near to the goal the base can get. The
    /// same search answers both. The nearest spot is not a plan to the goal: whether to drive
    /// there is the caller's choice.
    pub fn plan_or_nearest(
        &mut self,
        cost: &Grid<u8>,
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, Unreached> {
        let none = |error| Unreached {
            error,
            nearest: None,
        };
        let (from, to) = ((start.x_m, start.y_m), (goal.x_m, goal.y_m));
        let fp = self.opts.footprint;
        if fp.is_circle() {
            return plan(cost, from, to, &self.opts)
                .map(|p| simplify(&p, cost, &fp))
                .map_err(none);
        }
        let here = cost.at_xy(from.0, from.1);
        let Some(here) = here.filter(|_| cost.res > 0.0 && start.theta_rad.is_finite()) else {
            return Err(none(PlanError::StartOffGrid));
        };
        if centre_blocked(here) {
            return Err(none(PlanError::StartInLethal));
        }
        if !(to.0.is_finite() && to.1.is_finite()) {
            return Err(none(PlanError::GoalOffGrid));
        }
        let legs_fp = self.legs_outline();
        let map = read(&mut self.map, cost, legs_fp, self.opts.cost_weight);
        self.work.table.clear(cost.data.len());
        self.work.joins.clear();
        let mut run = Run {
            start,
            goal,
            fp,
            turns_fp: spare(fp, cost),
            legs_fp,
            opts: self.opts,
            turn_rate_m: self.limits.v_max / self.limits.w_max,
            // Braking to a stop and speeding up again, and the same for the turn itself.
            stop_m: self.limits.v_max
                * (self.limits.v_max / self.limits.a_lin + self.limits.w_max / self.limits.a_ang),
            target: (0, 0),
            cells: &mut map.cells,
            prices: &map.prices,
            to_goal: &mut map.to_goal,
            work: &mut self.work,
        };
        run.join();
        let (nearest, spot) = run.reachable();
        // A spot on the grid may do for a goal off it, but nothing is known of the way on from there.
        let spot = spot.filter(|_| cost.cell_of(to.0, to.1).is_some());
        if let Some(spot) = spot {
            return run
                .way_to(spot, true)
                .ok_or_else(|| none(PlanError::NoPath));
        }
        let tol = self.opts.goal_tolerance_m;
        let by_way = self
            .half_width_m
            .and_then(|r| run.nearest_by_way(r))
            .unwrap_or(nearest);
        let error = if cost.cell_of(to.0, to.1).is_none() {
            PlanError::GoalOffGrid
        } else if snap_goal(cost, to.0, to.1, tol).is_none() {
            PlanError::GoalInLethal
        } else if run.work.joins.is_empty() || nearest.off_m <= tol {
            // No way off the start, or the goal reached and no turn onto its heading.
            PlanError::TurnBlocked
        } else {
            PlanError::NoPath
        };
        Err(Unreached {
            error,
            nearest: run.way_to(by_way, false).map(|path| {
                let end = *path.last().expect("a path has a point");
                Nearest {
                    path,
                    short_m: (end.0 - to.0).hypot(end.1 - to.1),
                }
            }),
        })
    }
}

impl Planner for SpinAStar {
    fn plan(
        &mut self,
        cost: &Grid<u8>,
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, PlanError> {
        self.plan_or_nearest(cost, start, goal).map_err(|u| u.error)
    }
}

/// Whether an outline driven straight from `a` to `b`, facing along it, stays off every occupied cell.
/// A box is looked at once per box length and at the end, so nothing passes under it unseen; of a hull
/// everything that each piece of the way covers.
fn drive_clear(cost: &Grid<u8>, fp: &Footprint, a: (f64, f64), b: (f64, f64)) -> bool {
    let Some([x_min_m, x_max_m, ..]) = fp.bounds() else {
        return true;
    };
    // Rounding room: a path check that looks more often finds nothing on the very edge either.
    let sure = fp.grown(EPS_M);
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let long = dx.hypot(dy);
    let n = (long / (x_max_m - x_min_m)).ceil().max(1.0);
    let (sure, looks) = match fp {
        Footprint::Hull(_) => (sure.run_on(long / n), n as usize - 1),
        _ => (sure, n as usize),
    };
    (0..=looks).all(|k| {
        let t = k as f64 / n;
        let (x, y) = (a.0 + t * dx, a.1 + t * dy);
        sure.first_hit(cost, x, y, dy.atan2(dx)).is_none()
    })
}

/// Whether a base facing `yaw` where `blocked` are the headings it may not hold may turn onto `to`,
/// NaN for any.
fn arrives(blocked: &Bins, yaw: f64, to: f64) -> bool {
    to.is_nan()
        || wrap(to - yaw).abs() <= LEG_YAW_TOL_RAD
        || both_ways(yaw, to)
            .into_iter()
            .any(|by| !blocked.meets(&Bins::turn(yaw, by, TRIM_MARGIN_RAD)))
}

/// Take the map, the outline and the price of cost, keeping what still holds.
fn read<'a>(
    held: &'a mut Option<Map>,
    cost: &Grid<u8>,
    fp: Footprint,
    cost_weight: f64,
) -> &'a mut Map {
    let res = cost.res;
    let prices = Prices::new(res, cost_weight);
    if held
        .as_ref()
        .is_none_or(|m| m.cells.table.fp != fp || m.cells.table.res != res)
    {
        *held = None;
    }
    let map = held.get_or_insert_with(|| Map {
        cells: Cells::new(fp, res),
        prices: prices.clone(),
        to_goal: ToGoal::default(),
    });
    if map.cells.read(cost) || map.prices != prices {
        map.to_goal.forget();
        map.prices = prices;
    }
    map
}

impl SpinTable {
    /// Ready for a plan over `cells` cells.
    fn clear(&mut self, cells: usize) {
        let n = cells * HEADINGS;
        let held = self.nodes.capacity();
        if n > held || held > 2 * n {
            // Nothing in it is of use to the next plan: the old one goes first, and no copy is made. A map that grows by
            // a row fits in the rest.
            self.nodes = Vec::new();
            self.nodes.reserve_exact(n + n / 8);
        }
        self.nodes.resize(n, Node::default());
        self.plan = self.plan.wrapping_add(1);
        if self.plan == 0 {
            self.nodes.fill(Node::default());
            self.plan = 1;
        }
    }

    /// Node `s` of this plan, blank when it was not there.
    fn node(&mut self, s: usize) -> &mut Node {
        let plan = self.plan;
        let n = &mut self.nodes[s];
        if n.plan != plan {
            *n = Node {
                g: f32::INFINITY,
                spun: f32::INFINITY,
                plan,
                ..Node::default()
            };
        }
        n
    }
}

/// One plan.
struct Run<'a> {
    start: Pose2,
    goal: Pose2,
    fp: Footprint,
    /// What a turn is swept with: [`spare`].
    turns_fp: Footprint,
    /// What a leg is driven with: [`Footprint::run_on`].
    legs_fp: Footprint,
    opts: PlanOpts,
    /// Metres driven in the time of a radian turned...
    turn_rate_m: f64,
    /// ...and in the time a stop for a turn takes.
    stop_m: f64,
    /// The cell the search goes to.
    target: (usize, usize),
    cells: &'a mut Cells,
    prices: &'a Prices,
    to_goal: &'a mut ToGoal,
    work: &'a mut Work,
}

impl Run<'_> {
    fn off_goal(&self, (x, y): (f64, f64)) -> f64 {
        (x - self.goal.x_m).hypot(y - self.goal.y_m)
    }

    /// The first straight legs: one turn from the start's own heading, then to a cell's centre. A
    /// base that may not turn has those ahead of its nose, and one on an obstacle leaves it as
    /// [`plan`] does.
    fn join(&mut self) {
        let (at, yaw) = ((self.start.x_m, self.start.y_m), self.start.theta_rad);
        let (fp, turns_fp, legs_fp) = (self.fp, self.turns_fp, self.legs_fp);
        let (cost, rate) = (&self.cells.cost, &self.prices.rate);
        let (cx, cy) = cost.cell_of(at.0, at.1).expect("the start is on the grid");
        let blocked = blocked_at(&fp, cost, at.0, at.1);
        let pressed = box_hits(cost, &fp, at.0, at.1, yaw) || !clear(cost.at(cx, cy));
        // The guard's own sweep where the bins, up to one wider at each end, leave it open.
        let turns = |by: f64| {
            !blocked.meets(&Bins::turn(yaw, by, TRIM_MARGIN_RAD))
                || !blocked.meets(&Bins::turn(yaw, by, TRIM_MARGIN_RAD - 2.0 * BIN_RAD))
                    && arc_hit(&turns_fp, cost, at.0, at.1, yaw, by, by).is_none()
        };
        // `None`: the straight way to that cell is blocked, not only the turn.
        let mut join = |x: usize, y: usize, turn: bool| -> Option<()> {
            let q = cost.center(x, y);
            let bearing = (q.1 - at.1).atan2(q.0 - at.0);
            let by = wrap(bearing - yaw);
            let g = if by.abs() <= LEG_YAW_TOL_RAD {
                0.0
            } else if turn {
                let by = both_ways(yaw, bearing).into_iter().find(|&by| turns(by))?;
                self.stop_m + self.turn_rate_m * by.abs()
            } else {
                return Some(());
            };
            let ok = if pressed {
                let on = fp.pressed(cost, at.0, at.1, bearing);
                clear(cost.at(x, y))
                    && !box_hits(cost, &legs_fp, q.0, q.1, bearing)
                    && segment_cells(cost, at, q).all(|c| c.is_some_and(|c| !centre_blocked(c)))
                    && escape_ok(cost, &fp, &on, at, q, bearing)
            } else {
                segment_cells(cost, at, q).all(|c| c.is_some_and(clear))
                    && drive_clear(cost, &legs_fp, at, q)
            };
            if !ok {
                // Farther on, a base on an obstacle may have left it.
                return pressed.then_some(());
            }
            let (mut sum, mut n) = (0.0, 0.0);
            for c in segment_cells(cost, at, q).flatten() {
                sum += rate[usize::from(c)];
                n += 1.0;
            }
            let len = (q.0 - at.0).hypot(q.1 - at.1) as f32;
            self.work.joins.push(Join {
                cell: y * cost.width + x,
                bearing,
                g: g as f32 + len * sum / n,
            });
            Some(())
        };
        let on = |x: usize, y: usize| x < cost.width && y < cost.height;
        for dy in -JOIN_CELLS..=JOIN_CELLS {
            for dx in -JOIN_CELLS..=JOIN_CELLS {
                let (x, y) = (cx.wrapping_add_signed(dx), cy.wrapping_add_signed(dy));
                if (dx, dy) != (0, 0) && on(x, y) {
                    join(x, y, true);
                }
            }
        }
        let (s, c) = yaw.sin_cos();
        let mut last = (cx, cy);
        for k in 0..=(2.0 * LEAD_MAX_M / cost.res) as usize {
            let d = k as f64 * cost.res / 2.0;
            let Some((x, y)) = cost.cell_of(at.0 + d * c, at.1 + d * s) else {
                break;
            };
            let far = JOIN_CELLS as usize;
            if (x, y) == last || x.abs_diff(cx) <= far && y.abs_diff(cy) <= far {
                continue;
            }
            last = (x, y);
            if join(x, y, false).is_none() {
                break;
            }
        }
    }

    /// Whether the base, facing `yaw` where `blocked` are the headings it may not hold, may turn
    /// onto the goal's.
    fn arrives(&self, blocked: &Bins, yaw: f64) -> bool {
        arrives(blocked, yaw, self.goal.theta_rad)
    }

    /// Whether a spot this far from the goal, in `cell`, will do for it.
    fn will_do(&self, off_m: f64, cell: usize) -> bool {
        let (x, y) = self.cells.xy(cell);
        off_m <= self.opts.goal_tolerance_m
            || self.cells.cost.cell_of(self.goal.x_m, self.goal.y_m) == Some((x, y))
    }

    /// The spot nearest to the goal of all the base can reach, and the nearest that will do for
    /// the goal, its heading included. A flood over cells, a bit per heading: which spot it is
    /// costs far less than the cheapest way to every one. The cells nearest to the goal go first,
    /// so a goal that can be reached ends it early.
    fn reachable(&mut self) -> (Spot, Option<Spot>) {
        const ALL: u32 = (1 << HEADINGS) - 1;
        let at = (self.start.x_m, self.start.y_m);
        let mut nearest = Spot {
            off_m: self.off_goal(at),
            cell: None,
        };
        let mut goal = None;
        let start_cell = self.cells.cost.cell_of(at.0, at.1);
        let (sx, sy) = start_cell.expect("the start is on the grid");
        if self.will_do(nearest.off_m, sy * self.cells.cost.width + sx) {
            let blocked = blocked_at(&self.fp, &self.cells.cost, at.0, at.1);
            if self.arrives(&blocked, self.start.theta_rad) {
                goal = Some(nearest);
            }
        }
        // Within half a cell of the goal is being there.
        let half = self.cells.cost.res / 2.0;
        let off = |a: f64, b: f64| (a - b).abs() <= half;
        if goal.is_some() && off(at.0, self.goal.x_m) && off(at.1, self.goal.y_m) {
            return (nearest, goal);
        }
        self.work.reach.clear();
        self.work.reach.resize(self.cells.cost.data.len(), 0);
        self.work.open.clear();
        for i in 0..self.work.joins.len() {
            let j = self.work.joins[i];
            // Its own bearing is a state too, though none of the sixteen may be reached from it.
            let off_m = self.off_goal(self.cells.center(j.cell));
            let blocked = self.cells.blocked(j.cell);
            let spot = Spot {
                off_m,
                cell: Some(j.cell),
            };
            if off_m < nearest.off_m {
                nearest = spot;
            }
            if self.will_do(off_m, j.cell)
                && goal.is_none_or(|g: Spot| off_m < g.off_m)
                && self.arrives(&blocked, j.bearing)
            {
                goal = Some(spot);
            }
            for k in 0..HEADINGS {
                if self.join_turn(&blocked, j.bearing, k).is_some() {
                    self.reach(j.cell, k);
                }
            }
        }
        while let Some(Reverse(key)) = self.work.open.pop() {
            let i = key as u32 as usize;
            let new = self.work.reach[i] >> HEADINGS;
            if new == 0 {
                continue;
            }
            let turns = self.cells.free(i) >> HEADINGS;
            // Every heading a turn leads to from those; bit `k` of `turns` joins `k` and `k + 1`.
            let mut all = self.work.reach[i] & ALL | new;
            loop {
                let up = (all & turns) << 1;
                let down = (all >> 1 | all << (HEADINGS - 1)) & turns;
                let more = all | (up | up >> HEADINGS | down) & ALL;
                if more == all {
                    break;
                }
                all = more;
            }
            let mut fresh = all & !(self.work.reach[i] & ALL);
            self.work.reach[i] = all;
            let off_m = self.off_goal(self.cells.center(i));
            let spot = Spot {
                off_m,
                cell: Some(i),
            };
            if off_m < nearest.off_m {
                nearest = spot;
            }
            if self.will_do(off_m, i) && goal.is_none_or(|g| off_m < g.off_m) {
                let blocked = self.cells.blocked(i);
                let faced = |k: usize| fresh >> k & 1 == 1;
                if (0..HEADINGS).any(|k| faced(k) && self.arrives(&blocked, heading_rad(k))) {
                    goal = Some(spot);
                    let (gx, gy) = (self.goal.x_m, self.goal.y_m);
                    if self.cells.cost.cell_of(gx, gy) == Some(self.cells.xy(i)) {
                        break;
                    }
                }
            }
            while fresh != 0 {
                let k = fresh.trailing_zeros() as usize;
                fresh &= fresh - 1;
                if self.cells.drives(i, k) {
                    self.reach(self.cells.along(i, STEPS[k]), k);
                }
            }
        }
        (nearest, goal)
    }

    /// Of the spots [`Run::reachable`] found, the one with the shortest way left to the goal for a
    /// disc of `half_width_m`; `None` when no way leads there from any.
    fn nearest_by_way(&mut self, half_width_m: f64) -> Option<Spot> {
        let cost = &self.cells.cost;
        let goal = (self.goal.x_m, self.goal.y_m);
        self.work.way.flood(cost, goal, half_width_m);
        let at = (self.start.x_m, self.start.y_m);
        let (sx, sy) = cost.cell_of(at.0, at.1)?;
        let start = (sy * cost.width + sx, None);
        let joins = self.work.joins.iter().map(|j| (j.cell, Some(j.cell)));
        let reach = self.work.reach.iter().enumerate();
        let reached = reach.filter(|(_, r)| **r != 0).map(|(i, _)| (i, Some(i)));
        let left = |(i, cell)| Some((self.work.way.from(i)?, i, cell));
        let (_, i, cell) = std::iter::once(start)
            .chain(joins)
            .chain(reached)
            .filter_map(left)
            .min_by(|a, b| a.0.total_cmp(&b.0))?;
        Some(Spot {
            off_m: self.off_goal(self.cells.center(i)),
            cell,
        })
    }

    /// Note heading `k` at cell `i` as reached, if the box may hold it there.
    fn reach(&mut self, i: usize, k: usize) {
        let had = self.work.reach[i];
        if (had | had >> HEADINGS) >> k & 1 == 1 || self.cells.free(i) >> k & 1 == 0 {
            return;
        }
        self.work.reach[i] |= 1 << (HEADINGS + k);
        if had >> HEADINGS == 0 {
            let off = self.off_goal(self.cells.center(i)) as f32;
            self.work.open.push(entry(off, i as u32));
        }
    }

    /// The turn from a first leg's bearing to heading `k` at its end, `None` when neither way
    /// round is clear.
    fn join_turn(&self, blocked: &Bins, bearing: f64, k: usize) -> Option<f64> {
        let to = heading_rad(k);
        if wrap(to - bearing).abs() <= LEG_YAW_TOL_RAD {
            return Some(0.0);
        }
        both_ways(bearing, to)
            .into_iter()
            .find(|&by| !blocked.meets(&Bins::turn(bearing, by, TRIM_MARGIN_RAD)))
    }

    /// The cheapest way to `spot`, onto the goal's heading there if asked. `None` past
    /// [`PlanOpts::max_expansions`].
    fn way_to(&mut self, spot: Spot, onto_heading: bool) -> Option<Vec<(f64, f64)>> {
        let Some(target) = spot.cell else {
            return Some(vec![(self.start.x_m, self.start.y_m); 2]);
        };
        self.to_goal.aim(self.cells, target);
        self.target = self.cells.xy(target);
        let blocked = self.cells.blocked(target);
        let nodes = self.work.table.nodes.len();
        self.work.open.clear();
        for i in 0..self.work.joins.len() {
            let j = self.work.joins[i];
            if let Some(left) = self.to_goal.from(self.cells, self.prices, j.cell) {
                let state = (nodes + i) as u32;
                self.work.open.push(entry(j.g + left, state));
            }
        }
        for _ in 0..=self.opts.max_expansions {
            let (state, cell, yaw, g) = loop {
                let state = self.work.open.pop()?.0 as u32 as usize;
                if state >= nodes {
                    let j = self.work.joins[state - nodes];
                    break (state, j.cell, j.bearing, j.g);
                }
                let n = &mut self.work.table.nodes[state];
                if !n.closed {
                    n.closed = true;
                    break (state, state / HEADINGS, heading_rad(state % HEADINGS), n.g);
                }
            };
            if cell == target && (!onto_heading || self.arrives(&blocked, yaw)) {
                self.path_to(state);
                return Some(self.smooth(onto_heading));
            }
            if state < nodes {
                self.expand(cell, state % HEADINGS, g);
            } else {
                self.expand_join(cell, yaw, g);
            }
        }
        None
    }

    /// The turns left at least, facing heading `k` at `cell`: none when the target lies on the
    /// ray ahead, else one stop and the angle to the target's bearing. A way whose legs all lie
    /// closer to `k` than that cannot end up on that bearing.
    fn turns_left(&self, cell: usize, k: usize) -> f32 {
        let ((x, y), (tx, ty)) = (self.cells.xy(cell), self.target);
        let (dx, dy) = (tx as isize - x as isize, ty as isize - y as isize);
        let (sx, sy) = STEPS[k];
        let (along, across) = (dx * sx + dy * sy, dy * sx - dx * sy);
        if across == 0 && along >= 0 {
            return 0.0;
        }
        let angle = (across as f64).atan2(along as f64).abs();
        // Short of it by the rounding, so the bound never exceeds a turn's own sum of gaps.
        ((self.stop_m + self.turn_rate_m * angle) * (1.0 - 1e-6)) as f32
    }

    /// Straight on, and a turn to every heading the base can turn to followed by the step along
    /// it. A turn that ends in another turn is one longer turn, so no state is needed for it.
    fn expand(&mut self, cell: usize, k: usize, g: f32) {
        self.step(cell, k, g, k as u8);
        if !self.spin(cell, k, g) {
            return;
        }
        let turns = self.cells.free(cell) >> HEADINGS;
        for left in [true, false] {
            let (mut at, mut by) = (k, 0.0);
            for _ in 1..HEADINGS {
                let gap = if left {
                    at
                } else {
                    (at + HEADINGS - 1) % HEADINGS
                };
                by += gap_rad(gap);
                at = if left { (at + 1) % HEADINGS } else { gap };
                // Past a heading another state turned to for less, the rest is less from there too.
                let g = g + (self.turn_rate_m * by) as f32;
                if turns >> gap & 1 == 0 || !self.spin(cell, at, g) {
                    break;
                }
                self.step(cell, at, g + self.stop_m as f32, k as u8);
            }
        }
    }

    /// Note a turn to heading `k` of `cell` for `g`, its stop left out. `false` when one no
    /// dearer was.
    fn spin(&mut self, cell: usize, k: usize, g: f32) -> bool {
        let n = self.work.table.node(cell * HEADINGS + k);
        let less = g < n.spun;
        if less {
            n.spun = g;
        }
        less
    }

    /// The same from a first leg's end, whose bearing is none of the sixteen.
    fn expand_join(&mut self, cell: usize, yaw: f64, g: f32) {
        let blocked = self.cells.blocked(cell);
        for k in 0..HEADINGS {
            if let Some(by) = self.join_turn(&blocked, yaw, k) {
                let turn = if by == 0.0 {
                    0.0
                } else {
                    self.stop_m + self.turn_rate_m * by.abs()
                };
                self.step(cell, k, g + turn as f32, JOINED);
            }
        }
    }

    /// One step along heading `k` out of `cell`, faced already at cost `g`.
    fn step(&mut self, cell: usize, k: usize, g: f32, from: u8) {
        let cells = &mut *self.cells;
        if !cells.drives(cell, k) || cells.free(cell) >> k & 1 == 0 {
            return;
        }
        let to = cells.along(cell, STEPS[k]);
        if cells.free(to) >> k & 1 == 0 {
            return;
        }
        let g = g + self.prices.step(k, cells.cost.data[to]);
        let s = to * HEADINGS + k;
        let n = self.work.table.node(s);
        if n.closed || n.g <= g {
            return;
        }
        (n.g, n.from) = (g, from);
        // A dead end is not looked into.
        if let Some(left) = self.to_goal.from(self.cells, self.prices, to) {
            let f = g + left + self.turns_left(to, k);
            self.work.open.push(entry(f, s as u32));
        }
    }

    /// Write the way to state `s`: the start, every spot it turns on, the end.
    fn path_to(&mut self, mut s: usize) {
        let mut path = std::mem::take(&mut self.work.path);
        path.clear();
        let nodes = self.work.table.nodes.len();
        if s >= nodes {
            path.push(self.cells.center(self.work.joins[s - nodes].cell));
        } else {
            path.push(self.cells.center(s / HEADINGS));
        }
        while s < nodes {
            let k = s % HEADINGS;
            let from = self.work.table.nodes[s].from;
            let (dx, dy) = STEPS[k];
            let cell = self.cells.along(s / HEADINGS, (-dx, -dy));
            if usize::from(from) != k {
                path.push(self.cells.center(cell));
            }
            if from == JOINED {
                break;
            }
            s = cell * HEADINGS + usize::from(from);
        }
        path.push((self.start.x_m, self.start.y_m));
        path.reverse();
        self.work.path = path;
    }

    /// The path found with straight legs over its corners where they are clear, by the rule of
    /// [`simplify`], and so are the turns at both their ends. One `to_goal` ends on the goal
    /// itself, not on a cell's centre by it, where that is as clear.
    fn smooth(&self, to_goal: bool) -> Vec<(f64, f64)> {
        let (cost, fp, path) = (&self.cells.cost, &self.turns_fp, &self.work.path);
        let goal = (self.goal.x_m, self.goal.y_m);
        let last = path.len() - 1;
        let price = |a, b| price(cost, self.opts.cost_weight, a, b);
        let add = |a: Option<(f64, u8)>, b: Option<(f64, u8)>| {
            a.zip(b).map(|(a, b)| (a.0 + b.0, a.1.max(b.1)))
        };
        let bearing = |a: (f64, f64), b: (f64, f64)| (b.1 - a.1).atan2(b.0 - a.0);
        let turns = |at: (f64, f64), from: f64, to: f64| {
            to.is_nan()
                || wrap(to - from).abs() <= LEG_YAW_TOL_RAD
                || both_ways(from, to)
                    .into_iter()
                    .any(|by| arc_hit(fp, cost, at.0, at.1, from, by, by).is_none())
        };
        let mut out = Vec::with_capacity(path.len());
        out.push(path[0]);
        let (mut i, mut yaw) = (0, self.start.theta_rad);
        while i < last {
            let a = path[i];
            // The leg as found, which is clear: the turn onto it was looked at with the leg before.
            let mut best = (i + 1, path[i + 1]);
            let mut run = Some((0.0, 0));
            for j in i + 1..=last {
                run = add(run, price(path[j - 1], path[j]));
                let whole = (j == last && to_goal).then(|| (goal, add(run, price(path[j], goal))));
                let corner = (j > i + 1).then_some((path[j], run));
                for (b, run) in [whole, corner].into_iter().flatten() {
                    let to = bearing(a, b);
                    let next = match path.get(j + 1) {
                        Some(&n) => bearing(b, n),
                        None if to_goal => self.goal.theta_rad,
                        None => f64::NAN,
                    };
                    if price(a, b)
                        .zip(run)
                        .is_some_and(|(p, run)| p.1 <= run.1 || p.0 <= run.0 + 1e-9)
                        && drive_clear(cost, &self.legs_fp, a, b)
                        && turns(a, yaw, to)
                        && turns(b, to, next)
                    {
                        best = (j, b);
                        break;
                    }
                }
            }
            out.push(best.1);
            yaw = bearing(a, best.1);
            i = best.0;
        }
        out
    }
}

#[cfg(test)]
mod tests;
