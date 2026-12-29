//! The [`Explorer`]: one exploration from its first goal to its end.

use super::floor::like;
use super::{Ahead, Known, Offer, Strategy, Ways, is_free, known_free};
use crate::check::positive;
use crate::{Grid, Pose2, wrap};

/// Added to the time of every goal: to stop, look and set off again, s.
const SETTLE_S: f64 = 1.0;
/// Of the spots with the most gain for their straight-line time, so many are routed in one step
/// and judged by the time their path takes. A plan over a 20 m map takes a tenth of a second and
/// more, one that fails as long: five hold up the caller's loop for about half a second at worst.
const TRIES: usize = 5;
/// A goal this near one that has shown nothing, and within [`Strategy::same_rad`] of its heading,
/// would show nothing too.
const SAME_M: f64 = 0.25;
/// A base this near a target is there: a planner may end a path as far off as its tolerance, and the
/// follower stops short of that by its own.
const THERE_M: f64 = 0.35;

/// On a way over unseen floor the next goal is looked for this far before the one in hand, m, so
/// that the base need not slow for it, and so often, s: each look is a few plans.
const ROLL_M: f64 = 1.0;
const ROLL_S: f64 = 1.0;
/// With a target a view is taken from no more than this much farther from it than the base has been, m:
/// a camera looks over the floor right before it.
const BACK_M: f64 = 1.0;

/// The base, what a goal must show, and the budget.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct ExplorerParams {
    /// Known free floor the base needs round it to turn in place, m: its outline's
    /// `circumscribed_m`.
    pub clearance_m: f64,
    /// How fast it drives, m/s, and turns, rad/s: what a goal costs.
    pub v_mps: f64,
    pub w_radps: f64,
    /// A goal expected to show less is not set, and one that has shown less is not set again, m2.
    pub least_gain_m2: f64,
    /// A goal still running after this long is given up, s.
    pub goal_max_s: f64,
    /// Before it ends for want of a way it stands and asks anew for this long, s: who blocks it may
    /// step aside. 0: it ends at once. As long it waits, once on the way to a target, before it goes to
    /// the spot nearest to it instead ([`Ways::nearest`]). With a
    /// [`Strategy::target`] it then tries all that it gave up once more, from each place where it gets
    /// stuck, and may wait as long again.
    pub patience_s: f64,
    /// The exploration ends after this long, s, and this far, m.
    pub max_s: f64,
    pub max_m: f64,
}

impl Default for ExplorerParams {
    fn default() -> Self {
        Self {
            clearance_m: 0.5,
            v_mps: 0.2,
            w_radps: 0.4,
            least_gain_m2: 0.15,
            goal_max_s: 120.0,
            patience_s: 0.0,
            max_s: 600.0,
            max_m: 50.0,
        }
    }
}

impl ExplorerParams {
    /// Refuse a set the explorer cannot use.
    pub fn validate(&self) -> Result<(), String> {
        positive(&[
            ("clearance_m", self.clearance_m),
            ("v_mps", self.v_mps),
            ("w_radps", self.w_radps),
            ("least_gain_m2", self.least_gain_m2),
            ("goal_max_s", self.goal_max_s),
            ("max_s", self.max_s),
            ("max_m", self.max_m),
        ])?;
        if self.patience_s.is_finite() && self.patience_s >= 0.0 {
            Ok(())
        } else {
            Err(format!("patience_s {} is not 0 or more", self.patience_s))
        }
    }
}

/// Why an exploration is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum End {
    /// The base is at the last [`Strategy::target`].
    Reached,
    /// No way leads to the [`Strategy::target`], and the base, with room to turn, is as near to it
    /// as it gets ([`Ways::nearest`]).
    Nearest,
    /// No goal is expected to show enough.
    NothingLeft,
    /// There is more to see or a target to reach, and no path to any of it.
    NoWay,
    /// The same, and no room to turn where the base stands.
    NoRoomToTurn,
    MaxTime,
    MaxDistance,
}

/// What the caller does now.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Step {
    /// No goal. Before the first one: the base has seen no way to any, and somebody else must drive
    /// it on. Later: it waits for a way ([`ExplorerParams::patience_s`]).
    Wait,
    /// Set this goal, in place of the one before.
    Go(Pose2),
    /// Leave the goal as it is. Without one, call again: the search for a way goes on.
    Keep,
    /// Cancel the goal: it is over, and stays so.
    Done(End),
}

#[derive(Clone)]
struct Current {
    goal: Pose2,
    since_ns: u64,
    known_m2: f64,
    /// Of the target, if that is the goal: how far it was.
    target_m: Option<f64>,
    /// On a way to the target over unseen floor: when it was last looked on from.
    rolls_ns: Option<u64>,
    /// And how long until it looks again, s: twice as long after each look that showed no more. A look may take
    /// so long that the base stands for it.
    again_s: f64,
}

/// Goal after goal from a [`Strategy`], within a budget. It moves nothing: the goals go to a
/// navigator, whose guard has the last word.
///
/// The base's outline and corners may pass over cells nobody has seen: under
/// [`UnknownPolicy::Forbid`](crate::costmap::UnknownPolicy::Forbid) planner and guard keep only its
/// centre off them ([`NO_INFORMATION`](crate::costmap::NO_INFORMATION)). A caller that must not
/// allow it marks unknown cells occupied in the copy of [`Known::floor`] it plans and guards on.
#[derive(Clone)]
pub struct Explorer<S> {
    params: ExplorerParams,
    strategy: S,
    /// When the first goal was set: the budget counts from here.
    since_ns: Option<u64>,
    at: Pose2,
    driven_m: f64,
    current: Option<Current>,
    /// Goals that have shown nothing.
    empty: Vec<Pose2>,
    /// Goals no path reached in the steps since the last one set.
    no_way: Vec<Pose2>,
    /// Where the base stood when the target had been its goal and it had come no nearer.
    given_up: Vec<(f64, f64)>,
    /// Where it forgot what had failed on the way to the target, to try all of it once more.
    anew: Vec<(f64, f64)>,
    /// The nearest that the base has been to the target.
    closest_m: f64,
    /// The spot nearest to the target, once it was sent there.
    near: Option<(f64, f64)>,
    /// Since when it has had no way.
    stuck_ns: Option<u64>,
    /// Since when no way has led to the target.
    shut_ns: Option<u64>,
    end: Option<End>,
}

impl<S: Strategy> Explorer<S> {
    /// Refuses what [`ExplorerParams::validate`] and [`Strategy::validate`] do.
    pub fn new(params: ExplorerParams, strategy: S) -> Result<Self, String> {
        params.validate()?;
        strategy.validate()?;
        Ok(Self {
            params,
            strategy,
            since_ns: None,
            at: Pose2::default(),
            driven_m: 0.0,
            current: None,
            empty: Vec::new(),
            no_way: Vec::new(),
            given_up: Vec::new(),
            anew: Vec::new(),
            closest_m: f64::INFINITY,
            near: None,
            stuck_ns: None,
            shut_ns: None,
            end: None,
        })
    }

    /// With the targets still ahead, if it has any.
    pub fn strategy(&self) -> &S {
        &self.strategy
    }

    /// Metres driven since the first goal.
    pub fn driven_m(&self) -> f64 {
        self.driven_m
    }

    /// Call it with every new map. `active`: the goal set last still runs. Once it has ended,
    /// `known` must be from after its end: the goal is judged by what it has shown.
    /// An `at` that is not finite is no place: nothing is driven or chosen, and time runs on.
    /// `route` plans from one pose to another, or finds no way. It is asked at most a few times a
    /// step: once for each spot that known floor leads to, whatever the heading, and for each turn
    /// where the base stands, when the floor round it is too little for a whole one. For a target
    /// the heading it is asked for is NaN: any will do ([`Turns`](crate::planner::Turns) takes it).
    pub fn step(
        &mut self,
        now_ns: u64,
        at: Pose2,
        active: bool,
        known: &Known,
        mut route: impl FnMut(Pose2, Pose2) -> Option<Vec<(f64, f64)>>,
    ) -> Step {
        self.step_by(now_ns, at, active, known, &mut route)
    }

    /// [`Self::step`] with a planner that may know more than ways over known floor. With
    /// [`Ways::ahead`] the base drives the seen part of a way to its target, and looks on from there,
    /// a little before it gets there; the goals of the strategy come after that, and none
    /// from much farther off. With
    /// [`Ways::nearest`] it goes as near as it can to a target that no way leads to.
    pub fn step_by(
        &mut self,
        now_ns: u64,
        at: Pose2,
        active: bool,
        known: &Known,
        ways: &mut impl Ways,
    ) -> Step {
        if let Some(end) = self.end {
            return Step::Done(end);
        }
        let p = self.params;
        let placed = [at.x_m, at.y_m, at.theta_rad].iter().all(|v| v.is_finite());
        let moved_m = (at.x_m - self.at.x_m).hypot(at.y_m - self.at.y_m);
        if placed && self.since_ns.is_some() {
            self.driven_m += moved_m;
            self.at = at;
        }
        // Before the budgets: who arrives with the last metre has arrived. A target on the way is
        // passed without a stop.
        let mut passed = false;
        while placed && self.is_there(at, known) {
            if self.strategy.next_target() {
                passed = true;
                self.given_up.clear();
                self.anew.clear();
                (self.closest_m, self.near) = (f64::INFINITY, None);
                self.shut_ns = None;
            } else if active {
                break;
            } else {
                return self.over(End::Reached);
            }
        }
        let Some(since_ns) = self.since_ns else {
            if !placed {
                return Step::Wait;
            }
            if moved_m > SAME_M {
                // Somebody has driven it on: from here a way may lead where none did.
                self.no_way.clear();
                self.at = at;
            }
            // No room to turn is asked for here: the route judges the first turn, or leads out.
            let step = self.choose(now_ns, at, known, ways);
            if matches!(step, Step::Go(_)) {
                (self.since_ns, self.at) = (Some(now_ns), at);
            }
            return step;
        };
        let elapsed_s = |since: u64| now_ns.saturating_sub(since) as f64 * 1e-9;
        if elapsed_s(since_ns) >= p.max_s {
            return self.over(End::MaxTime);
        }
        if self.driven_m >= p.max_m {
            return self.over(End::MaxDistance);
        }
        if !placed {
            return Step::Keep;
        }
        if let Some(c) = &self.current
            && !passed
        {
            // A target, and a way to it over unseen floor, are not there to show an edge.
            let shows = c.target_m.is_some()
                || c.rolls_ns.is_some()
                || self.strategy.still_shows(known, c.goal);
            if active && shows && elapsed_s(c.since_ns) < p.goal_max_s {
                return self.roll(now_ns, at, known, ways);
            }
            match c.target_m {
                // It is not there to show floor: tried again from nearer by, or from somewhere else.
                Some(from_m) if self.target_m(at) > from_m - SAME_M => {
                    self.given_up.push(spot(&at))
                }
                Some(_) => {}
                None if known.area_m2() - c.known_m2 < p.least_gain_m2 => self.empty.push(c.goal),
                None => {}
            }
        }
        self.current = None;
        self.choose(now_ns, at, known, ways)
    }

    fn over(&mut self, end: End) -> Step {
        self.current = None;
        self.end = Some(end);
        Step::Done(end)
    }

    /// Over, unless it began just now and may pass.
    fn stuck(&mut self, end: End, now_ns: u64) -> Step {
        let mut since_ns = *self.stuck_ns.get_or_insert(now_ns);
        // As near as it gets, it has been patient on the way there.
        if end == End::Nearest {
            since_ns = since_ns.min(self.shut_ns.unwrap_or(since_ns));
        }
        let for_s = now_ns.saturating_sub(since_ns) as f64 * 1e-9;
        if self.since_ns.is_none() || for_s >= self.params.patience_s {
            let here = spot(&self.at);
            let is_here = |s: &(f64, f64)| (s.0 - here.0).hypot(s.1 - here.1) < SAME_M;
            let failed = !self.given_up.is_empty() || !self.empty.is_empty();
            let waited = self.since_ns.is_some() && self.params.patience_s > 0.0;
            let target = self.strategy.target().is_some();
            if !(waited && target && failed) || self.anew.iter().any(is_here) {
                return self.over(end);
            }
            // A run begun here would try it, and what was in the way may be gone.
            self.anew.push(here);
            self.given_up.clear();
            self.empty.clear();
            self.stuck_ns = None;
        }
        self.no_way.clear();
        Step::Wait
    }

    fn go(&mut self, goal: Pose2, now_ns: u64, known: &Known, target_m: Option<f64>) -> Step {
        self.no_way.clear();
        self.stuck_ns = None;
        self.current = Some(Current {
            goal,
            since_ns: now_ns,
            known_m2: known.area_m2(),
            target_m,
            rolls_ns: None,
            again_s: ROLL_S,
        });
        Step::Go(goal)
    }

    /// What the planner says of the way to the target over unseen floor.
    fn look_ahead(&mut self, now_ns: u64, at: Pose2, ways: &mut impl Ways) -> Option<Ahead> {
        let ahead = ways.ahead(at, self.place()?);
        match ahead {
            Ahead::Here | Ahead::To(_) => self.shut_ns = None,
            Ahead::Nearest(_) => self.shut_ns = self.shut_ns.or(Some(now_ns)),
            Ahead::NotAsked | Ahead::NoWay => {}
        }
        Some(ahead)
    }

    /// The seen part of such a way, up to `stop`, or as near as it gets.
    fn go_on(&mut self, stop: Pose2, now_ns: u64, known: &Known) -> Step {
        let step = self.go(stop, now_ns, known, None);
        if let Some(c) = &mut self.current {
            c.rolls_ns = Some(now_ns);
        }
        step
    }

    /// The target with any heading.
    fn place(&self) -> Option<Pose2> {
        let (x_m, y_m) = self.strategy.target()?;
        let theta_rad = f64::NAN;
        Some(Pose2 {
            x_m,
            y_m,
            theta_rad,
        })
    }

    /// The target as the goal, if it is seen floor and a path leads there.
    fn go_to_target(
        &mut self,
        now_ns: u64,
        at: Pose2,
        known: &Known,
        ways: &mut impl Ways,
    ) -> Option<Step> {
        let any = self.place()?;
        let path = ways.route(at, any)?;
        let last = path.windows(2).rfind(|w| w[0] != w[1]);
        let along = |w: &[(f64, f64)]| (w[1].1 - w[0].1).atan2(w[1].0 - w[0].0);
        let theta_rad = last.map_or(at.theta_rad, along);
        let goal = Pose2 { theta_rad, ..any };
        self.shut_ns = None;
        Some(self.go(goal, now_ns, known, Some(self.target_m(at))))
    }

    /// While the goal in hand runs: the next one, where that is only the seen part of a way and the
    /// base has seen more of it since. Not a nearest place: it is an end, and a goal that is left
    /// before the base is there is never judged, so between two of them it would go to and fro.
    fn roll(&mut self, now_ns: u64, at: Pose2, known: &Known, ways: &mut impl Ways) -> Step {
        let off = |q: &Pose2| (q.x_m - at.x_m).hypot(q.y_m - at.y_m);
        let Some((goal, place)) =
            self.current
                .as_mut()
                .zip(self.strategy.target())
                .and_then(|(c, place)| {
                    let looked_ns = c.rolls_ns?;
                    let due = now_ns.saturating_sub(looked_ns) as f64 * 1e-9 >= c.again_s;
                    if !due || off(&c.goal) > ROLL_M {
                        return None;
                    }
                    c.rolls_ns = Some(now_ns);
                    c.again_s *= 2.0;
                    Some((c.goal, place))
                })
        else {
            return Step::Keep;
        };
        let failed_here = |s: &(f64, f64)| (s.0 - at.x_m).hypot(s.1 - at.y_m) < SAME_M;
        if known.floor().at_xy(place.0, place.1).is_some_and(is_free)
            && !self.given_up.iter().any(failed_here)
            && let Some(step) = self.go_to_target(now_ns, at, known, ways)
        {
            return step;
        }
        match self.look_ahead(now_ns, at, ways) {
            Some(Ahead::To(stop)) if off(&stop) > off(&goal) + SAME_M => {
                self.go_on(stop, now_ns, known)
            }
            _ => Step::Keep,
        }
    }

    /// As near to the target as a path leads, or to `ahead` where only [`Ways::ahead`] knows; `None`
    /// where nobody can say, or before the first goal when that is where the base stands: driven on,
    /// it may see a way.
    fn go_near(
        &mut self,
        now_ns: u64,
        at: Pose2,
        ahead: Option<Pose2>,
        known: &Known,
        ways: &mut impl Ways,
    ) -> Option<Step> {
        let from_m = self.target_m(at);
        let near = ways.nearest(at, self.place()?).or(ahead)?;
        let is_here = |s: &(f64, f64)| (s.0 - at.x_m).hypot(s.1 - at.y_m) < SAME_M;
        if self.target_m(near) < from_m - SAME_M && !self.given_up.iter().any(is_here) {
            let since_ns = *self.shut_ns.get_or_insert(now_ns);
            let for_s = now_ns.saturating_sub(since_ns) as f64 * 1e-9;
            // Not begun, there is nothing that may have closed its way.
            if self.since_ns.is_some() && for_s < self.params.patience_s {
                return Some(Step::Wait);
            }
            self.near = Some(spot(&near));
            return Some(self.go(near, now_ns, known, Some(from_m)));
        }
        self.since_ns?;
        // Stuck on the way to somewhere else, it may be no nearer only for want of room to turn.
        let round = Pose2 {
            theta_rad: wrap(at.theta_rad + std::f64::consts::PI),
            ..at
        };
        let room = known_free(known.floor(), at.x_m, at.y_m, self.params.clearance_m)
            || ways.route(at, round).is_some();
        let end = if room || self.near.as_ref().is_some_and(is_here) {
            End::Nearest
        } else {
            End::NoRoomToTurn
        };
        Some(self.stuck(end, now_ns))
    }

    /// To the target from `q`; 0 without one.
    fn target_m(&self, q: Pose2) -> f64 {
        let to = |t: (f64, f64)| (t.0 - q.x_m).hypot(t.1 - q.y_m);
        self.strategy.target().map_or(0.0, to)
    }

    /// At the target, with nothing but floor in between.
    fn is_there(&self, at: Pose2, known: &Known) -> bool {
        let Some((x, y)) = self.strategy.target() else {
            return false;
        };
        let (g, d) = (known.floor(), self.target_m(at));
        let n = (4.0 * d / g.res).ceil().max(1.0);
        let free = |k: usize| {
            let f = k as f64 / n;
            g.at_xy(x + f * (at.x_m - x), y + f * (at.y_m - y))
                .is_some_and(is_free)
        };
        d <= THERE_M && (0..n as usize).all(free)
    }

    fn choose(&mut self, now_ns: u64, at: Pose2, known: &Known, ways: &mut impl Ways) -> Step {
        let p = self.params;
        let g = known.floor();
        let waits = self.since_ns.is_none();
        let on_floor = g.at_xy(at.x_m, at.y_m).is_some_and(is_free);
        if waits && !on_floor {
            return Step::Wait;
        }
        let same_rad = self.strategy.same_rad();
        let here = |q: &Pose2| (q.x_m - at.x_m).hypot(q.y_m - at.y_m) < g.res;
        // One way leads to all headings of a spot, but for that where the base stands. The views from there are
        // offered by its pose, which is never twice the same: they are where no point of the base is half a cell off.
        let one_way = |a: &Pose2, b: &Pose2| match here(a) && here(b) {
            true => wrap(a.theta_rad - b.theta_rad).abs() * p.clearance_m <= 0.5 * g.res,
            false => spot(a) == spot(b),
        };
        let led_to = led_to(g, at);
        let led = |q: &Pose2| {
            here(q)
                || led_to
                    .as_ref()
                    .is_none_or(|l| l.at_xy(q.x_m, q.y_m) == Some(true))
        };
        let mut tried: Vec<(Pose2, Option<Vec<_>>)> = Vec::new();

        // The target itself, before all others.
        let seen = |t: &(f64, f64)| g.at_xy(t.0, t.1).is_some_and(is_free);
        let target = self.strategy.target().filter(seen);
        let failed_here = |s: &(f64, f64)| (s.0 - at.x_m).hypot(s.1 - at.y_m) < SAME_M;
        if let Some(any) = self.place()
            && target.is_some()
            && !self.given_up.iter().any(failed_here)
            && led(&any)
            && !self.no_way.iter().any(|q| spot(q) == spot(&any))
        {
            if let Some(step) = self.go_to_target(now_ns, at, known, ways) {
                return step;
            }
            tried.push((any, None));
        }
        // The base looks there already: what the map lacks of that view, one more look lacks too.
        let stays = |q: &Pose2| here(q) && wrap(q.theta_rad - at.theta_rad).abs() <= same_rad;
        // Then toward it over what nobody has seen; where not even that leads there, no look helps.
        let mut most_m = f64::INFINITY;
        self.closest_m = self.closest_m.min(self.target_m(at));
        let mut nearest = None;
        if let Some(ahead) = self.look_ahead(now_ns, at, ways) {
            if let Ahead::Nearest(stop) = ahead {
                nearest = Some(stop);
            }
            // Any way round would have been found: none begins with a look from farther off, but for
            // one at what is too near here to be seen.
            most_m = self.closest_m
                + match ahead {
                    Ahead::NotAsked => f64::INFINITY,
                    Ahead::Here => BACK_M,
                    Ahead::Nearest(stop) if here(&stop) => BACK_M,
                    Ahead::NoWay | Ahead::To(_) | Ahead::Nearest(_) => 0.0,
                };
            match ahead {
                Ahead::To(stop) | Ahead::Nearest(stop)
                    if !stays(&stop) && !self.empty.iter().any(|e| same(e, &stop, same_rad)) =>
                {
                    return self.go_on(stop, now_ns, known);
                }
                Ahead::NoWay => {
                    if let Some(step) = self.go_near(now_ns, at, nearest, known, ways) {
                        return step;
                    }
                }
                _ => {}
            }
        }

        let mut offers = self.strategy.offers(known, at, p.clearance_m);
        offers.retain(|o| here(&o.goal) || self.target_m(o.goal) < most_m);
        offers.retain(|o| {
            o.gain_m2 >= p.least_gain_m2
                && !stays(&o.goal)
                && !self.empty.iter().any(|e| same(e, &o.goal, same_rad))
        });
        let room = known_free(g, at.x_m, at.y_m, p.clearance_m);
        if offers.is_empty() && target.is_none() {
            // Without room round the base little is seen yet: driven on, it may see more.
            if waits && !room {
                return Step::Wait;
            }
            let near = self.go_near(now_ns, at, nearest, known, ways);
            return near.unwrap_or_else(|| self.stuck(End::NothingLeft, now_ns));
        }
        offers.retain(|o| led(&o.goal) && !self.no_way.iter().any(|q| one_way(q, &o.goal)));
        // Nearer the target first, whatever the gain: compared before it.
        let from_m = self.target_m(at);
        let rate = |o: &Offer, path: &[(f64, f64)]| {
            let nearer = self.target_m(o.goal) < from_m;
            (nearer, o.gain_m2 / self.seconds(path, at, o.goal))
        };
        let direct = |o: &Offer| {
            let path = [spot(&at), spot(&o.goal)];
            rate(o, if here(&o.goal) { &path[..1] } else { &path })
        };
        offers.sort_by(|a, b| {
            let (a, b) = (direct(a), direct(b));
            b.0.cmp(&a.0).then(b.1.total_cmp(&a.1))
        });
        let mut best: Option<((bool, f64), Pose2)> = None;
        // Whether one is left for the next step, and whether that is nearer the target.
        let mut untried: Option<bool> = None;
        for o in &offers {
            // No path is shorter than the straight line: what is left cannot win.
            if best.is_some_and(|(b, _)| b >= direct(o)) {
                break;
            }
            let path = if here(&o.goal) && room {
                Some(vec![spot(&o.goal)])
            } else if let Some((_, path)) = tried.iter().find(|(q, _)| one_way(q, &o.goal)) {
                path.clone()
            } else if tried.len() == TRIES {
                untried = untried.or(Some(direct(o).0));
                None
            } else {
                let path = ways.route(at, o.goal);
                tried.push((o.goal, path.clone()));
                path
            };
            if let Some(path) = path {
                let r = rate(o, &path);
                if best.is_none_or(|(b, _)| r > b) {
                    best = Some((r, o.goal));
                }
            }
        }
        // What is not nearer the target has to wait until all that is has been tried.
        if let Some(((nearer, _), goal)) = best
            && (nearer || untried != Some(true))
        {
            return self.go(goal, now_ns, known, None);
        }
        if untried.is_some() {
            self.no_way.extend(tried.iter().map(|(q, _)| *q));
            return Step::Keep;
        }
        if let Some(step) = self.go_near(now_ns, at, nearest, known, ways) {
            return step;
        }
        if waits {
            // Somebody drives the base on: from there a way may lead where none does now.
            self.no_way.clear();
            return Step::Wait;
        }
        let end = if room { End::NoWay } else { End::NoRoomToTurn };
        self.stuck(end, now_ns)
    }

    /// The time from `at` along `path` onto `goal`'s heading, turning in place at each corner.
    fn seconds(&self, path: &[(f64, f64)], at: Pose2, goal: Pose2) -> f64 {
        let (mut metres, mut turned, mut yaw) = (0.0, 0.0, at.theta_rad);
        for w in path.windows(2) {
            let (dx, dy) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            let leg = dx.hypot(dy);
            if leg > 0.0 {
                let to = dy.atan2(dx);
                turned += wrap(to - yaw).abs();
                yaw = to;
                metres += leg;
            }
        }
        turned += wrap(goal.theta_rad - yaw).abs();
        metres / self.params.v_mps + turned / self.params.w_radps + SETTLE_S
    }
}

fn spot(p: &Pose2) -> (f64, f64) {
    (p.x_m, p.y_m)
}

fn same(a: &Pose2, b: &Pose2, rad: f64) -> bool {
    (a.x_m - b.x_m).hypot(a.y_m - b.y_m) <= SAME_M && wrap(a.theta_rad - b.theta_rad).abs() <= rad
}

/// The cells free floor leads to from `at`, side by side: no base fits through a corner. `None`
/// from a cell that is not floor itself: there only a planner can say.
fn led_to(g: &Grid<i8>, at: Pose2) -> Option<Grid<bool>> {
    let (w, h) = (g.width, g.height);
    let (x, y) = g.cell_of(at.x_m, at.y_m)?;
    let mut seen = vec![false; g.data.len()];
    let mut open = vec![y * w + x];
    seen[y * w + x] = is_free(g.at(x, y));
    if !seen[y * w + x] {
        return None;
    }
    while let Some(i) = open.pop() {
        let (x, y) = (i % w, i / w);
        let sides = [
            (x > 0).then(|| i - 1),
            (x + 1 < w).then(|| i + 1),
            (y > 0).then(|| i - w),
            (y + 1 < h).then(|| i + w),
        ];
        for j in sides.into_iter().flatten() {
            if !seen[j] && is_free(g.data[j]) {
                seen[j] = true;
                open.push(j);
            }
        }
    }
    Some(like(g, seen))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Grid;
    use crate::cells::GRID_UNKNOWN;
    use crate::explore::{Cone, Frontiers, OCCUPIED_CELL, Toward, Views};
    use crate::test_support::{SEEN_FREE, floor, pose};

    type Route = fn(Pose2, Pose2) -> Option<Vec<(f64, f64)>>;

    const S: u64 = 1_000_000_000;

    /// Offers the same goals each time.
    struct Fixed(Vec<Offer>);

    impl Strategy for Fixed {
        fn offers(&mut self, _: &Known, _: Pose2, _: f64) -> Vec<Offer> {
            self.0.clone()
        }
    }

    fn offer(x: f64, y: f64, deg: f64, gain_m2: f64) -> Offer {
        Offer {
            goal: pose(x, y, deg),
            gain_m2,
        }
    }

    fn explorer(offers: Vec<Offer>) -> Explorer<Fixed> {
        Explorer::new(ExplorerParams::default(), Fixed(offers)).unwrap()
    }

    fn straight(a: Pose2, b: Pose2) -> Option<Vec<(f64, f64)>> {
        Some(vec![(a.x_m, a.y_m), (b.x_m, b.y_m)])
    }

    fn seen() -> Known {
        Known::of_floor(floor())
    }

    /// Known floor in a strip 0.8 m wide: no room for a whole turn of the default base.
    fn strip() -> Known {
        let mut g = Grid::new(0.0, 0.0, 0.05, 120, 80, GRID_UNKNOWN);
        for iy in 32..48 {
            g.data[iy * 120..(iy + 1) * 120].fill(crate::explore::FREE_CELL);
        }
        Known::of_floor(g)
    }

    #[test]
    fn it_starts_without_room_to_turn_when_a_route_exists() {
        let at = pose(1.0, 2.0, 0.0);
        let known = strip();
        assert!(!known_free(known.floor(), at.x_m, at.y_m, 0.5));
        let mut e = explorer(vec![offer(3.0, 2.0, 0.0, 1.0)]);
        assert_eq!(
            e.step(0, at, false, &known, straight),
            Step::Go(pose(3.0, 2.0, 0.0))
        );
    }

    #[test]
    fn without_a_route_it_waits_and_the_budget_does_not_start() {
        let none = |_: Pose2, _: Pose2| None;
        let mut e = explorer(vec![offer(3.0, 2.0, 0.0, 1.0)]);
        let dark = Known::of_floor(Grid::new(0.0, 0.0, 0.05, 120, 80, GRID_UNKNOWN));
        // Not on known floor, whatever the route says; then on it, and no way.
        let from = pose(1.0, 2.0, 0.0);
        assert_eq!(e.step(0, from, false, &dark, straight), Step::Wait);
        assert_eq!(e.step(S, from, false, &strip(), none), Step::Wait);
        // Long past the budget, 1 m on.
        let late = 5000 * S;
        let at = pose(2.0, 2.0, 0.0);
        assert_eq!(
            e.step(late, at, false, &seen(), straight),
            Step::Go(pose(3.0, 2.0, 0.0))
        );
        assert_eq!(e.step(late + S, at, true, &seen(), straight), Step::Keep);
        assert_eq!(e.driven_m(), 0.0);
    }

    #[test]
    fn to_stay_as_it_stands_is_no_goal() {
        let at = pose(2.0, 2.0, 0.0);
        let stay = offer(2.0, 2.0, 10.0, 2.0);
        let step = |offers| explorer(offers).step(0, at, false, &seen(), straight);
        assert_eq!(step(vec![stay]), Step::Done(End::NothingLeft));
        let on = offer(3.0, 2.0, 0.0, 1.0);
        assert_eq!(step(vec![stay, on]), Step::Go(on.goal));
    }

    #[test]
    fn a_turn_on_the_spot_needs_room_or_a_route() {
        let at = pose(1.0, 2.0, 0.0);
        let turn = vec![offer(1.0, 2.0, 90.0, 1.0)];
        let none = |_: Pose2, _: Pose2| None;
        let on =
            |known: &Known, route: Route| explorer(turn.clone()).step(0, at, false, known, route);
        assert_eq!(on(&strip(), none), Step::Wait);
        assert_eq!(on(&strip(), straight), Step::Go(turn[0].goal));
        assert_eq!(on(&seen(), none), Step::Go(turn[0].goal));
    }

    #[test]
    fn the_most_gain_for_the_time_of_the_path_wins() {
        // Straight on and near, against more to see behind the base.
        let offers = vec![offer(3.0, 2.0, 0.0, 1.0), offer(1.0, 2.0, 180.0, 1.1)];
        let at = pose(2.0, 2.0, 0.0);
        let go = |route: Route| explorer(offers.clone()).step(0, at, false, &seen(), route);
        assert_eq!(go(straight), Step::Go(offers[0].goal));
        // The way there is a long one round.
        let round: Route = |a, b| {
            let via = if b.x_m > a.x_m { 3.5 } else { a.y_m };
            Some(vec![
                (a.x_m, a.y_m),
                (a.x_m, via),
                (b.x_m, via),
                (b.x_m, b.y_m),
            ])
        };
        assert_eq!(go(round), Step::Go(offers[1].goal));
        let west_only: Route = |a, b| (b.x_m < a.x_m).then(|| vec![(a.x_m, a.y_m), (b.x_m, b.y_m)]);
        assert_eq!(go(west_only), Step::Go(offers[1].goal));
    }

    #[test]
    fn a_short_way_to_little_does_not_beat_a_longer_one_to_much() {
        // 0.4 m2/s against 0.2 on the way alone.
        let offers = vec![offer(2.1, 2.0, 0.0, 0.2), offer(3.0, 2.0, 0.0, 1.0)];
        let step = explorer(offers.clone()).step(0, pose(2.0, 2.0, 0.0), false, &seen(), straight);
        assert_eq!(step, Step::Go(offers[1].goal));
    }

    #[test]
    fn the_headings_of_one_spot_are_one_try() {
        let mut offers: Vec<Offer> = (0..6).map(|k| offer(3.0, 2.0, f64::from(k), 1.0)).collect();
        offers.push(offer(2.0, 3.0, 90.0, 1.0));
        let mut asked = Vec::new();
        // The way east is a long one round.
        let step = explorer(offers).step(0, pose(2.0, 2.0, 0.0), false, &seen(), |a, b| {
            asked.push(spot(&b));
            let via = if b.x_m > a.x_m { 3.9 } else { a.y_m };
            Some(vec![spot(&a), (a.x_m, via), (b.x_m, via), spot(&b)])
        });
        assert_eq!(step, Step::Go(pose(2.0, 3.0, 90.0)));
        assert_eq!(asked, [(3.0, 2.0), (2.0, 3.0)]);
    }

    #[test]
    fn no_more_is_routed_than_can_win() {
        let offers = (0..5).map(|k| offer(3.0, 1.0 + 0.5 * f64::from(k), 0.0, 1.0));
        let mut asked = 0;
        let step =
            explorer(offers.collect()).step(0, pose(2.0, 2.0, 0.0), false, &seen(), |a, b| {
                asked += 1;
                straight(a, b)
            });
        assert_eq!((step, asked), (Step::Go(pose(3.0, 2.0, 0.0)), 1));
    }

    #[test]
    fn failed_routes_are_spread_over_steps_until_a_way_is_found() {
        let offers: Vec<Offer> = (0..7)
            .map(|k| offer(2.5 + 0.4 * f64::from(k), 2.0, 0.0, 1.0))
            .collect();
        let at = pose(2.0, 2.0, 0.0);
        // Before the first goal and after it.
        let first = offer(2.0, 3.0, 90.0, 9.0);
        for (begun, open_from, search, last) in [
            (false, 4.8, Step::Keep, Step::Go(offers[6].goal)),
            (false, 9.0, Step::Keep, Step::Wait),
            (true, 4.8, Step::Keep, Step::Go(offers[6].goal)),
            (true, 9.0, Step::Keep, Step::Done(End::NoWay)),
        ] {
            let mut e = explorer(offers.clone());
            if begun {
                e = explorer([offers.clone(), vec![first]].concat());
                assert_eq!(
                    e.step(0, at, false, &seen(), straight),
                    Step::Go(first.goal)
                );
            }
            for (t, tries, want) in [(S, TRIES, search), (2 * S, 2, last)] {
                let mut asked = 0;
                let step = e.step(t, at, false, &seen(), |a, b| {
                    asked += 1;
                    (b.x_m > open_from).then(|| straight(a, b)).flatten()
                });
                assert_eq!((step, asked), (want, tries));
            }
        }
        // A goal later the base may be elsewhere: they are asked for again.
        let mut e = explorer(offers.clone());
        e.step(0, at, false, &seen(), |_, _| None);
        let step = e.step(S, at, false, &seen(), straight);
        assert_eq!(step, Step::Go(offers[5].goal));
        let step = e.step(2 * S, at, false, &seen(), straight);
        assert_eq!(step, Step::Go(offers[0].goal));
    }

    #[test]
    fn a_spot_no_floor_leads_to_is_not_routed() {
        let mut g = floor();
        for iy in 0..g.height {
            g.data[iy * g.width + 50] = OCCUPIED_CELL;
        }
        let walled = Known::of_floor(g.clone());
        let at = pose(1.5, 2.0, 0.0);
        let mut e = explorer(vec![offer(3.5, 2.0, 0.0, 1.0)]);
        let step = e.step(0, at, false, &walled, |_, _| panic!("routed"));
        assert_eq!(step, Step::Wait);
        // From a cell that is not floor the map cannot say, and the route is asked.
        let offers = vec![offer(1.0, 2.0, 180.0, 1.0), offer(1.5, 3.0, 90.0, 0.5)];
        let mut e = explorer(offers.clone());
        let step = e.step(0, at, false, &walled, straight);
        assert_eq!(step, Step::Go(offers[0].goal));
        for iy in 38..43 {
            g.data[iy * g.width + 28..iy * g.width + 33].fill(GRID_UNKNOWN);
        }
        let step = e.step(S, at, false, &Known::of_floor(g), straight);
        assert_eq!(step, Step::Go(offers[1].goal));
    }

    #[test]
    fn a_small_frontier_in_reach_counts_when_many_larger_ones_are_not() {
        // 10 x 10 m, a wall at 3 m, 24 holes in the seen floor behind it, one small one before.
        let mut g = Grid::new(0.0, 0.0, 0.05, 200, 200, SEEN_FREE);
        for i in 0..g.data.len() {
            let (x, y) = (i % 200, i / 200);
            if x == 60 {
                g.data[i] = OCCUPIED_CELL;
            } else if (x > 60 && (x - 60) % 30 >= 25 && y % 30 >= 25)
                || ((30..33).contains(&x) && (150..153).contains(&y))
            {
                g.data[i] = GRID_UNKNOWN;
            }
        }
        let mut e = Explorer::new(ExplorerParams::default(), Frontiers::default()).unwrap();
        let step = e.step(0, pose(1.5, 2.0, 0.0), false, &Known::of_floor(g), straight);
        assert!(matches!(step, Step::Go(p) if p.x_m < 3.0), "{step:?}");
    }

    #[test]
    fn a_pose_that_is_not_finite_counts_for_nothing_but_time() {
        let p = ExplorerParams::default();
        let at = pose(2.0, 2.0, 0.0);
        for lost in [
            pose(f64::NAN, 2.0, 0.0),
            pose(2.0, f64::INFINITY, 0.0),
            pose(2.0, 2.0, f64::NAN),
        ] {
            let mut e = explorer(vec![offer(3.0, 2.0, 0.0, 1.0)]);
            assert_eq!(e.step(0, lost, false, &seen(), straight), Step::Wait);
            let go = e.step(S, at, false, &seen(), straight);
            assert!(matches!(go, Step::Go(_)));
            // The goal is over, but nothing is chosen from nowhere.
            assert_eq!(e.step(2 * S, lost, false, &seen(), straight), Step::Keep);
            assert_eq!(e.driven_m(), 0.0);
            let far = pose(2.0 + p.max_m, 2.0, 0.0);
            let step = e.step(3 * S, far, true, &seen(), straight);
            assert_eq!(step, Step::Done(End::MaxDistance));

            let mut e = explorer(vec![offer(3.0, 2.0, 0.0, 1.0)]);
            e.step(0, at, false, &seen(), straight);
            let step = e.step(p.max_s as u64 * S, lost, true, &seen(), straight);
            assert_eq!(step, Step::Done(End::MaxTime));
        }
    }

    #[test]
    fn a_goal_that_would_show_too_little_is_not_set() {
        let least = ExplorerParams::default().least_gain_m2;
        for (gain, want) in [
            (0.9 * least, Step::Done(End::NothingLeft)),
            (least, Step::Go(pose(3.0, 2.0, 0.0))),
        ] {
            let mut e = explorer(vec![offer(3.0, 2.0, 0.0, gain)]);
            assert_eq!(
                e.step(0, pose(2.0, 2.0, 0.0), false, &seen(), straight),
                want
            );
        }
    }

    #[test]
    fn a_goal_beside_one_that_showed_nothing_shows_nothing_too() {
        let first = offer(3.0, 2.0, 0.0, 1.0);
        for (beside, same) in [
            (offer(3.2, 2.0, 0.0, 0.5), true),
            (offer(3.4, 2.0, 0.0, 0.5), false),
            (offer(3.0, 2.0, 15.0, 0.5), true),
            (offer(3.0, 2.0, 25.0, 0.5), false),
        ] {
            let mut e = explorer(vec![first, beside]);
            let at = pose(2.0, 2.0, 0.0);
            assert_eq!(
                e.step(0, at, false, &seen(), straight),
                Step::Go(first.goal)
            );
            let want = if same {
                Step::Done(End::NothingLeft)
            } else {
                Step::Go(beside.goal)
            };
            assert_eq!(e.step(S, at, false, &seen(), straight), want, "{beside:?}");
        }
    }

    #[test]
    fn a_goal_that_showed_nothing_is_not_set_again() {
        let offers = vec![offer(3.0, 2.0, 0.0, 1.0), offer(3.0, 2.0, 90.0, 0.5)];
        let mut e = explorer(offers.clone());
        let at = pose(2.0, 2.0, 0.0);
        assert_eq!(
            e.step(0, at, false, &seen(), straight),
            Step::Go(offers[0].goal)
        );
        // It ended, and the map is as it was: the other heading is another goal.
        assert_eq!(
            e.step(S, at, false, &seen(), straight),
            Step::Go(offers[1].goal)
        );
        // This one never ends.
        assert_eq!(e.step(100 * S, at, true, &seen(), straight), Step::Keep);
        assert_eq!(
            e.step(122 * S, at, true, &seen(), straight),
            Step::Done(End::NothingLeft)
        );
        assert_eq!(
            e.step(123 * S, at, false, &seen(), straight),
            Step::Done(End::NothingLeft)
        );
    }

    #[test]
    fn a_goal_that_showed_floor_may_be_set_again() {
        let offers = vec![offer(3.0, 2.0, 0.0, 1.0)];
        let mut e = explorer(offers.clone());
        let at = pose(2.0, 2.0, 0.0);
        let mut part = floor();
        part.data[..2000].fill(GRID_UNKNOWN);
        let first = e.step(0, at, false, &Known::of_floor(part), straight);
        assert_eq!(first, Step::Go(offers[0].goal));
        assert_eq!(
            e.step(S, at, false, &seen(), straight),
            Step::Go(offers[0].goal)
        );
    }

    #[test]
    fn a_goal_whose_edge_was_seen_from_afar_is_left_for_the_next() {
        // 12 x 4 m, seen up to `to` m.
        let seen_to = |to: usize| {
            let mut g = Grid::new(0.0, 0.0, 0.05, 240, 80, GRID_UNKNOWN);
            for row in g.data.chunks_mut(240) {
                row[..to * 20].fill(SEEN_FREE);
            }
            Known::of_floor(g)
        };
        let at = pose(1.0, 2.0, 0.0);
        for (drop_seen, toward) in [(false, false), (true, false), (true, true)] {
            let edges = Frontiers {
                drop_seen,
                ..Frontiers::default()
            };
            let mut s: Box<dyn Strategy> = Box::new(edges);
            if toward {
                s = Box::new(Toward {
                    inner: edges,
                    targets: [(11.8, 2.0)].into(),
                });
            }
            let mut e = Explorer::new(ExplorerParams::default(), s).unwrap();
            let Step::Go(first) = e.step(0, at, false, &seen_to(4), straight) else {
                panic!("no first goal");
            };
            // The edge a little on is the goal's own still.
            let mut step = |s: u64, to| e.step(s * S, at, true, &seen_to(to), straight);
            assert_eq!(step(1, 4), Step::Keep);
            assert_eq!(step(2, 5), Step::Keep);
            match step(3, 9) {
                Step::Go(next) => assert!(drop_seen && next.x_m > first.x_m + 3.0),
                step => assert!(!drop_seen && step == Step::Keep),
            }
            assert_eq!(step(4, 9), Step::Keep);
            // With all seen there is nothing left, whether or not the last goal was reached.
            if drop_seen && !toward {
                assert_eq!(step(5, 12), Step::Done(End::NothingLeft));
            }
        }
    }

    #[test]
    fn time_and_distance_end_it_with_a_goal_running() {
        let at = pose(2.0, 2.0, 0.0);
        let p = ExplorerParams::default();
        for (now, x, end) in [
            (p.max_s as u64 * S, 2.0, End::MaxTime),
            (S, 2.0 + p.max_m, End::MaxDistance),
        ] {
            let mut e = explorer(vec![offer(3.0, 2.0, 0.0, 1.0)]);
            assert!(matches!(
                e.step(0, at, false, &seen(), straight),
                Step::Go(_)
            ));
            let step = e.step(now, pose(x, 2.0, 0.0), true, &seen(), straight);
            assert_eq!(step, Step::Done(end));
        }
    }

    #[test]
    fn without_a_way_it_says_whether_the_base_could_turn() {
        let offers = vec![offer(3.0, 2.0, 0.0, 1.0)];
        let none = |_: Pose2, _: Pose2| None;
        let mut e = explorer([offers.clone(), vec![offer(3.0, 3.0, 0.0, 1.0)]].concat());
        let from = e.step(0, pose(2.0, 2.0, 0.0), false, &seen(), straight);
        assert!(matches!(from, Step::Go(_)));
        let step = e.step(S, pose(2.0, 2.0, 0.0), false, &seen(), none);
        assert_eq!(step, Step::Done(End::NoWay));
        // Then in a corner: a turn on the spot is no way out either.
        let mut e = explorer([offers, vec![offer(0.3, 0.3, 90.0, 1.0)]].concat());
        let from = e.step(0, pose(2.0, 2.0, 0.0), false, &seen(), straight);
        assert!(matches!(from, Step::Go(_)));
        let step = e.step(S, pose(0.3, 0.3, 0.0), false, &seen(), none);
        assert_eq!(step, Step::Done(End::NoRoomToTurn));
    }

    /// Boxed, as a caller that picks one at run time has it.
    fn along(targets: &[(f64, f64)], offers: Vec<Offer>) -> Explorer<Box<dyn Strategy>> {
        let strategy: Box<dyn Strategy> = Box::new(Toward {
            inner: Fixed(offers),
            targets: targets.iter().copied().collect(),
        });
        Explorer::new(ExplorerParams::default(), strategy).unwrap()
    }

    fn toward(target: (f64, f64), offers: Vec<Offer>) -> Explorer<Box<dyn Strategy>> {
        along(&[target], offers)
    }

    #[test]
    fn a_target_in_unseen_floor_is_never_a_goal() {
        let at = pose(2.0, 2.0, 0.0);
        let view = offer(1.0, 2.0, 180.0, 1.0);
        // Beside the base, which has no room then, and farther off; then off the map.
        for (x, y, none) in [
            (2.2, 2.0, Step::Wait),
            (4.0, 2.0, Step::Done(End::NothingLeft)),
        ] {
            for cell in [GRID_UNKNOWN, OCCUPIED_CELL] {
                let mut g = floor();
                let (ix, iy) = g.cell_of(x, y).unwrap();
                g.data[iy * g.width + ix] = cell;
                let known = Known::of_floor(g);
                let step = |offers| toward((x, y), offers).step(0, at, false, &known, straight);
                assert_eq!(step(vec![view]), Step::Go(view.goal), "{x} {cell}");
                assert_eq!(step(vec![]), none, "{x} {cell}");
            }
        }
        let step = toward((9.0, 9.0), vec![]).step(0, at, false, &seen(), straight);
        assert_eq!(step, Step::Done(End::NothingLeft));
    }

    #[test]
    fn views_nearer_the_target_win() {
        let mut g = floor();
        g.data[40 * 120 + 100] = GRID_UNKNOWN;
        let known = Known::of_floor(g);
        let at = pose(2.0, 2.0, 0.0);
        let off = offer(1.5, 2.0, 180.0, 5.0);
        let on = |gain| offer(3.0, 2.0, 0.0, gain);
        let go = |gain, route: Route| {
            toward((5.025, 2.025), vec![off, on(gain)]).step(0, at, false, &known, route)
        };
        assert_eq!(go(0.5, straight), Step::Go(on(0.5).goal));
        // It shows too little, or no way leads there: back, as the way may lead round.
        assert_eq!(go(0.1, straight), Step::Go(off.goal));
        let back: Route = |a, b| (b.x_m < a.x_m).then(|| straight(a, b)).flatten();
        assert_eq!(go(0.5, back), Step::Go(off.goal));
    }

    #[test]
    fn a_seen_target_is_gone_to_and_ends_the_run() {
        let at = pose(2.0, 2.0, 0.0);
        let near = offer(3.0, 2.0, 0.0, 50.0);
        let target = Step::Go(pose(4.0, 2.0, 0.0));
        let begun = || {
            let mut e = toward((4.0, 2.0), vec![near]);
            assert_eq!(e.step(0, at, false, &seen(), straight), target);
            e
        };
        // The navigator ends a goal within its tolerance, on any heading.
        let there = pose(3.9, 2.0, 90.0);
        let mut e = begun();
        assert_eq!(e.step(S, there, true, &seen(), straight), Step::Keep);
        let step = e.step(2 * S, there, false, &seen(), straight);
        assert_eq!(step, Step::Done(End::Reached));
        // Stopped on the way there: tried again from nearer by, and then not from the same place.
        let mut e = begun();
        let on = pose(2.5, 2.0, 0.0);
        assert_eq!(e.step(S, on, false, &seen(), straight), target);
        assert_eq!(
            e.step(2 * S, on, false, &seen(), straight),
            Step::Go(near.goal)
        );
        // Farther off, but from somewhere else a way may be open.
        let Step::Go(again) = e.step(3 * S, pose(2.0, 3.0, 0.0), false, &seen(), straight) else {
            panic!("the target is not tried again");
        };
        assert_eq!(spot(&again), (4.0, 2.0));
        // No path: the views go on.
        let short: Route = |a, b| (b.x_m < 3.5).then(|| straight(a, b)).flatten();
        let step = toward((4.0, 2.0), vec![near]).step(0, at, false, &seen(), short);
        assert_eq!(step, Step::Go(near.goal));
        // There to begin with.
        let step = toward((2.0, 2.0), vec![near]).step(0, at, false, &seen(), straight);
        assert_eq!(step, Step::Done(End::Reached));
        // Or with the last metre of the budget.
        let mut e = begun();
        e.driven_m = e.params.max_m;
        let step = e.step(S, there, false, &seen(), straight);
        assert_eq!(step, Step::Done(End::Reached));
    }

    /// A planner that knows of ways over unseen floor.
    struct Bold {
        ahead: Ahead,
        nearest: Option<Pose2>,
        route: Route,
    }

    impl Ways for Bold {
        fn route(&mut self, from: Pose2, to: Pose2) -> Option<Vec<(f64, f64)>> {
            (self.route)(from, to)
        }
        fn ahead(&mut self, _: Pose2, _: Pose2) -> Ahead {
            self.ahead
        }
        fn nearest(&mut self, _: Pose2, _: Pose2) -> Option<Pose2> {
            self.nearest
        }
    }

    /// [`floor`] with the target's cell not seen.
    fn all_but_the_target() -> Known {
        let mut g = floor();
        let (ix, iy) = g.cell_of(5.025, 2.025).unwrap();
        g.data[iy * g.width + ix] = GRID_UNKNOWN;
        Known::of_floor(g)
    }

    #[test]
    fn over_unseen_floor_it_goes_on_before_it_gets_to_the_end_of_what_was_seen() {
        let known = all_but_the_target();
        let mut e = toward((5.025, 2.025), vec![offer(2.0, 3.0, 90.0, 50.0)]);
        let mut to = |t: u64, x, stop, known: &Known| {
            let mut ways = Bold {
                ahead: Ahead::To(pose(stop, 2.0, 0.0)),
                nearest: None,
                route: straight,
            };
            e.step_by(t, pose(x, 2.0, 0.0), true, known, &mut ways)
        };
        let go = |x| Step::Go(pose(x, 2.0, 0.0));
        // Before the goals of the strategy, whatever they show.
        assert_eq!(to(0, 1.0, 3.0, &known), go(3.0));
        assert_eq!(to(5 * S, 1.5, 4.0, &known), Step::Keep, "too early");
        assert_eq!(to(6 * S, 2.5, 3.1, &known), Step::Keep, "no farther");
        assert_eq!(
            to(6 * S + S / 2, 2.5, 4.0, &known),
            Step::Keep,
            "just looked"
        );
        assert_eq!(
            to(7 * S, 2.5, 4.0, &known),
            Step::Keep,
            "it waits longer after a look that showed no more"
        );
        assert_eq!(to(8 * S, 2.5, 4.0, &known), go(4.0));
        // Seen by now: straight to it.
        let Step::Go(last) = to(9 * S, 3.5, 4.5, &seen()) else {
            panic!("it does not go to the target");
        };
        assert_eq!(spot(&last), (5.025, 2.025));
    }

    /// The last metre is blocked by what the map does not show.
    #[test]
    fn a_target_given_up_is_not_taken_up_again_from_the_same_spot() {
        let mut e = toward((5.025, 2.025), vec![]);
        let at = pose(4.2, 2.0, 0.0);
        let mut ways = Bold {
            ahead: Ahead::To(pose(4.7, 2.0, 0.0)),
            nearest: None,
            route: straight,
        };
        let (mut goals, mut active) = (0, false);
        for t in 0..60 {
            // The follower gives each goal up after two seconds.
            let runs = active && t % 3 != 0;
            match e.step_by(t * S, at, runs, &seen(), &mut ways) {
                Step::Go(_) => (goals, active) = (goals + 1, true),
                Step::Done(_) => break,
                _ => active = runs,
            }
        }
        assert!(e.step_by(60 * S, at, false, &seen(), &mut ways) != Step::Keep);
        assert!(goals <= 3, "{goals}");
    }

    /// As a person would who sends it there again; a second time from the same spot it is over.
    #[test]
    fn a_target_given_up_is_tried_once_more_when_the_patience_is_over() {
        let patience_s = 5.0;
        let goals = |patience_s, targets: &[(f64, f64)]| {
            let toward = Toward {
                inner: Fixed(vec![offer(4.0, 2.5, 0.0, 50.0)]),
                targets: targets.iter().copied().collect(),
            };
            let params = ExplorerParams {
                patience_s,
                ..ExplorerParams::default()
            };
            let mut e = Explorer::new(params, toward).unwrap();
            let at = pose(4.2, 2.0, 0.0);
            let mut ways = Bold {
                ahead: Ahead::To(pose(4.7, 2.0, 0.0)),
                nearest: None,
                route: straight,
            };
            let (mut goals, mut active) = (Vec::new(), false);
            for t in 0..90 {
                let runs = active && t % 3 != 0;
                match e.step_by(t * S, at, runs, &seen(), &mut ways) {
                    Step::Go(_) => (goals, active) = ([goals, vec![t]].concat(), true),
                    Step::Done(_) => return goals,
                    _ => active = runs,
                }
            }
            panic!("no end: {goals:?}");
        };
        let place = [(5.025, 2.025)];
        let (once, twice) = (goals(0.0, &place), goals(patience_s, &place));
        assert_eq!(twice.len(), 2 * once.len(), "{once:?} {twice:?}");
        let gap = twice[once.len()] - twice[once.len() - 1];
        assert!(gap as f64 >= patience_s, "{twice:?}");
        // What showed nothing on the way to nowhere is not looked at again.
        assert_eq!(goals(patience_s, &[]).len(), goals(0.0, &[]).len());
    }

    /// Somebody steps in front of it, and aside again.
    #[test]
    fn with_no_way_it_waits_as_long_as_it_has_patience() {
        let patient = ExplorerParams {
            patience_s: 5.0,
            ..ExplorerParams::default()
        };
        let known = seen();
        let at = pose(3.0, 2.0, 0.0);
        let begun = || {
            let toward = Toward {
                inner: Fixed(vec![]),
                targets: [(5.025, 2.025)].into(),
            };
            let mut e = Explorer::new(patient, toward).unwrap();
            let step = e.step(0, pose(2.0, 2.0, 0.0), false, &known, straight);
            assert!(matches!(step, Step::Go(_)));
            e
        };
        let mut e = begun();
        assert_eq!(e.step(S, at, false, &known, |_, _| None), Step::Wait);
        assert_eq!(e.step(5 * S, at, false, &known, |_, _| None), Step::Wait);
        assert!(matches!(
            e.step(6 * S - 1, at, false, &known, straight),
            Step::Go(_)
        ));
        let mut e = begun();
        assert_eq!(e.step(S, at, false, &known, |_, _| None), Step::Wait);
        let step = e.step(6 * S, at, false, &known, |_, _| None);
        assert_eq!(step, Step::Done(End::NoWay));
    }

    /// The pose is never twice the same, also of a base that stands. The views from where it stands are then not either.
    #[test]
    fn with_a_pose_that_wavers_it_comes_to_an_end_as_soon() {
        let known = strip();
        let cone = Cone {
            ahead_m: 0.2,
            near_m: 0.8,
            far_m: 1.9,
            half_angle_rad: 0.4,
        };
        let steps = |waver: f64| {
            let toward = Toward {
                inner: Views::new(cone).unwrap(),
                targets: [(3.0, 3.5)].into(),
            };
            let mut e = Explorer::new(ExplorerParams::default(), toward).unwrap();
            let on = pose(3.0, 2.0, 0.0);
            let mut ways = Bold {
                ahead: Ahead::To(on),
                nearest: None,
                route: |_, _| None,
            };
            let step = e.step_by(0, pose(2.0, 2.0, 0.0), false, &known, &mut ways);
            assert_eq!(step, Step::Go(on));
            ways.ahead = Ahead::NoWay;
            (1..100).position(|k| {
                let off = waver * f64::from(k % 3 - 1);
                let at = pose(3.0 + 0.003 * off, 2.0 - 0.003 * off, 0.1 * off);
                let step = e.step_by(k as u64 * S, at, false, &known, &mut ways);
                matches!(step, Step::Done(_))
            })
        };
        let still = steps(0.0).expect("an end");
        assert!(still > 1, "one step is no round");
        assert_eq!(steps(1.0), Some(still));
    }

    /// The patience is for a way that has closed. This one has been shut all the way to the nearest place.
    #[test]
    fn at_the_nearest_place_it_has_been_patient_on_the_way_there() {
        let known = all_but_the_target();
        let near = pose(4.0, 2.0, 0.0);
        let over = |ahead, took_s: u64| {
            let params = ExplorerParams {
                patience_s: 5.0,
                ..ExplorerParams::default()
            };
            let toward = Toward {
                inner: Fixed(vec![]),
                targets: [(5.025, 2.025)].into(),
            };
            let mut e = Explorer::new(params, toward).unwrap();
            let mut ways = Bold {
                ahead,
                nearest: Some(near),
                route: |_, _| None,
            };
            let step = e.step_by(0, pose(2.0, 2.0, 0.0), false, &known, &mut ways);
            assert_eq!(step, Step::Go(near));
            ways.ahead = Ahead::NoWay;
            let mut ends = (0..30u64).map(|k| {
                let now_ns = took_s * S + k * S / 2;
                e.step_by(now_ns, near, false, &known, &mut ways)
            });
            ends.position(|s| s == Step::Done(End::Nearest)).unwrap()
        };
        // It tries once more what it has given up.
        assert!(over(Ahead::Nearest(near), 20) <= 1);
        assert!(over(Ahead::NoWay, 20) <= 1);
        assert!(over(Ahead::Nearest(near), 2) >= 6);
        assert!(over(Ahead::To(near), 20) >= 10, "that way has just ended");
    }

    /// With a patience of 5 s, and goals of no strategy.
    fn patient() -> Explorer<Toward<Fixed>> {
        let params = ExplorerParams {
            patience_s: 5.0,
            ..ExplorerParams::default()
        };
        let toward = Toward {
            inner: Fixed(vec![]),
            targets: [(5.025, 2.025)].into(),
        };
        Explorer::new(params, toward).unwrap()
    }

    /// On its way a way opens, and shuts again when it is there: what it has driven was no patience.
    #[test]
    fn a_way_that_opens_begins_the_patience_anew() {
        let known = all_but_the_target();
        let near = pose(4.0, 2.0, 0.0);
        for open in [Ahead::Here, Ahead::To(pose(4.0, 2.0, 5.0))] {
            for is_active in [false, true] {
                let mut e = patient();
                let mut ways = Bold {
                    ahead: Ahead::Nearest(near),
                    nearest: Some(near),
                    route: |_, _| None,
                };
                let step = e.step_by(0, pose(2.0, 2.0, 0.0), false, &known, &mut ways);
                assert_eq!(step, Step::Go(near));
                ways.ahead = open;
                e.step_by(20 * S, near, is_active, &known, &mut ways);
                ways.ahead = Ahead::Nearest(near);
                let end = (0..30u64).find(|k| {
                    let now_ns = 20 * S + (k + 1) * S / 2;
                    let step = e.step_by(now_ns, near, false, &known, &mut ways);
                    step == Step::Done(End::Nearest)
                });
                assert!(end.unwrap() >= 9, "{open:?}, {is_active}: {end:?}");
            }
        }
    }

    /// From each of two places the other one is nearest: it has been to both, and that is the end.
    #[test]
    fn between_two_nearest_places_it_does_not_go_to_and_fro() {
        let known = all_but_the_target();
        let (a, b) = (pose(3.0, 1.0, 0.0), pose(3.0, 3.0, 0.0));
        let (mut e, mut at) = (patient(), pose(2.0, 1.9, 0.0));
        let (mut goals, mut end) = (Vec::new(), None);
        for k in 0..600u64 {
            let goal = goals.last().copied().unwrap_or(at);
            let (dx, dy) = (goal.x_m - at.x_m, goal.y_m - at.y_m);
            let far_m = dx.hypot(dy);
            let part = (0.1 / far_m).min(1.0);
            if far_m > 0.0 {
                (at.x_m, at.y_m) = (at.x_m + part * dx, at.y_m + part * dy);
            }
            let mut ways = Bold {
                ahead: Ahead::Nearest(if at.y_m < 2.0 { b } else { a }),
                nearest: Some(if at.y_m < 2.0 { b } else { a }),
                route: |_, _| None,
            };
            match e.step_by(k * S / 2, at, far_m > 0.1, &known, &mut ways) {
                Step::Go(goal) => goals.push(goal),
                Step::Done(why) => {
                    end = Some(why);
                    break;
                }
                _ => {}
            }
        }
        assert_eq!(end, Some(End::Nearest), "{} goals", goals.len());
        // Once more each when the patience is over.
        assert!(goals.len() <= 4, "{goals:?}");
    }

    /// A planner may know the nearest place by [`Ways::ahead`] alone.
    #[test]
    fn the_nearest_place_of_a_way_ahead_is_an_end_by_itself() {
        let known = all_but_the_target();
        let near = pose(4.0, 2.0, 0.0);
        let mut e = patient();
        let mut ways = Bold {
            ahead: Ahead::Nearest(near),
            nearest: None,
            route: |_, _| None,
        };
        let step = e.step_by(0, pose(2.0, 2.0, 0.0), false, &known, &mut ways);
        assert_eq!(step, Step::Go(near));
        let mut ends = (0..30u64).filter_map(|k| {
            let now_ns = 20 * S + k * S / 2;
            match e.step_by(now_ns, near, false, &known, &mut ways) {
                Step::Done(end) => Some((k, end)),
                _ => None,
            }
        });
        let (k, end) = ends.next().unwrap();
        assert!(end == End::Nearest && k <= 1, "{end:?} after {k}");
    }

    /// A planner that has a way but cannot begin it here may from a little farther back.
    #[test]
    fn a_look_from_farther_back_is_taken_where_the_way_on_cannot_be_begun() {
        let known = all_but_the_target();
        let from = |ahead, back| {
            let mut e = toward((5.025, 2.025), vec![offer(back, 2.0, 0.0, 50.0)]);
            let mut ways = Bold {
                ahead,
                nearest: None,
                route: straight,
            };
            e.step_by(0, pose(3.0, 2.0, 0.0), false, &known, &mut ways)
        };
        let back = Step::Go(pose(2.2, 2.0, 0.0));
        assert_eq!(from(Ahead::Here, 2.2), back);
        assert_ne!(from(Ahead::NoWay, 2.2), back);
        assert!(!matches!(from(Ahead::Here, 1.5), Step::Go(_)));
        assert!(matches!(from(Ahead::NotAsked, 1.5), Step::Go(_)));
    }

    /// Who walks through its way closes it for a moment only.
    #[test]
    fn it_waits_for_a_way_that_has_closed_before_it_goes_as_near_as_it_can() {
        let known = all_but_the_target();
        let at = pose(2.0, 2.0, 0.0);
        let (on, near) = (pose(3.0, 2.0, 0.0), pose(3.0, 3.0, 0.0));
        let bold = |ahead| Bold {
            ahead,
            nearest: Some(near),
            route: straight,
        };
        let (mut open, mut shut) = (bold(Ahead::To(on)), bold(Ahead::NoWay));
        let begun = |ways: &mut Bold| {
            let params = ExplorerParams {
                patience_s: 5.0,
                ..ExplorerParams::default()
            };
            let toward = Toward {
                inner: Fixed(vec![]),
                targets: [(5.025, 2.025)].into(),
            };
            let mut e = Explorer::new(params, toward).unwrap();
            (e.step_by(0, at, false, &known, ways), e)
        };
        let (step, mut e) = begun(&mut open);
        assert_eq!(step, Step::Go(on));
        assert_eq!(e.step_by(S, at, false, &known, &mut shut), Step::Wait);
        assert_eq!(
            e.step_by(6 * S - 1, at, false, &known, &mut shut),
            Step::Wait
        );
        // Open again it goes on, and the next time it waits as long.
        let on = pose(4.0, 2.0, 0.0);
        open.ahead = Ahead::To(on);
        assert_eq!(
            e.step_by(6 * S - 1, at, false, &known, &mut open),
            Step::Go(on)
        );
        assert_eq!(e.step_by(7 * S, at, false, &known, &mut shut), Step::Wait);
        assert_eq!(
            e.step_by(12 * S, at, false, &known, &mut shut),
            Step::Go(near)
        );
        // Nothing has closed what was never open.
        assert_eq!(begun(&mut shut).0, Step::Go(near));
    }

    #[test]
    fn where_no_way_leads_it_goes_as_near_as_it_can_and_says_so() {
        let known = all_but_the_target();
        let mut shut = Bold {
            ahead: Ahead::NoWay,
            nearest: Some(pose(4.0, 2.0, 0.0)),
            route: straight,
        };
        let begun = |ways: &mut Bold| {
            let mut e = toward((5.025, 2.025), vec![offer(2.0, 3.0, 90.0, 50.0)]);
            let step = e.step_by(0, pose(2.0, 2.0, 0.0), false, &known, ways);
            assert_eq!(step, Step::Go(pose(4.0, 2.0, 0.0)));
            e
        };
        let there = pose(4.0, 2.0, 0.0);
        let step = begun(&mut shut).step_by(S, there, false, &known, &mut shut);
        assert_eq!(step, Step::Done(End::Nearest));
        // There it is over with no room to turn too; elsewhere it may only have to be backed out.
        let mut narrow = strip();
        let (ix, iy) = narrow.floor().cell_of(5.025, 2.025).unwrap();
        let mut g = narrow.floor().clone();
        g.data[iy * g.width + ix] = GRID_UNKNOWN;
        narrow = Known::of_floor(g);
        let step = begun(&mut shut).step_by(S, there, false, &narrow, &mut shut);
        assert_eq!(step, Step::Done(End::Nearest));
        let mut e = toward((5.025, 2.025), vec![]);
        shut.ahead = Ahead::To(pose(3.0, 2.0, 0.0));
        // No turn on the spot.
        shut.route = |a, b| (spot(&a) != spot(&b)).then(|| vec![spot(&a), spot(&b)]);
        let step = e.step_by(0, pose(2.0, 2.0, 0.0), false, &narrow, &mut shut);
        assert_eq!(step, Step::Go(pose(3.0, 2.0, 0.0)));
        (shut.ahead, shut.nearest) = (Ahead::NoWay, Some(pose(3.0, 2.0, 0.0)));
        let step = e.step_by(S, pose(3.0, 2.0, 0.0), false, &narrow, &mut shut);
        assert_eq!(step, Step::Done(End::NoRoomToTurn));
        // Not begun and no nearer spot: somebody may drive it on.
        shut.nearest = Some(pose(2.0, 2.0, 0.0));
        let mut e = toward((5.025, 2.025), vec![]);
        let step = e.step_by(0, pose(2.0, 2.0, 0.0), false, &narrow, &mut shut);
        assert_eq!(step, Step::Wait);
    }

    #[test]
    fn there_covers_what_planner_and_follower_leave() {
        let left = crate::planner::PlanOpts::default().goal_tolerance_m
            + crate::follow::FollowParams::default().xy_tol_m;
        assert!(THERE_M >= left);
    }

    #[test]
    fn a_target_behind_a_thin_wall_is_not_reached() {
        let at = pose(2.0, 2.0, 0.0);
        let mut g = floor();
        let (ix, _) = g.cell_of(2.1, 2.0).unwrap();
        for iy in 0..g.height {
            g.data[iy * g.width + ix] = OCCUPIED_CELL;
        }
        let known = Known::of_floor(g);
        // No floor leads round it either.
        let step = toward((2.2, 2.0), vec![]).step(0, at, false, &known, straight);
        assert_eq!(step, Step::Wait);
    }

    #[test]
    fn a_target_takes_the_heading_of_its_way() {
        let mut asked = f64::INFINITY;
        let step =
            toward((4.0, 3.0), vec![]).step(0, pose(2.0, 2.0, 0.0), false, &seen(), |a, b| {
                asked = b.theta_rad;
                Some(vec![spot(&a), (4.0, 2.0), spot(&b), spot(&b)])
            });
        assert_eq!(step, Step::Go(pose(4.0, 3.0, 90.0)));
        assert!(asked.is_nan());
    }

    #[test]
    fn targets_on_the_way_are_passed_without_a_stop() {
        let targets = [(3.0, 2.0), (4.0, 2.0), (5.0, 2.0)];
        let mut e = along(&targets, vec![]);
        let go = |x| Step::Go(pose(x, 2.0, 0.0));
        let mut step =
            |t: u64, x, active| e.step(t * S, pose(x, 2.0, 0.0), active, &seen(), straight);
        assert_eq!(step(0, 2.0, false), go(3.0));
        assert_eq!(step(1, 2.5, true), Step::Keep);
        assert_eq!(step(2, 2.7, true), go(4.0));
        // A jump of the pose over one: it is gone back to.
        assert_eq!(step(3, 4.6, true), Step::Keep);
        assert_eq!(step(4, 3.8, true), go(5.0));
        assert_eq!(
            step(5, 4.8, true),
            Step::Keep,
            "the last one: up to its end"
        );
        assert_eq!(step(6, 4.9, false), Step::Done(End::Reached));
    }

    #[test]
    fn nothing_farther_from_the_target_while_a_nearer_goal_is_untried() {
        let at = pose(2.0, 2.0, 0.0);
        let mut g = floor();
        g.data[40 * 120 + 100] = GRID_UNKNOWN;
        let known = Known::of_floor(g);
        let nearer = |k: usize| offer(2.5 + 0.2 * k as f64, 2.0, 0.0, 1.0);
        let turn = offer(2.0, 2.0, 180.0, 5.0);
        let offers: Vec<Offer> = (0..=TRIES).map(nearer).chain([turn]).collect();
        let last = nearer(TRIES).goal;
        let mut e = toward((5.025, 2.025), offers);
        let way = |a, b: Pose2| (b == last).then(|| straight(a, b)).flatten();
        assert_eq!(e.step(0, at, false, &known, way), Step::Keep);
        assert_eq!(e.step(S, at, false, &known, way), Step::Go(last));
    }

    #[test]
    fn turns_on_the_spot_count_as_tries_and_cost_the_way_their_route_takes() {
        let at = pose(1.0, 2.0, 0.0);
        let turns: Vec<Offer> = (1..=TRIES + 2)
            .map(|k| offer(1.0, 2.0, 40.0 + 10.0 * k as f64, 1.0))
            .collect();
        let last = turns[TRIES + 1].goal;
        let mut e = explorer(turns.clone());
        for (want, tries) in [(Step::Keep, TRIES), (Step::Go(last), 2)] {
            let mut asked = 0;
            let step = e.step(0, at, false, &strip(), |a, b| {
                asked += 1;
                (b == last).then(|| straight(a, b)).flatten()
            });
            assert_eq!((step, asked), (want, tries));
        }
        // Out for 3 m and back to turn: a view a little way on is sooner had.
        let on = offer(1.5, 2.0, 0.0, 1.0);
        let step = explorer(vec![turns[0], on]).step(0, at, false, &strip(), |a, b| {
            let out = (4.0, 2.0);
            Some(if spot(&a) == spot(&b) {
                vec![spot(&a), out, spot(&b)]
            } else {
                vec![spot(&a), spot(&b)]
            })
        });
        assert_eq!(step, Step::Go(on.goal));
    }

    #[test]
    fn a_base_driven_on_before_the_start_finds_what_it_could_not() {
        // Nothing to see yet, without room: it waits, and with room it is over.
        let at = pose(1.0, 2.0, 0.0);
        let mut e = explorer(vec![]);
        assert_eq!(e.step(0, at, false, &strip(), straight), Step::Wait);
        assert_eq!(
            e.step(S, at, false, &seen(), straight),
            Step::Done(End::NothingLeft)
        );
        // Five without a way and more untried; 1 m on there is one to the first.
        let offers: Vec<Offer> = (0..7)
            .map(|k| offer(3.0, 1.0 + 0.3 * f64::from(k), 0.0, 1.0))
            .collect();
        let mut e = explorer(offers.clone());
        assert_eq!(e.step(0, at, false, &seen(), |_, _| None), Step::Keep);
        let mut asked = Vec::new();
        e.step(S, pose(2.0, 2.0, 0.0), false, &seen(), |_, b| {
            asked.push(b);
            None
        });
        assert!(asked.contains(&offers[3].goal), "{asked:?}");
    }

    #[test]
    fn parameters_that_cannot_work_are_refused() {
        for bad in [
            ExplorerParams {
                clearance_m: 0.0,
                ..Default::default()
            },
            ExplorerParams {
                max_s: f64::INFINITY,
                ..Default::default()
            },
        ] {
            assert!(Explorer::new(bad, Fixed(vec![])).is_err(), "{bad:?}");
        }
        let lost: Box<dyn Strategy> = Box::new(Frontiers {
            reached_m: f64::NAN,
            ..Frontiers::default()
        });
        assert!(Explorer::new(ExplorerParams::default(), lost).is_err());
    }
}
