//! A goal's supervision as a pure state machine: what to do when the path is blocked, when the
//! guard keeps stopping the base, when the base makes no progress, and whom to ask when its own
//! recovery runs out.
//!
//! The navigator proposes, the guard disposes. It holds the goal, the kept path and the
//! controller; it never plans, never reads a clock and never drives. The host feeds it events and
//! serves what it asks for, each tick, in this order:
//!
//! 1. [`Navigator::plan_request`]: a plan the navigator is owed. The host plans it (on a copy of
//!    its map cleared round the base when [`PlanRequest::clear_around_m`] says so, keep-out
//!    zones painted after the clearing) and answers with [`Navigator::plan_result`], now or on a
//!    later tick.
//! 2. [`Navigator::tick`]: the twist it proposes, rest unless it is following.
//! 3. One guard pass on the proposal ([`guard_aimed`](crate::guard::guard_aimed) or
//!    [`guard_zoned`](crate::guard::guard_zoned)), then [`Navigator::judged`] with the verdict.
//! 4. An operator who took the base this tick: [`Navigator::pause`].
//!
//! The controller is told the base stopped ([`Controller::note_stopped`]) once on the first tick
//! that rests after it drove and on a pause, so a goal set or resumed after rest starts from
//! standstill while a goal that preempts within the tick keeps its speed.
//!
//! Recovery, in the order it is tried: a block on the kept path is confirmed over several crops,
//! not believed on one; a replan round it is taken at once when it is not much longer; a base
//! that cannot avoid the block parks while it waits, unless the block is still far off
//! ([`NavigatorParams::park_within_m`]); after a planner refusal the map round the
//! base is cleared once per goal; a base the guard keeps stopping is rerouted another way; a base
//! that makes no progress is planned again once. When recovery runs out the goal aborts with the
//! cause's reason ([`OnBlock::Recover`]), or the navigator parks in [`NavState::Blocked`] with a
//! [`BlockedReport`] and waits for [`Navigator::resolve`] ([`OnBlock::Ask`]).
//!
//! Every transition goes through [`state::next`](crate::state::next). Time is passed in as
//! `now_ns`; the same events give the same states on any machine.

use std::fmt;

use crate::cells::is_occupied;
use crate::check::{non_negative, positive};

use crate::blocked::options::{RerouteOpt, to_path};
use crate::controller::{ControlInput, ControlStep, Controller, LocalController, Mover};
use crate::costmap::FREE_LOGIT;
use crate::follow::{Base, DiffTwist};
use crate::footprint::{Footprint, Points};
use crate::guard::{Aimed, StopReason, Verdict};
use crate::planner::{Leg, PlanError, first_blocked, legs_blocked, legs_clear, path_length};
use crate::state::{AbortReason, Choice, Event, NavState, next};
use crate::{Grid, Pose2};

#[cfg(test)]
mod tests;

/// What the navigator does when its own recovery runs out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum OnBlock {
    /// Abort the goal with the cause's [`AbortReason`].
    #[default]
    Recover,
    /// Park in [`NavState::Blocked`] with a [`BlockedReport`] and wait for [`Navigator::resolve`].
    Ask,
}

/// The navigator's knobs. Seconds and metres; every default is a trade between giving up early
/// and standing still long.
///
/// The defaults are scaled to the simulator's base and rates: 5 cm cells, a crop every 0.1 s, a
/// 0.3 m/s top speed and an outline about 0.8 m across. In those units:
///
/// - Confirming a block: two crops out of three, so one misread crop is never believed;
///   `block_window_s` (1.5 s) still holds three crops from a host that crops at 2 Hz.
/// - Detours: `detour_extra_m` (1 m) is about the outline's width, the price of going round an
///   object the base's own size; `detour_extra_frac` lets a long path take a longer one;
///   `detour_unknown_m` is one cell. A hold reroute may cost twice `detour_extra_m`.
/// - "Another way": `reroute_apart_m` is two cells, past the noise of drawing a path on cells;
///   `reroute_rejoin_m` and `progress_m` are one second of driving at top speed.
/// - Holds: `guard_held_s` (5 s) lets someone crossing in front pass before the base reroutes.
/// - Progress: `progress_window_s` (20 s) is longer than `block_timeout_s` plus `guard_held_s`, so
///   the block and hold recoveries act first; `near_goal_m` is a few goal tolerances, where the
///   slow approach and the final turn move the base little.
/// - Clearing: `clear_margin_m` (0.3 m) is most of the band between the outline and the default
///   inflation radius.
///
/// A base, a sensor or rates far from these want their own values.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct NavigatorParams {
    /// What happens when recovery runs out.
    pub on_block: OnBlock,
    /// A block is confirmed when this many crops read the kept path blocked...
    pub block_hits: u32,
    /// ...out of the newest this many crops...
    pub block_window: u32,
    /// ...none older than this beside the newest, s. A single crop is never believed on its own,
    /// and no new crop is no new reading: crops that stop coming leave the count where it stands.
    pub block_window_s: f64,
    /// A controller that steers round blocks ([`Controller::avoids`]) still parks when the block
    /// is nearer than this, m: a sensor's blind zone. Zero: it never parks.
    pub near_block_m: f64,
    /// Any other controller parks for a block on its path only when it is nearer than this, m, and
    /// drives on towards one farther off while a way round is looked for. It then stands for one more
    /// plan where the way round begins at a place it has left. `None`: it always parks. Zero: it
    /// never parks for being near.
    pub park_within_m: Option<f64>,
    /// The kept path is checked with an outline this much smaller all round, m: a path with no room to
    /// spare would read blocked by the noise of the sensors alone. The guard keeps the whole outline:
    /// with more slack than the outline has padding, a real block is found by the guard alone and
    /// ends as [`BlockCause::GuardHeld`]. The ring of [`INSCRIBED`](crate::costmap::INSCRIBED) cells,
    /// all there is for a circle without [`View::points`], does not shrink.
    pub block_slack_m: f64,
    /// Between two plan requests while a block stands, s.
    pub replan_period_s: f64,
    /// In [`NavState::Planning`] this long without a plan: the goal aborts, s.
    pub plan_timeout_s: f64,
    /// Recoverable planner refusals in planning before the goal aborts.
    pub max_plan_failures: u32,
    /// A replan round a block is taken at once when it is at most this much longer than what is
    /// left of the kept path, m...
    pub detour_extra_m: f64,
    /// ...or this share of what is left, whichever is larger...
    pub detour_extra_frac: f64,
    /// ...and has no more than this of its length over unknown cells, m.
    pub detour_unknown_m: f64,
    /// Under [`OnBlock::Recover`] a longer clear replan is taken once the block stood this
    /// long, s.
    pub detour_wait_s: f64,
    /// A confirmed block with no usable replan for this long ends recovery, s.
    pub block_timeout_s: f64,
    /// Under [`OnBlock::Ask`], parked on a block this long: the report is issued, s.
    pub ask_after_s: f64,
    /// After a recoverable plan refusal, before the request that clears round the base, s.
    pub clear_wait_s: f64,
    /// Added to the outline's circumscribed radius for the clearing, m.
    pub clear_margin_m: f64,
    /// The guard kept stopping the base for this long: it is held, s.
    pub guard_held_s: f64,
    /// No stop for this long: a hold is over, s. A held base is stopped on most ticks, not on
    /// every one.
    pub hold_release_s: f64,
    /// Stopped this long while the controller reports
    /// [`fell_back`](crate::controller::ControlStep::fell_back): no free rollout, s.
    pub no_rollout_s: f64,
    /// Reroutes out of a hold, per goal.
    pub hold_reroutes_max: u32,
    /// A reroute out of a hold may be this much longer than what is left of the kept path, m.
    pub hold_detour_extra_m: f64,
    /// A reroute out of a hold must go another way: some point of it this far off the kept
    /// path...
    pub reroute_apart_m: f64,
    /// ...counted only past this distance from the base, m.
    pub reroute_rejoin_m: f64,
    /// The base must move this far...
    pub progress_m: f64,
    /// ...every this long, s...
    pub progress_window_s: f64,
    /// ...unless it is this close to the goal, m.
    pub near_goal_m: f64,
    /// Blocked on the path, which then reads clear this long: following carries on, s.
    pub clear_confirm_s: f64,
    /// A [`Choice::Wait`] lasts this long, then the report is issued again, s.
    pub wait_s: f64,
    /// Blocked this long in all, per goal: the goal aborts, s.
    pub blocked_budget_s: f64,
}

impl Default for NavigatorParams {
    fn default() -> Self {
        Self {
            on_block: OnBlock::Recover,
            block_hits: 2,
            block_window: 3,
            block_window_s: 1.5,
            near_block_m: 0.0,
            park_within_m: None,
            block_slack_m: 0.0,
            replan_period_s: 1.0,
            plan_timeout_s: 10.0,
            max_plan_failures: 3,
            detour_extra_m: 1.0,
            detour_extra_frac: 0.3,
            detour_unknown_m: 0.05,
            detour_wait_s: 2.0,
            block_timeout_s: 10.0,
            ask_after_s: 0.5,
            clear_wait_s: 1.0,
            clear_margin_m: 0.3,
            guard_held_s: 5.0,
            hold_release_s: 1.0,
            no_rollout_s: 0.5,
            hold_reroutes_max: 2,
            hold_detour_extra_m: 2.0,
            reroute_apart_m: 0.1,
            reroute_rejoin_m: 0.3,
            progress_m: 0.3,
            progress_window_s: 20.0,
            near_goal_m: 0.3,
            clear_confirm_s: 0.5,
            wait_s: 10.0,
            blocked_budget_s: 120.0,
        }
    }
}

impl NavigatorParams {
    /// Refuse a set the navigator cannot run.
    pub fn validate(&self) -> Result<(), String> {
        non_negative(&[
            ("block_window_s", self.block_window_s),
            ("near_block_m", self.near_block_m),
            ("park_within_m", self.park_within_m.unwrap_or(0.0)),
            ("block_slack_m", self.block_slack_m),
            ("detour_extra_m", self.detour_extra_m),
            ("detour_extra_frac", self.detour_extra_frac),
            ("detour_unknown_m", self.detour_unknown_m),
            ("detour_wait_s", self.detour_wait_s),
            ("block_timeout_s", self.block_timeout_s),
            ("ask_after_s", self.ask_after_s),
            ("clear_wait_s", self.clear_wait_s),
            ("clear_margin_m", self.clear_margin_m),
            ("hold_release_s", self.hold_release_s),
            ("no_rollout_s", self.no_rollout_s),
            ("hold_detour_extra_m", self.hold_detour_extra_m),
            ("reroute_apart_m", self.reroute_apart_m),
            ("reroute_rejoin_m", self.reroute_rejoin_m),
            ("progress_m", self.progress_m),
            ("near_goal_m", self.near_goal_m),
            ("clear_confirm_s", self.clear_confirm_s),
            ("wait_s", self.wait_s),
            ("blocked_budget_s", self.blocked_budget_s),
        ])?;
        positive(&[
            ("replan_period_s", self.replan_period_s),
            ("plan_timeout_s", self.plan_timeout_s),
            ("guard_held_s", self.guard_held_s),
            ("progress_window_s", self.progress_window_s),
        ])?;
        if !(1 <= self.block_hits
            && self.block_hits <= self.block_window
            && self.block_window <= 16)
        {
            return Err(format!(
                "block_hits {} and block_window {} must hold 1 <= hits <= window <= 16",
                self.block_hits, self.block_window
            ));
        }
        if self.max_plan_failures == 0 {
            return Err("max_plan_failures must be >= 1".into());
        }
        Ok(())
    }
}

/// Why the base is not getting on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockCause {
    /// The kept path is blocked on the crop and no usable replan came.
    PathBlocked,
    /// The guard stopped every command; the reason of the last stop.
    GuardHeld(StopReason),
    /// The base did not move `progress_m` in `progress_window_s`.
    NoProgress,
    /// The controller found nothing free to drive and the guard held its fallback.
    NoFreeRollout,
}

impl BlockCause {
    /// `path_blocked`, `guard_held`, `no_progress` or `no_free_rollout`.
    pub fn name(self) -> &'static str {
        match self {
            Self::PathBlocked => "path_blocked",
            Self::GuardHeld(_) => "guard_held",
            Self::NoProgress => "no_progress",
            Self::NoFreeRollout => "no_free_rollout",
        }
    }

    /// The reason a goal this cause ends aborts with.
    pub fn abort_reason(self) -> AbortReason {
        match self {
            Self::PathBlocked => AbortReason::Blocked,
            Self::GuardHeld(_) | Self::NoFreeRollout => AbortReason::GuardHeld,
            Self::NoProgress => AbortReason::NoProgress,
        }
    }
}

/// What one tick reads. Borrowed for the tick.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    pub now_ns: u64,
    pub pose: Pose2,
    /// The cost crop round the base, `None` when there is none.
    pub crop: Option<&'a Grid<u8>>,
    /// Changes whenever `crop` is a new one: a block is counted once per crop, not per tick.
    pub crop_seq: u64,
    /// What the sensors see now, by the crop's own cells and no older than it: give what the guard
    /// gets ([`Areas::points`](crate::guard::Areas::points)), or a way through a gap it lets pass is
    /// called blocked. Legs are judged at them, a path without legs at the cells.
    pub points: Option<&'a Points>,
    pub movers: &'a [Mover],
    /// Seconds to the next tick.
    pub dt: f64,
}

/// A plan the host owes the navigator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanRequest {
    pub seq: u64,
    pub goal: Pose2,
    /// `Some(r)`: plan on a copy of the map with the occupied cells within `r` of the base
    /// cleared ([`clear_around`]). The guard's crop is never cleared.
    pub clear_around_m: Option<f64>,
}

/// A plan the host made.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Planned {
    pub path: Vec<(f64, f64)>,
    /// The same way as legs, `path` being their points ([`path_of`](crate::planner::path_of)):
    /// what a controller that [`Controller::follows_legs`] drives, and is judged on. Empty: the
    /// path alone.
    pub legs: Vec<Leg>,
    /// Metres of it over unknown cells ([`explore::unknown_m`](crate::explore::unknown_m) on the
    /// map it was planned on).
    pub unknown_m: f64,
    /// The outline it was planned for, where that is not the navigator's: a slimmer one, for a way
    /// that has no other. See [`Navigator::outline`]. With one that [`Footprint::validate`] refuses
    /// the plan is no plan.
    pub outline: Option<Footprint>,
}

/// What the navigator wants driven this tick. The host guards it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Proposal {
    pub aimed: Aimed,
    /// The controller's account of its step; the default on a tick it did not run.
    pub control: ControlStep,
}

impl Proposal {
    /// Rest: a zero twist, the controller not stepped.
    pub const REST: Proposal = Proposal {
        aimed: Aimed {
            cmd: DiffTwist::ZERO,
            turn_to: None,
        },
        control: ControlStep {
            cmd: DiffTwist::ZERO,
            fell_back: false,
            evaluated: 0,
            samples: 0,
            free: 0,
        },
    };
}

/// One of the choices a report offers.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockedOption {
    pub choice: Choice,
    pub feasible: bool,
    /// For [`Choice::Reroute`], the way round and what it costs.
    pub reroute: Option<RerouteOpt>,
}

/// Why the navigator parked, and what can be done about it.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockedReport {
    /// Grows by one each time a report is issued for this navigator; `resolve` must quote it.
    pub seq: u64,
    /// Where the base stands.
    pub at: Pose2,
    pub since_ns: u64,
    pub cause: BlockCause,
    /// The first blocked point of the kept path, when the cause has one.
    pub blocked_at: Option<(f64, f64)>,
    /// Always four, in this order: Reroute, Wait, ResumeGoal, GiveUp.
    pub options: Vec<BlockedOption>,
}

/// Why [`Navigator::resolve`] refused a choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResolveError {
    /// The navigator is not blocked.
    NotBlocked,
    /// `seq` is not the report in force.
    Stale { current: u64 },
    /// The option cannot be taken (a reroute with no way round).
    Infeasible,
    /// The navigator does not carry this choice out (`Push`, `PickPlace`, `AskHuman`, `Act`).
    Unsupported(Choice),
}

impl fmt::Display for ResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotBlocked => write!(f, "the navigator is not blocked"),
            Self::Stale { current } => write!(f, "not the report in force: that is {current}"),
            Self::Infeasible => write!(f, "that option cannot be taken: there is no way round"),
            Self::Unsupported(c) => write!(f, "the navigator does not carry out {c:?}"),
        }
    }
}

impl std::error::Error for ResolveError {}

/// The four choices a report offers, as the words the bindings and the agent tools use:
/// Reroute `reroute`, Wait `wait`, ResumeGoal `resume`, GiveUp `abandon`. `None` for the rest.
pub fn choice_name(choice: Choice) -> Option<&'static str> {
    match choice {
        Choice::Reroute => Some("reroute"),
        Choice::Wait => Some("wait"),
        Choice::ResumeGoal => Some("resume"),
        Choice::GiveUp => Some("abandon"),
        _ => None,
    }
}

/// The choice a word of [`choice_name`] names.
pub fn choice_from_name(name: &str) -> Option<Choice> {
    [
        Choice::Reroute,
        Choice::Wait,
        Choice::ResumeGoal,
        Choice::GiveUp,
    ]
    .into_iter()
    .find(|&c| choice_name(c) == Some(name))
}

/// `map` with every occupied cell ([`is_occupied`]) whose centre is within `radius_m` of `(x, y)`
/// set to [`FREE_LOGIT`]. Unknown cells stay unknown; nothing else changes.
pub fn clear_around(map: &Grid<i8>, x: f64, y: f64, radius_m: f64) -> Grid<i8> {
    let mut out = map.clone();
    if !(radius_m.is_finite() && radius_m >= 0.0 && x.is_finite() && y.is_finite()) {
        return out;
    }
    let n = (radius_m / map.res).ceil() as i64 + 1;
    let cx = ((x - map.origin_x) / map.res).floor() as i64;
    let cy = ((y - map.origin_y) / map.res).floor() as i64;
    for iy in (cy - n).max(0)..(cy + n + 1).min(map.height as i64) {
        for ix in (cx - n).max(0)..(cx + n + 1).min(map.width as i64) {
            let (ix, iy) = (ix as usize, iy as usize);
            let (px, py) = map.center(ix, iy);
            let i = iy * map.width + ix;
            if is_occupied(out.data[i]) && (px - x).hypot(py - y) <= radius_m {
                out.data[i] = FREE_LOGIT;
            }
        }
    }
    out
}

/// A cell's side where there is no crop to ask, m.
const CELL_M: f64 = 0.05;

/// What a plan request is for: decides what its answer does.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Purpose {
    /// The goal's plan, in planning.
    Goal,
    /// A way round a confirmed block.
    Block,
    /// A fresh plan for a base that made no progress.
    Progress,
    /// Another way out of a guard hold.
    Hold(BlockCause),
    /// The way round a report offers.
    Candidate,
}

#[derive(Clone, Copy, Debug)]
struct Pending {
    req: PlanRequest,
    due_ns: u64,
    purpose: Purpose,
}

/// Seconds from `then` to `now`; zero when `now` is earlier.
fn secs(now: u64, then: u64) -> f64 {
    now.saturating_sub(then) as f64 * 1e-9
}

/// `s` seconds as nanoseconds, saturating.
fn ns(s: f64) -> u64 {
    let v = (s * 1e9).round();
    if v >= u64::MAX as f64 {
        u64::MAX
    } else {
        v as u64
    }
}

fn dist(a: Pose2, b: (f64, f64)) -> f64 {
    (a.x_m - b.0).hypot(a.y_m - b.1)
}

/// One crop counted by the block debounce: its sequence number, when, and the first blocked
/// point it showed.
type CropHit = (u64, u64, Option<(f64, f64)>);

/// The supervisor of one goal at a time for one base. See the [module](self).
#[derive(Clone, Debug)]
pub struct Navigator<C: Controller = LocalController> {
    params: NavigatorParams,
    footprint: Footprint,
    /// The way's own, see [`Planned::outline`].
    slim: Option<Footprint>,
    controller: C,
    state: NavState,
    goal: Option<Pose2>,
    path: Vec<(f64, f64)>,
    /// The kept path as legs, empty when the controller follows the points.
    legs: Vec<Leg>,
    path_revision: u64,
    cause: Option<BlockCause>,
    report: Option<BlockedReport>,
    report_seq: u64,
    pending: Option<Pending>,
    req_seq: u64,
    // Per goal.
    plan_failures: u32,
    cleared: bool,
    hold_reroutes: u32,
    goal_since_ns: u64,
    blocked_total_ns: u64,
    progress_replanned: bool,
    window: Vec<CropHit>,
    counted_crop: Option<u64>,
    block_since_ns: Option<u64>,
    block_req_ns: Option<u64>,
    parked: bool,
    /// The way round began where the base no longer is: it stands until the next answer.
    stands: bool,
    candidate: Option<Planned>,
    // Guard holds.
    hold_since_ns: Option<u64>,
    last_stop: Option<(StopReason, u64)>,
    no_rollout_since_ns: Option<u64>,
    stepped: bool,
    // The controller knows the base is at rest: told once per run of ticks it was not stepped.
    rested: bool,
    fell_back: bool,
    // Progress.
    anchor: (Pose2, u64),
    // Blocked.
    blocked_since_ns: Option<u64>,
    candidate_req_ns: Option<u64>,
    unconfirmed_since_ns: Option<u64>,
    wait_until_ns: Option<u64>,
    // The last tick.
    pose: Pose2,
    v_max: f64,
    now_ns: u64,
}

impl<C: Controller> Navigator<C> {
    /// An idle navigator driving `controller` for a base of outline `footprint`.
    pub fn new(
        params: NavigatorParams,
        footprint: Footprint,
        controller: C,
    ) -> Result<Self, String> {
        params.validate()?;
        footprint.validate()?;
        Ok(Self {
            params,
            footprint,
            slim: None,
            controller,
            state: NavState::Idle,
            goal: None,
            path: Vec::new(),
            legs: Vec::new(),
            path_revision: 0,
            cause: None,
            report: None,
            report_seq: 0,
            pending: None,
            req_seq: 0,
            plan_failures: 0,
            cleared: false,
            hold_reroutes: 0,
            goal_since_ns: 0,
            blocked_total_ns: 0,
            progress_replanned: false,
            window: Vec::new(),
            counted_crop: None,
            block_since_ns: None,
            block_req_ns: None,
            parked: false,
            stands: false,
            candidate: None,
            hold_since_ns: None,
            last_stop: None,
            no_rollout_since_ns: None,
            stepped: false,
            rested: true,
            fell_back: false,
            anchor: (Pose2::default(), 0),
            blocked_since_ns: None,
            candidate_req_ns: None,
            unconfirmed_since_ns: None,
            wait_until_ns: None,
            pose: Pose2::default(),
            v_max: 0.0,
            now_ns: 0,
        })
    }

    pub fn params(&self) -> &NavigatorParams {
        &self.params
    }

    pub fn controller(&self) -> &C {
        &self.controller
    }

    pub fn state(&self) -> NavState {
        self.state
    }

    /// The goal last set, reached or not.
    pub fn goal(&self) -> Option<Pose2> {
        self.goal
    }

    /// The path being followed; empty with no plan.
    pub fn path(&self) -> &[(f64, f64)] {
        &self.path
    }

    /// The path being followed as legs; empty with no plan, and where the plan or the controller
    /// knows points alone.
    pub fn legs(&self) -> &[Leg] {
        &self.legs
    }

    /// The outline that the way being followed is judged by. The host guards with it too: with
    /// another the two disagree on what is clear. A way's own ([`Planned::outline`]) lasts while the
    /// way is followed or blocked: a pause, a new goal and the goal's end give back the navigator's,
    /// so an operator who takes over is guarded with that one.
    pub fn outline(&self) -> &Footprint {
        self.slim.as_ref().unwrap_or(&self.footprint)
    }

    /// Grows by one each time a path is adopted.
    pub fn path_revision(&self) -> u64 {
        self.path_revision
    }

    /// The cause the navigator is recovering from or blocked on, if any.
    pub fn cause(&self) -> Option<BlockCause> {
        self.cause
    }

    /// The report in force while [`Navigator::state`] is [`NavState::Blocked`].
    pub fn report(&self) -> Option<&BlockedReport> {
        self.report.as_ref()
    }

    /// A new goal: planning, a plan requested at once. Preempts whatever was running.
    pub fn set_goal(&mut self, goal: Pose2, now_ns: u64) {
        self.leave_blocked(now_ns);
        self.event(Event::Goal);
        self.goal = Some(goal);
        self.path.clear();
        self.legs.clear();
        self.plan_failures = 0;
        self.cleared = false;
        self.hold_reroutes = 0;
        self.blocked_total_ns = 0;
        self.progress_replanned = false;
        self.goal_since_ns = now_ns;
        self.wait_until_ns = None;
        self.cause = None;
        self.stop_clocks();
        self.issue(Purpose::Goal, None, now_ns);
    }

    /// Give the goal up: the base rests from the next tick.
    pub fn cancel(&mut self) {
        self.leave_blocked(self.now_ns);
        self.event(Event::Cancel);
        self.pending = None;
        self.stop_clocks();
    }

    /// An operator owns the base: the goal pauses, every clock stops. Time blocked up to the last
    /// tick still counts against [`NavigatorParams::blocked_budget_s`] after a resume.
    pub fn pause(&mut self) {
        if !matches!(
            self.state,
            NavState::Planning | NavState::Following | NavState::Blocked
        ) {
            return;
        }
        // The operator's twist ran, not the controller's.
        self.rest();
        self.leave_blocked(self.now_ns);
        self.event(Event::Pause);
        self.pending = None;
        self.stop_clocks();
    }

    /// Carry on with a paused goal, on a fresh plan.
    pub fn resume(&mut self, now_ns: u64) {
        if self.state != NavState::PausedTeleop || self.goal.is_none() {
            return;
        }
        self.event(Event::Resume { has_plan: false });
        self.goal_since_ns = now_ns;
        self.stop_clocks();
        self.issue(Purpose::Goal, None, now_ns);
    }

    /// The plan the host owes now, if one is due. The same request until it is answered.
    pub fn plan_request(&self, now_ns: u64) -> Option<PlanRequest> {
        self.pending.filter(|p| now_ns >= p.due_ns).map(|p| p.req)
    }

    /// The answer to [`Navigator::plan_request`]. An answer whose `seq` is not the request in
    /// force is dropped.
    pub fn plan_result(&mut self, seq: u64, result: Result<Planned, PlanError>, view: &View) {
        let Some(pending) = self.pending.filter(|p| p.req.seq == seq) else {
            return;
        };
        self.pending = None;
        let now = view.now_ns;
        let result = result.and_then(|mut p| {
            // A path of fewer than two points is no path.
            if p.path.len() < 2 || p.outline.is_some_and(|o| o.validate().is_err()) {
                return Err(PlanError::NoPath);
            }
            if !self.controller.follows_legs() {
                p.legs.clear();
            }
            Ok(p)
        });
        match (self.state, pending.purpose) {
            (NavState::Planning, Purpose::Goal) => self.planning_result(result, view),
            (NavState::Following, Purpose::Block) => self.block_result(result, view),
            (NavState::Following, Purpose::Progress) => match result {
                Ok(p) if self.clear_on(&p, view) => self.adopt(p, view.pose, now),
                // A turn the base cannot make where it stands now is no reason to give the goal
                // up: the next window without progress ends recovery, by the cause's rule.
                Ok(_) | Err(PlanError::TurnBlocked) => {}
                Err(e) if !e.is_recoverable() => self.event(Event::GaveUp(AbortReason::of_plan(e))),
                Err(_) => {}
            },
            (NavState::Following, Purpose::Hold(cause)) => match result {
                Ok(p) if self.hold_reroute_fits(&p, view) => {
                    self.hold_reroutes += 1;
                    self.adopt(p, view.pose, now);
                }
                _ => self.escalate(cause, now),
            },
            (NavState::Blocked, Purpose::Candidate) => {
                self.candidate = match result {
                    Ok(p) if self.clear_on(&p, view) => Some(p),
                    _ => None,
                };
                self.refresh_options();
            }
            _ => {}
        }
    }

    /// One control tick: the twist to guard. Rest ([`Proposal::REST`]) unless following.
    #[must_use]
    pub fn tick<B: Base>(&mut self, base: &B, view: &View) -> Proposal {
        let now = view.now_ns;
        self.pose = view.pose;
        self.v_max = base.limits().v_max;
        self.now_ns = now;
        self.stepped = false;
        let proposal = match self.state {
            NavState::Planning => {
                if secs(now, self.goal_since_ns) >= self.params.plan_timeout_s {
                    self.event(Event::GaveUp(AbortReason::PlanTimeout));
                    self.pending = None;
                }
                Proposal::REST
            }
            NavState::Following => self.follow(base, view),
            NavState::Blocked => {
                self.blocked_tick(view);
                Proposal::REST
            }
            _ => Proposal::REST,
        };
        if !self.stepped {
            self.rest();
        }
        proposal
    }

    /// What the guard made of the last [`Navigator::tick`]'s proposal.
    pub fn judged(&mut self, verdict: Verdict, now_ns: u64) {
        if !self.stepped {
            return;
        }
        let p = self.params;
        if let Verdict::Stopped(r) = verdict {
            // A hold is one run of stops. A stop that comes `hold_release_s` after the last one
            // starts a new run, as an admitted twist that late would have released the clocks:
            // a base parked between the two judged nothing, and its park is not time held.
            if self
                .last_stop
                .is_some_and(|(_, t)| secs(now_ns, t) >= p.hold_release_s)
            {
                self.hold_since_ns = None;
                self.no_rollout_since_ns = None;
            }
            self.rest();
            self.hold_since_ns.get_or_insert(now_ns);
            self.last_stop = Some((r, now_ns));
            if self.fell_back {
                self.no_rollout_since_ns.get_or_insert(now_ns);
            } else {
                self.no_rollout_since_ns = None;
            }
            if self
                .hold_since_ns
                .is_some_and(|t| secs(now_ns, t) >= p.guard_held_s)
            {
                self.held(BlockCause::GuardHeld(r), now_ns);
            } else if self
                .no_rollout_since_ns
                .is_some_and(|t| secs(now_ns, t) >= p.no_rollout_s)
            {
                self.held(BlockCause::NoFreeRollout, now_ns);
            }
        } else {
            self.no_rollout_since_ns = None;
            if self
                .last_stop
                .is_none_or(|(_, t)| secs(now_ns, t) >= p.hold_release_s)
            {
                self.hold_since_ns = None;
            }
        }
        if self.state == NavState::Following && self.controller.done() {
            self.event(Event::Reached);
            self.pending = None;
        }
    }

    /// Answer the report `seq` with `choice`.
    pub fn resolve(&mut self, seq: u64, choice: Choice, now_ns: u64) -> Result<(), ResolveError> {
        if self.state != NavState::Blocked {
            return Err(ResolveError::NotBlocked);
        }
        let current = self.report.as_ref().map_or(0, |r| r.seq);
        if seq != current {
            return Err(ResolveError::Stale { current });
        }
        match choice {
            Choice::Reroute => {
                let Some(c) = self.candidate.take() else {
                    return Err(ResolveError::Infeasible);
                };
                self.leave_blocked(now_ns);
                self.event(Event::Decided(Choice::Reroute));
                self.pending = None;
                self.adopt(c, self.pose, now_ns);
            }
            Choice::Wait => {
                self.event(Event::Decided(Choice::Wait));
                self.wait_until_ns = Some(now_ns.saturating_add(ns(self.params.wait_s)));
            }
            Choice::ResumeGoal => {
                self.leave_blocked(now_ns);
                self.event(Event::GoalResumed { replan: true });
                self.goal_since_ns = now_ns;
                self.hold_reroutes = 0;
                self.stop_clocks();
                self.issue(Purpose::Goal, None, now_ns);
            }
            Choice::GiveUp => {
                self.leave_blocked(now_ns);
                self.event(Event::GaveUp(AbortReason::GivenUp));
                self.pending = None;
            }
            other => return Err(ResolveError::Unsupported(other)),
        }
        Ok(())
    }

    // -- the states --

    fn planning_result(&mut self, result: Result<Planned, PlanError>, view: &View) {
        let now = view.now_ns;
        match result {
            Ok(p) => {
                self.adopt(p, view.pose, now);
                self.event(Event::PlanOk);
            }
            Err(e) if !e.is_recoverable() => {
                self.event(Event::PlanFailed(AbortReason::of_plan(e)));
            }
            Err(e) => {
                self.plan_failures += 1;
                if !self.cleared {
                    self.cleared = true;
                    let r = self.clear_radius();
                    let due = now.saturating_add(ns(self.params.clear_wait_s));
                    self.issue(Purpose::Goal, Some(r), due);
                } else if self.plan_failures >= self.params.max_plan_failures {
                    self.event(Event::PlanFailed(AbortReason::of_plan(e)));
                } else {
                    let due = now.saturating_add(ns(self.params.replan_period_s));
                    self.issue(Purpose::Goal, None, due);
                }
            }
        }
    }

    fn block_result(&mut self, result: Result<Planned, PlanError>, view: &View) {
        let now = view.now_ns;
        let stood_for_it = std::mem::take(&mut self.stands);
        let cell_m = view.crop.map_or(CELL_M, |c| c.res);
        match result {
            // Its first motion is judged for where it begins, and the base drove on meanwhile.
            Ok(p) if !stood_for_it && self.left_behind(&p, view.pose, cell_m) => {
                self.stands = true;
                self.block_req_ns = None;
            }
            Ok(p) if self.clear_on(&p, view) => {
                let left = path_length(&self.controller.remaining(view.pose, &self.path));
                let extra = path_length(&p.path) - left;
                let pp = &self.params;
                let fits = extra <= pp.detour_extra_m.max(pp.detour_extra_frac * left)
                    && p.unknown_m <= pp.detour_unknown_m;
                let stood = self
                    .block_since_ns
                    .is_some_and(|t| secs(now, t) >= pp.detour_wait_s);
                let take = match pp.on_block {
                    OnBlock::Ask => fits,
                    OnBlock::Recover => fits || stood,
                };
                if take {
                    self.adopt(p, view.pose, now);
                } else {
                    self.candidate = Some(p);
                }
            }
            // A way round that opens with a turn the base cannot make where it stands is no
            // candidate, not a reason to give the goal up: the block runs its course (its
            // timeout under Recover, the report under Ask).
            Ok(_) | Err(PlanError::TurnBlocked) => self.candidate = None,
            Err(e) if !e.is_recoverable() => {
                self.event(Event::GaveUp(AbortReason::of_plan(e)));
            }
            Err(_) => {
                if !self.cleared {
                    self.cleared = true;
                    let r = self.clear_radius();
                    let due = now.saturating_add(ns(self.params.clear_wait_s));
                    self.issue(Purpose::Block, Some(r), due);
                }
            }
        }
    }

    fn follow<B: Base>(&mut self, base: &B, view: &View) -> Proposal {
        let now = view.now_ns;
        let p = self.params;
        let Some(goal) = self.goal else {
            return Proposal::REST;
        };
        // 1. The debounce.
        let (confirmed, blocked_at) = self.debounce(view);
        // 2. A confirmed block.
        if confirmed {
            if self.cause.is_none() {
                self.cause = Some(BlockCause::PathBlocked);
            }
            let since = *self.block_since_ns.get_or_insert(now);
            let within = if self.controller.avoids() {
                Some(p.near_block_m)
            } else {
                p.park_within_m
            };
            let nearer = |m| blocked_at.is_some_and(|b| dist(view.pose, b) < m);
            let near = within.is_none_or(nearer);
            if self.pending.is_none()
                && self
                    .block_req_ns
                    .is_none_or(|t| secs(now, t) >= p.replan_period_s)
            {
                self.block_req_ns = Some(now);
                self.issue(Purpose::Block, None, now);
            }
            let stood = secs(now, since);
            if stood >= p.block_timeout_s
                || (near && p.on_block == OnBlock::Ask && stood >= p.ask_after_s)
            {
                self.escalate(BlockCause::PathBlocked, now);
                return Proposal::REST;
            }
            if near || self.stands {
                // The tick tells the controller of the rest: it was not stepped.
                self.parked = true;
                return Proposal::REST;
            }
            self.parked = false;
        } else {
            self.block_since_ns = None;
            self.block_req_ns = None;
            self.parked = false;
            self.stands = false;
            if self.cause == Some(BlockCause::PathBlocked) {
                self.cause = None;
            }
        }
        // 3. Progress.
        let to_goal = dist(view.pose, (goal.x_m, goal.y_m));
        if to_goal <= p.near_goal_m
            || dist(view.pose, (self.anchor.0.x_m, self.anchor.0.y_m)) >= p.progress_m
        {
            self.anchor = (view.pose, now);
        } else if secs(now, self.anchor.1) >= p.progress_window_s {
            if self.progress_replanned {
                self.escalate(BlockCause::NoProgress, now);
                return Proposal::REST;
            }
            self.anchor = (view.pose, now);
            // A request the host may still answer can bring the progress this window lacks:
            // the window asks nothing and spends no replan.
            if !self.pending.is_some_and(|q| self.answerable(q, now)) {
                self.progress_replanned = true;
                if self.pending.is_none() {
                    self.issue(Purpose::Progress, None, now);
                }
            }
        }
        // 4. Drive.
        let input = ControlInput {
            pose: view.pose,
            path: &self.path,
            legs: &self.legs,
            goal_yaw: goal.theta_rad,
            crop: view.crop,
            movers: view.movers,
            dt: view.dt,
            footprint: *self.outline(),
        };
        self.controller.prepare(base, &input);
        let control = self.controller.step(base, &input);
        self.stepped = true;
        self.rested = false;
        self.fell_back = control.fell_back;
        Proposal {
            aimed: Aimed {
                cmd: control.cmd,
                turn_to: self.controller.turning_to(),
            },
            control,
        }
    }

    fn blocked_tick(&mut self, view: &View) {
        let now = view.now_ns;
        let p = self.params;
        let (confirmed, _) = self.debounce(view);
        if self
            .report
            .as_ref()
            .is_some_and(|r| r.cause == BlockCause::PathBlocked)
        {
            if confirmed {
                self.unconfirmed_since_ns = None;
            } else {
                let since = *self.unconfirmed_since_ns.get_or_insert(now);
                if secs(now, since) >= p.clear_confirm_s {
                    self.leave_blocked(now);
                    self.event(Event::PathCleared);
                    self.pending = None;
                    self.anchor = (view.pose, now);
                    self.cause = None;
                    self.stop_clocks();
                    return;
                }
            }
        }
        let spent =
            self.blocked_total_ns + self.blocked_since_ns.map_or(0, |t| now.saturating_sub(t));
        if spent as f64 * 1e-9 >= p.blocked_budget_s {
            self.leave_blocked(now);
            self.event(Event::GaveUp(AbortReason::Blocked));
            self.pending = None;
            return;
        }
        if self.wait_until_ns.is_some_and(|t| now >= t) {
            self.wait_until_ns = None;
            if let Some(cause) = self.report.as_ref().map(|r| r.cause) {
                self.open_report(cause, now);
            }
        }
        if self.pending.is_none()
            && self
                .candidate_req_ns
                .is_none_or(|t| secs(now, t) >= p.replan_period_s)
        {
            self.candidate_req_ns = Some(now);
            self.issue(Purpose::Candidate, None, now);
        }
    }

    // -- the pieces --

    /// Count a new crop, forget the stale ones; whether the block is confirmed and where.
    fn debounce(&mut self, view: &View) -> (bool, Option<(f64, f64)>) {
        let now = view.now_ns;
        let p = self.params;
        if let Some(crop) = view.crop
            && self.counted_crop != Some(view.crop_seq)
        {
            self.counted_crop = Some(view.crop_seq);
            let hit = if self.legs.is_empty() {
                let ahead = self.controller.remaining(view.pose, &self.path);
                first_blocked(&ahead, crop, &self.checked(self.outline()))
            } else {
                // Points are judged facing along them: the wrong end of a base going back.
                let ahead = self.controller.legs_ahead(view.pose, &self.legs);
                legs_blocked(&ahead, crop, view.points, &self.checked(self.outline()))
            };
            self.window.push((view.crop_seq, now, hit));
        }
        // Stale beside the newest crop, not the clock: a host whose crops stop (none, or the same
        // one again) has read nothing new, and a block it confirmed must not read clear for it.
        let newest_ns = self.window.last().map_or(now, |e| e.1);
        self.window
            .retain(|&(_, t, _)| secs(newest_ns, t) <= p.block_window_s);
        let keep = p.block_window as usize;
        if self.window.len() > keep {
            self.window.drain(..self.window.len() - keep);
        }
        let hits = self.window.iter().filter(|e| e.2.is_some()).count();
        let newest = self.window.iter().rev().find_map(|e| e.2);
        (hits >= p.block_hits as usize, newest)
    }

    /// The host may still answer `q`: under `plan_timeout_s` since it fell due (a request is due
    /// when it is issued, or later when it waits out `replan_period_s`).
    fn answerable(&self, q: Pending, now: u64) -> bool {
        secs(now, q.due_ns) < self.params.plan_timeout_s
    }

    /// The guard held the base for `cause`: reroute another way, or end recovery.
    fn held(&mut self, cause: BlockCause, now: u64) {
        let rerouteable = matches!(
            self.last_stop,
            Some((StopReason::Collision | StopReason::TurnBlocked, _))
        );
        let hold = self
            .pending
            .filter(|q| matches!(q.purpose, Purpose::Hold(_)));
        // The clocks keep running while the host may still answer, so recovery ends at the
        // plan timeout.
        if hold.is_some_and(|q| self.answerable(q, now)) {
            return;
        }
        if rerouteable && self.hold_reroutes < self.params.hold_reroutes_max && hold.is_none() {
            self.cause = Some(cause);
            self.issue(Purpose::Hold(cause), None, now);
            self.hold_since_ns = None;
            self.no_rollout_since_ns = None;
        } else {
            self.escalate(cause, now);
        }
    }

    /// A reroute out of a hold: clear on the crop, not much longer, and without legs another way
    /// than the kept path.
    fn hold_reroute_fits(&self, p: &Planned, view: &View) -> bool {
        if !self.clear_on(p, view) {
            return false;
        }
        let path = &p.path;
        let kept = self.controller.remaining(view.pose, &self.path);
        let extra = path_length(path) - path_length(&kept);
        if extra > self.params.hold_detour_extra_m {
            return false;
        }
        // Legs begin at the base itself, and it may stand a centimetre beside the kept ones: no
        // other way is needed for the first motion to be another.
        if !p.legs.is_empty() {
            return true;
        }
        let step = view.crop.map_or(CELL_M, |c| c.res);
        samples(path, step).into_iter().any(|q| {
            dist(view.pose, q) > self.params.reroute_rejoin_m
                && to_path(&kept, q) > self.params.reroute_apart_m
        })
    }

    /// Recovery is over for `cause`: abort, or park and ask.
    fn escalate(&mut self, cause: BlockCause, now: u64) {
        self.cause = Some(cause);
        self.pending = None;
        match self.params.on_block {
            OnBlock::Ask => {
                self.event(Event::Blocked);
                if self.state == NavState::Blocked {
                    self.blocked_since_ns = Some(now);
                    self.candidate_req_ns = None;
                    self.unconfirmed_since_ns = None;
                    self.wait_until_ns = None;
                    // It may have driven on since this one was kept.
                    let candidate = self.candidate.take();
                    self.candidate = candidate.filter(|c| !self.left_behind(c, self.pose, CELL_M));
                    if !self.parked {
                        self.parked = true;
                        self.rest();
                    }
                    self.open_report(cause, now);
                }
            }
            OnBlock::Recover => self.event(Event::GaveUp(cause.abort_reason())),
        }
    }

    /// Issue a fresh report for `cause` (the sequence grows by one).
    fn open_report(&mut self, cause: BlockCause, now: u64) {
        self.report_seq += 1;
        let blocked_at = match cause {
            BlockCause::PathBlocked => self.window.iter().rev().find_map(|e| e.2),
            _ => None,
        };
        self.report = Some(BlockedReport {
            seq: self.report_seq,
            at: self.pose,
            since_ns: self.blocked_since_ns.unwrap_or(now),
            cause,
            blocked_at,
            options: Vec::new(),
        });
        self.refresh_options();
    }

    /// The report's options, from the candidate in hand.
    fn refresh_options(&mut self) {
        let reroute = self.candidate.as_ref().map(|c| {
            let left = path_length(&self.controller.remaining(self.pose, &self.path));
            let extra_m = path_length(&c.path) - left;
            RerouteOpt {
                path: c.path.clone(),
                extra_m,
                extra_s: extra_m / self.v_max.max(1e-3),
                unknown_m: c.unknown_m,
            }
        });
        let Some(report) = self.report.as_mut() else {
            return;
        };
        let opt = |choice, feasible| BlockedOption {
            choice,
            feasible,
            reroute: None,
        };
        report.options = vec![
            BlockedOption {
                choice: Choice::Reroute,
                feasible: reroute.is_some(),
                reroute,
            },
            opt(Choice::Wait, true),
            opt(Choice::ResumeGoal, true),
            opt(Choice::GiveUp, true),
        ];
    }

    /// Adopt `p`: the kept path, every block and hold clock restarted.
    fn adopt(&mut self, p: Planned, pose: Pose2, now: u64) {
        self.path = p.path;
        self.legs = p.legs;
        self.slim = p.outline;
        self.controller.new_path();
        self.path_revision += 1;
        self.window.clear();
        self.block_since_ns = None;
        self.block_req_ns = None;
        self.parked = false;
        self.stands = false;
        self.hold_since_ns = None;
        self.no_rollout_since_ns = None;
        self.candidate = None;
        self.cause = None;
        self.anchor = (pose, now);
    }

    /// Leaving [`NavState::Blocked`]: its time is counted, the report dropped.
    fn leave_blocked(&mut self, now: u64) {
        if let Some(t) = self.blocked_since_ns.take() {
            self.blocked_total_ns = self.blocked_total_ns.saturating_add(now.saturating_sub(t));
        }
        self.report = None;
        self.wait_until_ns = None;
        self.unconfirmed_since_ns = None;
    }

    /// Tell the controller the base is at rest, once until it is stepped again.
    fn rest(&mut self) {
        if !self.rested {
            self.controller.note_stopped();
            self.rested = true;
        }
    }

    fn stop_clocks(&mut self) {
        self.window.clear();
        self.block_since_ns = None;
        self.block_req_ns = None;
        self.parked = false;
        self.stands = false;
        self.candidate = None;
        self.hold_since_ns = None;
        self.last_stop = None;
        self.no_rollout_since_ns = None;
        self.stepped = false;
        self.blocked_since_ns = None;
        self.candidate_req_ns = None;
    }

    fn issue(&mut self, purpose: Purpose, clear_around_m: Option<f64>, due_ns: u64) {
        let Some(goal) = self.goal else { return };
        self.req_seq += 1;
        self.pending = Some(Pending {
            req: PlanRequest {
                seq: self.req_seq,
                goal,
                clear_around_m,
            },
            due_ns,
            purpose,
        });
    }

    fn clear_radius(&self) -> f64 {
        self.footprint.circumscribed_m() + self.params.clear_margin_m
    }

    /// `outline` as a path is checked with it.
    fn checked(&self, outline: &Footprint) -> Footprint {
        outline.shrunk(self.params.block_slack_m)
    }

    /// Whether a base that drove on ([`NavigatorParams::park_within_m`]) is more than a cell of
    /// `cell_m` from where the way round `p` begins. A controller that avoids blocks joins a path
    /// wherever it is.
    fn left_behind(&self, p: &Planned, pose: Pose2, cell_m: f64) -> bool {
        self.params.park_within_m.is_some()
            && !self.controller.avoids()
            && dist(pose, p.path[0]) > cell_m
    }

    fn clear_on(&self, p: &Planned, view: &View) -> bool {
        let outline = &self.checked(p.outline.as_ref().unwrap_or(&self.footprint));
        view.crop.is_none_or(|c| {
            if p.legs.is_empty() {
                first_blocked(&p.path, c, outline).is_none()
            } else {
                legs_clear(&p.legs, c, view.points, outline)
            }
        })
    }

    fn event(&mut self, e: Event) {
        self.state = next(self.state, e);
        if self.state != NavState::Blocked {
            self.report = None;
        }
        if !matches!(self.state, NavState::Following | NavState::Blocked) {
            self.slim = None;
        }
        if !self.state.holds_goal() {
            self.pending = None;
        }
    }
}

/// Points along `path` no farther apart than `step`, its vertices included.
fn samples(path: &[(f64, f64)], step: f64) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = path.first().copied().into_iter().collect();
    for w in path.windows(2) {
        let (a, b) = (w[0], w[1]);
        let n = ((b.0 - a.0).hypot(b.1 - a.1) / step.max(1e-3))
            .ceil()
            .max(1.0) as usize;
        out.extend((1..=n).map(|i| {
            let t = i as f64 / n as f64;
            (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
        }));
    }
    out
}
