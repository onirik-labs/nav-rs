//! The navigator driven by a scripted host: crops, plans and verdicts given by hand, time
//! stepped by hand, no simulator.

use super::*;
use crate::costmap::{CostParams, costmap};
use crate::follow::{DiffDriveBase, FollowParams, Follower, Limits};
use crate::follow_curve::{CurveFollowParams, CurveFollower};
use crate::follow_legs::LegFollower;
use crate::planner::fixtures::{TIGHT, tight_door};
use crate::planner::path_of;
use crate::sim::room;
use crate::wrap;

const DT_NS: u64 = 50_000_000;
const T0: u64 = 5_000_000_000;
const FP: Footprint = Footprint::Circle { radius_m: 0.2 };
const GOAL: Pose2 = Pose2 {
    x_m: 2.0,
    y_m: 0.0,
    theta_rad: 0.0,
};

/// A follower that counts its steps and stops, can say it avoids blocks and can report that
/// it fell back.
#[derive(Clone, Debug)]
struct Probe {
    inner: Follower,
    avoid: bool,
    fall_back: bool,
    steps: u32,
    stops: u32,
    /// The outline its last step was given.
    outline: Footprint,
}

impl Probe {
    fn rpp() -> Self {
        Self {
            inner: Follower::new(crate::follow::FollowParams::default()),
            avoid: false,
            fall_back: false,
            steps: 0,
            stops: 0,
            outline: Footprint::default(),
        }
    }
}

impl Controller for Probe {
    fn new_path(&mut self) {
        self.inner.reset();
    }
    fn note_stopped(&mut self) {
        self.stops += 1;
        Follower::note_stopped(&mut self.inner);
    }
    fn done(&self) -> bool {
        self.inner.done()
    }
    fn remaining(&self, pose: Pose2, path: &[(f64, f64)]) -> Vec<(f64, f64)> {
        self.inner.remaining(pose, path)
    }
    fn step<B: Base>(&mut self, base: &B, input: &ControlInput) -> ControlStep {
        self.steps += 1;
        self.outline = input.footprint;
        let s = Controller::step(&mut self.inner, base, input);
        ControlStep {
            fell_back: self.fall_back,
            ..s
        }
    }
    fn avoids(&self) -> bool {
        self.avoid
    }
}

fn cost_params() -> CostParams {
    CostParams {
        footprint: FP,
        ..CostParams::default()
    }
}

/// A 6 m room, nothing in it.
fn clear_crop() -> Grid<u8> {
    costmap(&room(6.0, 0.05, &[]), &cost_params())
}

/// A wall at x 1.0..1.1 across y -0.5..0.5: on the straight path, with room round it.
fn blocked_crop() -> Grid<u8> {
    costmap(&room(6.0, 0.05, &[(1.0, -0.5, 1.1, 0.5)]), &cost_params())
}

fn straight() -> Planned {
    Planned {
        path: vec![(0.0, 0.0), (2.0, 0.0)],
        unknown_m: 0.0,
        outline: None,
        ..Planned::default()
    }
}

/// Round the wall, a little longer than the straight path: a detour that fits.
fn short_detour() -> Planned {
    Planned {
        path: vec![(0.0, 0.0), (0.7, 0.8), (1.4, 0.8), (2.0, 0.0)],
        unknown_m: 0.0,
        outline: None,
        ..Planned::default()
    }
}

/// The short detour's mirror image: as long, on the other side.
fn mirrored_detour() -> Planned {
    Planned {
        path: vec![(0.0, 0.0), (0.7, -0.8), (1.4, -0.8), (2.0, 0.0)],
        unknown_m: 0.0,
        outline: None,
        ..Planned::default()
    }
}

/// Round the wall, far longer than the straight path.
fn long_detour() -> Planned {
    Planned {
        path: vec![(0.0, 0.0), (0.0, 1.5), (2.0, 1.5), (2.0, 0.0)],
        unknown_m: 0.0,
        outline: None,
        ..Planned::default()
    }
}

#[derive(Clone)]
struct Host<C: Controller> {
    nav: Navigator<C>,
    base: DiffDriveBase,
    now: u64,
    pose: Pose2,
    crop: Option<Grid<u8>>,
    points: Option<Points>,
    seq: u64,
    /// Integrate the proposal into the pose.
    drive: bool,
}

impl<C: Controller> Host<C> {
    fn new(params: NavigatorParams, controller: C) -> Self {
        Self {
            nav: Navigator::new(params, FP, controller).unwrap(),
            base: DiffDriveBase {
                limits: Limits::default(),
            },
            now: T0,
            pose: Pose2::default(),
            crop: Some(clear_crop()),
            points: None,
            seq: 1,
            drive: false,
        }
    }

    fn view(&self) -> View<'_> {
        View {
            now_ns: self.now,
            pose: self.pose,
            crop: self.crop.as_ref(),
            crop_seq: self.seq,
            points: self.points.as_ref(),
            movers: &[],
            dt: DT_NS as f64 * 1e-9,
        }
    }

    fn set_crop(&mut self, crop: Grid<u8>) {
        self.crop = Some(crop);
        self.seq += 1;
    }

    /// One tick judged `verdict`; time moves on by one period.
    fn tick(&mut self, verdict: Verdict) -> Proposal {
        let view = View {
            now_ns: self.now,
            pose: self.pose,
            crop: self.crop.as_ref(),
            crop_seq: self.seq,
            points: self.points.as_ref(),
            movers: &[],
            dt: DT_NS as f64 * 1e-9,
        };
        let p = self.nav.tick(&self.base, &view);
        self.nav.judged(verdict, self.now);
        if self.drive {
            self.pose = self.base.step(self.pose, p.aimed.cmd, DT_NS as f64 * 1e-9);
        }
        self.now += DT_NS;
        p
    }

    fn ticks(&mut self, n: usize, verdict: Verdict) {
        for _ in 0..n {
            self.tick(verdict);
        }
    }

    /// Answer the request due now, if there is one; the request answered.
    fn answer(&mut self, result: Result<Planned, PlanError>) -> Option<PlanRequest> {
        let req = self.nav.plan_request(self.now)?;
        let view = View {
            now_ns: self.now,
            pose: self.pose,
            crop: self.crop.as_ref(),
            crop_seq: self.seq,
            points: self.points.as_ref(),
            movers: &[],
            dt: DT_NS as f64 * 1e-9,
        };
        self.nav.plan_result(req.seq, result, &view);
        Some(req)
    }

    /// Answer as if to request `seq`, whether or not it is the one owed.
    fn answer_as(&mut self, seq: u64, result: Result<Planned, PlanError>) {
        let view = View {
            now_ns: self.now,
            pose: self.pose,
            crop: self.crop.as_ref(),
            crop_seq: self.seq,
            points: self.points.as_ref(),
            movers: &[],
            dt: DT_NS as f64 * 1e-9,
        };
        self.nav.plan_result(seq, result, &view);
    }

    /// A goal at [`GOAL`], planned straight.
    fn following(&mut self) {
        self.nav.set_goal(GOAL, self.now);
        self.answer(Ok(straight())).expect("the goal's request");
        assert_eq!(self.nav.state(), NavState::Following);
    }

    /// Two blocked crops on two ticks: the block is confirmed.
    fn confirm_block(&mut self) {
        for _ in 0..2 {
            self.set_crop(blocked_crop());
            self.tick(Verdict::Admit);
        }
    }
}

fn params(on_block: OnBlock) -> NavigatorParams {
    NavigatorParams {
        on_block,
        ..NavigatorParams::default()
    }
}

fn rpp_host(on_block: OnBlock) -> Host<Probe> {
    Host::new(params(on_block), Probe::rpp())
}

/// `n` seconds of ticks.
fn ticks_in(s: f64) -> usize {
    (s * 1e9 / DT_NS as f64).round() as usize
}

#[test]
fn a_goal_is_planned_followed_and_reached() {
    let mut h = rpp_host(OnBlock::Recover);
    h.drive = true;
    h.nav.set_goal(GOAL, h.now);
    assert_eq!(h.nav.state(), NavState::Planning);
    assert_eq!(h.tick(Verdict::Admit), Proposal::REST, "planning rests");
    h.answer(Ok(straight())).unwrap();
    assert_eq!(h.nav.state(), NavState::Following);
    assert_eq!(h.nav.path_revision(), 1);
    for _ in 0..600 {
        if h.nav.state() != NavState::Following {
            break;
        }
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.state(), NavState::Succeeded);
    assert!((h.pose.x_m - 2.0).abs() < 0.1, "{:?}", h.pose);
}

#[test]
fn a_block_is_confirmed_on_two_crops_of_three_each_counted_once() {
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.set_crop(blocked_crop());
    h.tick(Verdict::Admit);
    // The same crop again is not a second reading.
    h.tick(Verdict::Admit);
    h.tick(Verdict::Admit);
    assert_eq!(h.nav.cause(), None, "one crop is not believed");
    h.set_crop(clear_crop());
    h.tick(Verdict::Admit);
    assert_eq!(h.nav.cause(), None, "1 of 2");
    h.set_crop(blocked_crop());
    let p = h.tick(Verdict::Admit);
    assert_eq!(h.nav.cause(), Some(BlockCause::PathBlocked), "2 of 3");
    assert_eq!(p, Proposal::REST);

    // One blocked crop of three does not confirm.
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    for crop in [blocked_crop(), clear_crop(), clear_crop()] {
        h.set_crop(crop);
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.cause(), None);

    // A reading older than the window is forgotten.
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.set_crop(blocked_crop());
    h.tick(Verdict::Admit);
    h.now += 2_000_000_000;
    h.set_crop(blocked_crop());
    h.tick(Verdict::Admit);
    assert_eq!(h.nav.cause(), None, "the first reading is stale");
}

#[test]
fn rpp_parks_on_a_confirmed_block_and_an_avoiding_controller_drives_on() {
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.confirm_block();
    let (steps, stops) = (h.nav.controller().steps, h.nav.controller().stops);
    let p = h.tick(Verdict::Admit);
    assert_eq!(p, Proposal::REST, "parked");
    assert_eq!(
        h.nav.controller().steps,
        steps,
        "the controller is not stepped"
    );
    assert_eq!(
        h.nav.controller().stops,
        stops,
        "told of the stop once, on parking"
    );
    assert_eq!(stops, 1);

    let avoiding = Probe {
        avoid: true,
        ..Probe::rpp()
    };
    let mut h = Host::new(params(OnBlock::Recover), avoiding.clone());
    h.following();
    h.confirm_block();
    let steps = h.nav.controller().steps;
    h.tick(Verdict::Admit);
    assert_eq!(h.nav.controller().steps, steps + 1, "it drives on");
    assert_eq!(h.nav.cause(), Some(BlockCause::PathBlocked));

    // Nearer than `near_block_m`, even an avoiding controller parks.
    let near = NavigatorParams {
        near_block_m: 5.0,
        ..params(OnBlock::Recover)
    };
    let mut h = Host::new(near, avoiding);
    h.following();
    h.confirm_block();
    let steps = h.nav.controller().steps;
    assert_eq!(h.tick(Verdict::Admit), Proposal::REST);
    assert_eq!(h.nav.controller().steps, steps);
}

/// The goal followed for a second, the base driven: at top speed on the straight path.
fn at_speed<C: Controller>(h: &mut Host<C>) {
    h.drive = true;
    h.following();
    let mut last = Proposal::REST;
    for _ in 0..20 {
        last = h.tick(Verdict::Admit);
    }
    assert!(last.aimed.cmd.v > 0.25, "{:?}", last.aimed.cmd);
}

/// The rest of the straight path, from where the base stands.
fn from_here<C: Controller>(h: &Host<C>) -> Planned {
    Planned {
        path: vec![(h.pose.x_m, 0.0), (GOAL.x_m, 0.0)],
        unknown_m: 0.0,
        outline: None,
        ..Planned::default()
    }
}

/// The most `v` one tick from rest may reach under the default acceleration limit.
fn from_rest() -> f64 {
    Limits::default().a_lin * DT_NS as f64 * 1e-9 + 1e-9
}

/// How a goal follows the one driven at speed.
#[derive(Clone, Copy, Debug)]
enum Restart {
    /// An operator took the base and gave it back.
    Resumed,
    /// Cancelled, one tick at rest, then a new goal.
    AfterRest,
    /// A new goal within the tick, the base still moving.
    Preempting,
}

/// The first `v` of the goal that follows one driven at speed, `how`.
fn restarted<C: Controller>(mut h: Host<C>, how: Restart) -> f64 {
    at_speed(&mut h);
    match how {
        Restart::Resumed => {
            h.nav.pause();
            h.nav.resume(h.now);
        }
        Restart::AfterRest => {
            h.nav.cancel();
            h.tick(Verdict::Admit);
            h.nav.set_goal(GOAL, h.now);
        }
        Restart::Preempting => h.nav.set_goal(GOAL, h.now),
    }
    let plan = from_here(&h);
    h.answer(Ok(plan)).expect("the goal's request");
    h.tick(Verdict::Admit).aimed.cmd.v
}

#[test]
fn a_goal_after_rest_starts_from_rest_and_one_that_preempts_keeps_its_speed() {
    let mppi = || {
        Host::new(
            params(OnBlock::Recover),
            LocalController::new(crate::controller::ControllerSpec::Mppi {
                follow: crate::follow::FollowParams::default(),
                mppi: crate::mppi::MppiParams {
                    budget: std::time::Duration::MAX,
                    ..crate::mppi::MppiParams::default()
                },
            }),
        )
    };
    for how in [Restart::Resumed, Restart::AfterRest] {
        let v = restarted(rpp_host(OnBlock::Recover), how);
        assert!(v <= from_rest(), "rpp, {how:?}: {v}");
    }
    let v = restarted(mppi(), Restart::Resumed);
    assert!(v <= from_rest(), "mppi, Resumed: {v}");
    let v = restarted(rpp_host(OnBlock::Recover), Restart::Preempting);
    assert!(v > 0.25, "rpp, Preempting: {v}");
}

#[test]
fn a_detour_that_fits_is_taken_at_once_and_one_through_the_block_is_dropped() {
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.confirm_block();
    let req = h
        .answer(Ok(short_detour()))
        .expect("a request on confirmation");
    assert_eq!(req.clear_around_m, None);
    assert_eq!(h.nav.path_revision(), 2);
    assert_eq!(h.nav.path(), short_detour().path.as_slice());
    assert_eq!(h.nav.cause(), None);

    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.confirm_block();
    h.answer(Ok(straight())).unwrap();
    assert_eq!(
        h.nav.path_revision(),
        1,
        "a replan through the block is dropped"
    );
}

#[test]
fn a_long_detour_waits_under_recover_and_is_offered_under_ask() {
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.confirm_block();
    h.answer(Ok(long_detour())).unwrap();
    assert_eq!(h.nav.path_revision(), 1, "too long to take at once");
    let mut adopted_after = None;
    for i in 0..ticks_in(4.0) {
        h.set_crop(blocked_crop());
        h.tick(Verdict::Admit);
        if h.answer(Ok(long_detour())).is_some() && h.nav.path_revision() == 2 {
            adopted_after = Some(i);
            break;
        }
    }
    let i = adopted_after.expect("taken once the block stood");
    let stood = (i + 3) as f64 * DT_NS as f64 * 1e-9;
    assert!(stood >= 2.0, "taken after {stood} s");

    let mut h = rpp_host(OnBlock::Ask);
    h.following();
    h.confirm_block();
    h.answer(Ok(long_detour())).unwrap();
    for _ in 0..ticks_in(1.0) {
        h.set_crop(blocked_crop());
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.state(), NavState::Blocked);
    let r = h.nav.report().unwrap();
    assert_eq!(r.options[0].choice, Choice::Reroute);
    assert!(r.options[0].feasible);
    let opt = r.options[0].reroute.as_ref().unwrap();
    assert_eq!(opt.path, long_detour().path);
    assert!((opt.extra_m - 3.0).abs() < 1e-9, "{opt:?}");
}

#[test]
fn a_recoverable_refusal_clears_round_the_base_once_then_counts_to_the_limit() {
    let mut h = rpp_host(OnBlock::Recover);
    h.nav.set_goal(GOAL, h.now);
    h.answer(Err(PlanError::NoPath)).unwrap();
    assert_eq!(h.nav.state(), NavState::Planning);
    assert_eq!(h.nav.plan_request(h.now), None, "the clearing waits");
    h.ticks(ticks_in(1.0) - 1, Verdict::Admit);
    assert_eq!(h.nav.plan_request(h.now), None);
    h.tick(Verdict::Admit);
    let req = h.nav.plan_request(h.now).expect("due after clear_wait_s");
    let r = req.clear_around_m.expect("cleared round the base");
    assert!((r - (FP.circumscribed_m() + 0.3)).abs() < 1e-12);
    h.answer(Err(PlanError::GoalInLethal)).unwrap();
    h.ticks(ticks_in(1.0), Verdict::Admit);
    let req = h.nav.plan_request(h.now).expect("a plain retry");
    assert_eq!(req.clear_around_m, None, "cleared once per goal");
    h.answer(Err(PlanError::NoPath)).unwrap();
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::NoPath));
}

#[test]
fn clear_around_frees_occupied_cells_in_reach_and_nothing_else() {
    use crate::cells::GRID_UNKNOWN;
    let mut x = 0x1234_5678_9abc_def1u64;
    let mut draw = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    for case in 0..200 {
        let (w, h) = (10 + (draw() * 30.0) as usize, 10 + (draw() * 30.0) as usize);
        let mut g = Grid::new(-1.0, -1.0, 0.1, w, h, 0i8);
        for c in &mut g.data {
            *c = match (draw() * 4.0) as u32 {
                0 => GRID_UNKNOWN,
                1 => -40,
                2 => 0,
                _ => 60,
            };
        }
        let (cx, cy, r) = (draw() * 3.0 - 1.0, draw() * 3.0 - 1.0, draw() * 1.5);
        let out = clear_around(&g, cx, cy, r);
        for iy in 0..h {
            for ix in 0..w {
                let (before, after) = (g.at(ix, iy), out.at(ix, iy));
                let (px, py) = g.center(ix, iy);
                let inside = (px - cx).hypot(py - cy) <= r;
                if before == GRID_UNKNOWN || !inside || !is_occupied(before) {
                    assert_eq!(after, before, "case {case}: ({ix}, {iy}) changed");
                } else {
                    assert_eq!(after, FREE_LOGIT, "case {case}: ({ix}, {iy}) kept");
                }
            }
        }
    }
}

#[test]
fn a_refusal_no_clearing_can_lift_aborts_at_once() {
    let mut h = rpp_host(OnBlock::Recover);
    h.nav.set_goal(GOAL, h.now);
    h.answer(Err(PlanError::GoalOffGrid)).unwrap();
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::OffGrid));
    let mut h = rpp_host(OnBlock::Recover);
    h.nav.set_goal(GOAL, h.now);
    h.answer(Err(PlanError::RouteBlockedByKeepout)).unwrap();
    assert_eq!(
        h.nav.state(),
        NavState::Aborted(AbortReason::RouteBlockedByKeepout)
    );
}

#[test]
fn a_plan_that_never_comes_times_out() {
    let mut h = rpp_host(OnBlock::Recover);
    h.nav.set_goal(GOAL, h.now);
    h.ticks(ticks_in(10.0), Verdict::Admit);
    assert_eq!(h.nav.state(), NavState::Planning, "9.95 s");
    h.tick(Verdict::Admit);
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::PlanTimeout));
}

const COLLISION: Verdict = Verdict::Stopped(StopReason::Collision);

#[test]
fn a_held_base_asks_for_another_way_and_takes_only_another_way() {
    // The same way back: recovery is over.
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.ticks(ticks_in(5.0), COLLISION);
    assert_eq!(h.nav.plan_request(h.now), None, "not held yet");
    h.tick(COLLISION);
    assert_eq!(
        h.nav.cause(),
        Some(BlockCause::GuardHeld(StopReason::Collision))
    );
    h.answer(Ok(straight()))
        .expect("a hold reroute is asked for");
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::GuardHeld));

    // Another way: taken and counted.
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.ticks(ticks_in(5.0) + 1, COLLISION);
    h.answer(Ok(short_detour())).unwrap();
    assert_eq!(h.nav.state(), NavState::Following);
    assert_eq!(h.nav.path_revision(), 2);
    assert_eq!(h.nav.hold_reroutes, 1);
    // Held twice more: the second reroute is taken, the third is past the limit.
    h.ticks(ticks_in(5.0) + 1, COLLISION);
    h.answer(Ok(mirrored_detour())).unwrap();
    assert_eq!(h.nav.path_revision(), 3, "two reroutes per goal");
    h.ticks(ticks_in(5.0) + 1, COLLISION);
    assert_eq!(h.nav.plan_request(h.now), None);
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::GuardHeld));
}

#[test]
fn a_hold_reroute_that_is_owed_is_waited_for() {
    // A host that answers late: the hold clock firing again does not end the goal while the
    // host still has `plan_timeout_s` to answer the reroute.
    let d = NavigatorParams::default();
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.ticks(ticks_in(d.guard_held_s) + 1, COLLISION);
    let req = h
        .nav
        .plan_request(h.now)
        .expect("a hold reroute is asked for");
    let asked = h.now - DT_NS;
    h.ticks(ticks_in(d.guard_held_s) + 2, COLLISION);
    assert_eq!(h.nav.state(), NavState::Following, "held again, still owed");
    assert_eq!(h.nav.plan_request(h.now), Some(req));
    while h.now < asked + ns(d.plan_timeout_s) {
        assert_eq!(h.nav.state(), NavState::Following);
        assert_eq!(h.nav.plan_request(h.now), Some(req));
        h.tick(COLLISION);
    }
    // At the timeout, not a further `guard_held_s` later.
    h.tick(COLLISION);
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::GuardHeld));
}

#[test]
fn a_keepout_hold_ends_recovery_without_a_reroute() {
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.ticks(ticks_in(5.0) + 1, Verdict::Stopped(StopReason::Keepout));
    assert_eq!(h.nav.plan_request(h.now), None);
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::GuardHeld));
}

#[test]
fn short_gaps_between_stops_keep_the_hold_clock_and_long_ones_restart_it() {
    // 0.5 s of stops, 0.25 s admitted: one hold, 5 s after the first stop.
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    let mut held_at = None;
    for i in 0..ticks_in(8.0) {
        let v = if i % 15 < 10 {
            COLLISION
        } else {
            Verdict::Admit
        };
        h.tick(v);
        if h.nav.plan_request(h.now).is_some() {
            held_at = Some(i);
            break;
        }
    }
    let i = held_at.expect("held");
    assert!(
        (ticks_in(5.0)..ticks_in(5.5)).contains(&i),
        "held at tick {i}"
    );

    // 0.5 s of stops, 1.5 s admitted: the clock restarts every time.
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    for i in 0..ticks_in(12.0) {
        let v = if i % 40 < 10 {
            COLLISION
        } else {
            Verdict::Admit
        };
        h.tick(v);
        assert_eq!(h.nav.plan_request(h.now), None, "tick {i}");
    }
    assert_eq!(h.nav.state(), NavState::Following);
}

#[test]
fn a_park_between_two_stops_is_not_time_held() {
    // Stopped, then parked on a block for longer than a hold: no twist is judged while parked.
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.ticks(5, COLLISION);
    for _ in 0..ticks_in(6.0) {
        h.set_crop(blocked_crop());
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.cause(), Some(BlockCause::PathBlocked), "parked");
    // The block clears; the first twist stepped after it is stopped (the ticks before it, still
    // parked, judge nothing). That stop starts a hold: it does not end one begun before the park.
    for _ in 0..2 {
        h.set_crop(clear_crop());
        h.tick(COLLISION);
    }
    assert_eq!(h.nav.state(), NavState::Following);
    assert_eq!(h.nav.cause(), None, "a stop after the park is no hold yet");
    h.ticks(ticks_in(4.5), COLLISION);
    assert_eq!(h.nav.cause(), None);
    h.ticks(ticks_in(0.6), COLLISION);
    assert_eq!(
        h.nav.cause(),
        Some(BlockCause::GuardHeld(StopReason::Collision)),
        "held 5 s after the first stop past the park"
    );
}

#[test]
fn a_turn_the_base_cannot_make_where_it_stands_is_no_reason_to_give_up() {
    // A block replan refused TurnBlocked: no candidate, and under Ask the report still comes.
    let mut h = rpp_host(OnBlock::Ask);
    h.following();
    h.confirm_block();
    h.answer(Err(PlanError::TurnBlocked))
        .expect("the block's replan");
    assert_eq!(h.nav.state(), NavState::Following);
    for _ in 0..ticks_in(1.0) {
        h.set_crop(blocked_crop());
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.state(), NavState::Blocked);
    assert_eq!(h.nav.report().unwrap().cause, BlockCause::PathBlocked);

    // A progress replan refused TurnBlocked: the goal goes on, and the next window without
    // progress ends it as no progress.
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.ticks(ticks_in(20.0) + 1, Verdict::Admit);
    h.answer(Err(PlanError::TurnBlocked))
        .expect("the progress replan");
    assert_eq!(h.nav.state(), NavState::Following);
    h.ticks(ticks_in(20.0) + 1, Verdict::Admit);
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::NoProgress));
}

#[test]
fn stops_on_a_fallback_end_recovery_as_no_free_rollout() {
    let p = NavigatorParams {
        hold_reroutes_max: 0,
        ..params(OnBlock::Ask)
    };
    let mut h = Host::new(
        p,
        Probe {
            fall_back: true,
            ..Probe::rpp()
        },
    );
    h.following();
    h.ticks(ticks_in(0.5) + 1, COLLISION);
    assert_eq!(h.nav.state(), NavState::Blocked);
    assert_eq!(h.nav.report().unwrap().cause, BlockCause::NoFreeRollout);
    assert_eq!(
        BlockCause::NoFreeRollout.abort_reason(),
        AbortReason::GuardHeld
    );
}

#[test]
fn no_progress_asks_one_replan_then_ends_recovery() {
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.ticks(ticks_in(20.0) + 1, Verdict::Admit);
    h.answer(Ok(straight())).expect("one replan");
    assert_eq!(h.nav.path_revision(), 2);
    assert_eq!(h.nav.state(), NavState::Following);
    h.ticks(ticks_in(20.0) + 1, Verdict::Admit);
    assert_eq!(h.nav.plan_request(h.now), None);
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::NoProgress));

    // Near the goal it may take its time.
    let mut h = rpp_host(OnBlock::Recover);
    h.pose = Pose2 {
        x_m: 1.8,
        y_m: 0.0,
        theta_rad: 3.0,
    };
    h.nav.set_goal(GOAL, h.now);
    h.answer(Ok(Planned {
        path: vec![(1.8, 0.0), (2.0, 0.0)],
        unknown_m: 0.0,
        outline: None,
        ..Planned::default()
    }))
    .unwrap();
    h.ticks(ticks_in(45.0), Verdict::Admit);
    assert_eq!(h.nav.state(), NavState::Following);
    assert_eq!(h.nav.plan_request(h.now), None);
}

#[test]
fn a_progress_window_with_a_request_owed_does_not_spend_the_replan() {
    // A block replan never answered: the progress windows that run out meanwhile ask nothing,
    // so the block timeout ends the goal, not a second window.
    let p = NavigatorParams {
        progress_window_s: 2.0,
        ..params(OnBlock::Recover)
    };
    let blocked = || {
        let mut h = Host::new(
            p,
            Probe {
                avoid: true,
                ..Probe::rpp()
            },
        );
        h.following();
        h.confirm_block();
        h
    };
    let mut h = blocked();
    let start = h.now;
    let req = h.nav.plan_request(h.now).expect("the block's replan");
    while h.now < start + ns(4.1) {
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.state(), NavState::Following, "two windows run out");
    assert_eq!(h.nav.plan_request(h.now), Some(req));
    while h.now < start + ns(10.1) {
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::Blocked));

    // The block reads clear and the host never answers: once the request is past its timeout a
    // window spends the replan, and the next one ends the goal.
    let mut h = blocked();
    let asked = h.now;
    while h.now < asked + ns(p.plan_timeout_s + 2.0 * p.progress_window_s + 0.1)
        && h.nav.state() == NavState::Following
    {
        h.set_crop(clear_crop());
        h.tick(Verdict::Admit);
    }
    assert_eq!(
        h.nav.state(),
        NavState::Aborted(AbortReason::NoProgress),
        "an owed request past its timeout does not hold off the progress windows"
    );
}

/// Pins that the block timeout ends the goal: under `OnBlock::Recover`, a base held by a block
/// with no way round ends `Aborted(Blocked)` once the timeout has run.
/// `a_wall_across_the_way_ends_the_goal_blocked_with_the_base_parked` (`tests/navigator.rs`)
/// pins the same through the simulator.
#[test]
fn a_parked_block_ends_the_goal_blocked_under_recover() {
    for avoid in [false, true] {
        let mut h = Host::new(
            params(OnBlock::Recover),
            Probe {
                avoid,
                ..Probe::rpp()
            },
        );
        h.following();
        let mut ended = None;
        for i in 0..ticks_in(12.0) {
            h.set_crop(blocked_crop());
            h.tick(Verdict::Admit);
            h.answer(Err(PlanError::NoPath));
            if h.nav.state() != NavState::Following {
                ended = Some(i);
                break;
            }
        }
        let i = ended.unwrap_or_else(|| panic!("avoid {avoid}: never ended"));
        assert_eq!(
            h.nav.state(),
            NavState::Aborted(AbortReason::Blocked),
            "avoid {avoid}"
        );
        let after = (i + 1) as f64 * DT_NS as f64 * 1e-9;
        assert!(
            (10.0..10.5).contains(&after),
            "avoid {avoid}: ended after {after} s"
        );
    }
}

#[test]
fn recover_aborts_with_the_cause_and_ask_parks_with_four_options() {
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    for _ in 0..ticks_in(10.5) {
        h.set_crop(blocked_crop());
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::Blocked));
    assert!(h.nav.report().is_none());

    let h = blocked_host();
    let r = h.nav.report().unwrap();
    assert_eq!(r.seq, 1);
    assert_eq!(r.cause, BlockCause::PathBlocked);
    assert!(r.blocked_at.is_some());
    let got: Vec<_> = r.options.iter().map(|o| (o.choice, o.feasible)).collect();
    assert_eq!(
        got,
        [
            (Choice::Reroute, false),
            (Choice::Wait, true),
            (Choice::ResumeGoal, true),
            (Choice::GiveUp, true)
        ]
    );
}

/// An RPP host parked on a block under [`OnBlock::Ask`], its first report issued.
fn blocked_host() -> Host<Probe> {
    let mut h = rpp_host(OnBlock::Ask);
    h.following();
    h.confirm_block();
    for _ in 0..ticks_in(1.0) {
        if h.nav.state() == NavState::Blocked {
            break;
        }
        h.set_crop(blocked_crop());
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.state(), NavState::Blocked);
    // Drop the block's own replan; the candidate requests come on the next ticks.
    h
}

#[test]
fn resolve_refuses_what_it_cannot_do() {
    let mut h = rpp_host(OnBlock::Ask);
    assert_eq!(
        h.nav.resolve(1, Choice::Wait, h.now),
        Err(ResolveError::NotBlocked)
    );
    let mut h = blocked_host();
    let seq = h.nav.report().unwrap().seq;
    assert_eq!(
        h.nav.resolve(seq + 1, Choice::Wait, h.now),
        Err(ResolveError::Stale { current: seq })
    );
    assert_eq!(
        h.nav.resolve(seq, Choice::Reroute, h.now),
        Err(ResolveError::Infeasible)
    );
    for c in [
        Choice::Push,
        Choice::PickPlace,
        Choice::AskHuman,
        Choice::Act,
    ] {
        assert_eq!(
            h.nav.resolve(seq, c, h.now),
            Err(ResolveError::Unsupported(c))
        );
    }
    assert_eq!(h.nav.state(), NavState::Blocked);
    assert!(ResolveError::Stale { current: 3 }.to_string().contains('3'));
}

#[test]
fn each_choice_lands_where_it_says() {
    // Reroute, once a way round is in hand.
    let mut h = blocked_host();
    h.set_crop(blocked_crop());
    h.tick(Verdict::Admit);
    h.answer(Ok(short_detour())).expect("a candidate request");
    let r = h.nav.report().unwrap();
    assert!(r.options[0].feasible);
    let seq = r.seq;
    assert_eq!(h.nav.resolve(seq, Choice::Reroute, h.now), Ok(()));
    assert_eq!(h.nav.state(), NavState::Following);
    assert_eq!(h.nav.path(), short_detour().path.as_slice());
    assert!(h.nav.report().is_none());

    // Wait: still blocked, the report issued again after `wait_s`.
    let mut h = blocked_host();
    let seq = h.nav.report().unwrap().seq;
    assert_eq!(h.nav.resolve(seq, Choice::Wait, h.now), Ok(()));
    assert_eq!(h.nav.state(), NavState::Blocked);
    for _ in 0..ticks_in(10.0) + 1 {
        h.set_crop(blocked_crop());
        h.tick(Verdict::Admit);
        h.answer(Err(PlanError::NoPath));
    }
    assert_eq!(h.nav.state(), NavState::Blocked);
    assert_eq!(h.nav.report().unwrap().seq, seq + 1);

    // Resume: a fresh plan.
    let mut h = blocked_host();
    let seq = h.nav.report().unwrap().seq;
    assert_eq!(h.nav.resolve(seq, Choice::ResumeGoal, h.now), Ok(()));
    assert_eq!(h.nav.state(), NavState::Planning);
    assert!(h.nav.plan_request(h.now).is_some());
    assert!(h.nav.report().is_none());

    // Give up.
    let mut h = blocked_host();
    let seq = h.nav.report().unwrap().seq;
    assert_eq!(h.nav.resolve(seq, Choice::GiveUp, h.now), Ok(()));
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::GivenUp));
}

#[test]
fn a_path_that_clears_carries_on_and_a_block_that_stays_runs_out_of_budget() {
    let mut h = blocked_host();
    let rev = h.nav.path_revision();
    for _ in 0..ticks_in(1.0) {
        h.set_crop(clear_crop());
        h.tick(Verdict::Admit);
        if h.nav.state() != NavState::Blocked {
            break;
        }
    }
    assert_eq!(h.nav.state(), NavState::Following);
    assert_eq!(h.nav.path_revision(), rev, "the kept path");
    assert!(h.nav.report().is_none());

    let p = NavigatorParams {
        blocked_budget_s: 3.0,
        ..params(OnBlock::Ask)
    };
    let mut h = Host::new(p, Probe::rpp());
    h.following();
    h.confirm_block();
    let mut n = 0;
    while h.nav.state() != NavState::Aborted(AbortReason::Blocked) && n < ticks_in(5.0) {
        h.set_crop(blocked_crop());
        h.tick(Verdict::Admit);
        n += 1;
    }
    assert_eq!(h.nav.state(), NavState::Aborted(AbortReason::Blocked));
}

#[test]
fn crops_that_stop_coming_never_read_as_a_cleared_path() {
    // Blocked: the same crop again, then none at all, is no new reading; the block stands.
    let mut h = blocked_host();
    let seq = h.nav.report().unwrap().seq;
    h.ticks(ticks_in(3.0), Verdict::Admit);
    assert_eq!(h.nav.state(), NavState::Blocked, "the same crop again");
    h.crop = None;
    h.ticks(ticks_in(3.0), Verdict::Admit);
    assert_eq!(h.nav.state(), NavState::Blocked, "no crop");
    assert_eq!(h.nav.report().unwrap().seq, seq, "the same report");
    // Crops that read clear still clear it.
    for _ in 0..ticks_in(1.0) {
        h.set_crop(clear_crop());
        h.tick(Verdict::Admit);
        if h.nav.state() != NavState::Blocked {
            break;
        }
    }
    assert_eq!(h.nav.state(), NavState::Following);

    // Following: a base parked on a confirmed block stays parked through the stall.
    let mut h = rpp_host(OnBlock::Recover);
    h.following();
    h.confirm_block();
    h.crop = None;
    for _ in 0..ticks_in(3.0) {
        assert_eq!(h.tick(Verdict::Admit), Proposal::REST, "parked");
    }
    assert_eq!(h.nav.cause(), Some(BlockCause::PathBlocked));
}

#[test]
fn a_pause_keeps_the_time_already_blocked_against_the_budget() {
    let p = NavigatorParams {
        blocked_budget_s: 3.0,
        ..params(OnBlock::Ask)
    };
    let mut h = Host::new(p, Probe::rpp());
    let blocked_crops_until = |h: &mut Host<Probe>, state: NavState, s: f64| {
        for _ in 0..ticks_in(s) {
            if h.nav.state() == state {
                break;
            }
            h.set_crop(blocked_crop());
            h.tick(Verdict::Admit);
        }
    };
    h.following();
    h.confirm_block();
    blocked_crops_until(&mut h, NavState::Blocked, 1.0);
    assert_eq!(h.nav.state(), NavState::Blocked);
    // Two of the three seconds blocked, then an operator takes over and hands back.
    for _ in 0..ticks_in(2.0) {
        h.set_crop(blocked_crop());
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.state(), NavState::Blocked);
    h.nav.pause();
    h.nav.resume(h.now);
    h.answer(Ok(straight())).expect("a fresh plan");
    h.confirm_block();
    blocked_crops_until(&mut h, NavState::Blocked, 1.0);
    assert_eq!(h.nav.state(), NavState::Blocked);
    // About one second is left of the budget, not three.
    let aborted = NavState::Aborted(AbortReason::Blocked);
    blocked_crops_until(&mut h, aborted, 1.5);
    assert_eq!(h.nav.state(), aborted);
}

#[test]
fn pause_resume_and_cancel_from_each_active_state() {
    type Setup = fn(&mut Host<Probe>);
    let setups: [(&str, Setup); 3] = [
        ("planning", |h| h.nav.set_goal(GOAL, h.now)),
        ("following", |h| h.following()),
        ("blocked", |h| *h = blocked_host()),
    ];
    for (name, setup) in setups {
        let mut h = rpp_host(OnBlock::Ask);
        setup(&mut h);
        h.nav.pause();
        assert_eq!(h.nav.state(), NavState::PausedTeleop, "{name}");
        assert_eq!(h.nav.plan_request(h.now), None, "{name}");
        assert!(h.nav.report().is_none(), "{name}");
        assert_eq!(h.tick(Verdict::Admit), Proposal::REST);
        h.nav.resume(h.now);
        assert_eq!(h.nav.state(), NavState::Planning, "{name}");
        h.answer(Ok(straight())).expect("a fresh plan");
        assert_eq!(h.nav.state(), NavState::Following, "{name}");

        let mut h = rpp_host(OnBlock::Ask);
        setup(&mut h);
        h.nav.cancel();
        assert_eq!(h.nav.state(), NavState::Canceled, "{name}");
        assert_eq!(h.nav.plan_request(h.now), None, "{name}");
        assert!(h.nav.report().is_none(), "{name}");
    }
}

#[test]
fn an_answer_to_another_request_is_dropped() {
    let mut h = rpp_host(OnBlock::Recover);
    h.nav.set_goal(GOAL, h.now);
    let req = h.nav.plan_request(h.now).unwrap();
    let view = h.view();
    let mut nav = h.nav.clone();
    nav.plan_result(req.seq + 1, Ok(straight()), &view);
    assert_eq!(nav.state(), NavState::Planning);
    assert_eq!(nav.plan_request(h.now), Some(req), "still owed");
    nav.plan_result(req.seq, Ok(straight()), &view);
    assert_eq!(nav.state(), NavState::Following);
}

#[test]
fn choice_words_round_trip() {
    for c in (1..=8).filter_map(Choice::from_code) {
        if let Some(name) = choice_name(c) {
            assert_eq!(choice_from_name(name), Some(c));
        }
    }
    assert_eq!(choice_name(Choice::GiveUp), Some("abandon"));
    assert_eq!(choice_name(Choice::ResumeGoal), Some("resume"));
    assert_eq!(choice_name(Choice::Push), None);
    assert_eq!(choice_from_name("push"), None);
}

#[test]
fn params_refuse_what_the_navigator_cannot_run() {
    assert_eq!(NavigatorParams::default().validate(), Ok(()));
    let bad = [
        NavigatorParams {
            block_hits: 0,
            ..NavigatorParams::default()
        },
        NavigatorParams {
            block_hits: 4,
            ..NavigatorParams::default()
        },
        NavigatorParams {
            block_window: 17,
            block_hits: 2,
            ..NavigatorParams::default()
        },
        NavigatorParams {
            max_plan_failures: 0,
            ..NavigatorParams::default()
        },
        NavigatorParams {
            replan_period_s: 0.0,
            ..NavigatorParams::default()
        },
        NavigatorParams {
            wait_s: f64::NAN,
            ..NavigatorParams::default()
        },
        NavigatorParams {
            near_block_m: -1.0,
            ..NavigatorParams::default()
        },
    ];
    for p in bad {
        assert!(p.validate().is_err(), "{p:?}");
        assert!(Navigator::new(p, FP, Probe::rpp()).is_err());
    }
}

/// Every event `state::next` knows.
fn all_events() -> Vec<Event> {
    let reasons = (1..=14).filter_map(AbortReason::from_code);
    let choices = (1..=8).filter_map(Choice::from_code);
    let mut out = vec![
        Event::Goal,
        Event::Cancel,
        Event::PlanOk,
        Event::Reached,
        Event::Pause,
        Event::Resume { has_plan: true },
        Event::Resume { has_plan: false },
        Event::Blocked,
        Event::PathCleared,
        Event::ActEnded,
        Event::GoalResumed { replan: true },
        Event::GoalResumed { replan: false },
        Event::Deliver,
        Event::Delivered,
        Event::Move,
        Event::MoveEnded,
    ];
    for r in reasons {
        out.extend([Event::Rejected(r), Event::PlanFailed(r), Event::GaveUp(r)]);
    }
    out.extend(choices.map(Event::Decided));
    out
}

#[test]
fn seeded_event_storms_keep_the_invariants() {
    let events = all_events();
    let mut x = 0x00c0_ffee_5eedu64;
    let mut draw = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    for case in 0..500 {
        let on = if case % 2 == 0 {
            OnBlock::Recover
        } else {
            OnBlock::Ask
        };
        let p = NavigatorParams {
            guard_held_s: 1.0,
            progress_window_s: 3.0,
            block_timeout_s: 2.0,
            wait_s: 1.0,
            blocked_budget_s: 6.0,
            ..params(on)
        };
        let mut h = Host::new(
            p,
            Probe {
                avoid: case % 3 == 0,
                ..Probe::rpp()
            },
        );
        let mut last_seq = 0;
        for step in 0..300 {
            let before = h.nav.state();
            match draw(12) {
                0 => h.nav.set_goal(GOAL, h.now),
                1 => h.nav.cancel(),
                2 => h.nav.pause(),
                3 => h.nav.resume(h.now),
                4 => {
                    let r = match draw(5) {
                        0 => Ok(straight()),
                        1 => Ok(short_detour()),
                        2 => Ok(long_detour()),
                        3 => Err(PlanError::NoPath),
                        _ => Err(PlanError::GoalOffGrid),
                    };
                    h.answer(r);
                }
                5 => h.answer_as(draw(50), Ok(straight())),
                6 => h.set_crop(if draw(2) == 0 {
                    clear_crop()
                } else {
                    blocked_crop()
                }),
                7 => {
                    let seq = h.nav.report().map_or(0, |r| r.seq) + draw(2);
                    let c = Choice::from_code(1 + draw(8) as u8).unwrap();
                    let _ = h.nav.resolve(seq, c, h.now);
                }
                8 => h.now += draw(3_000_000_000),
                _ => {
                    let v = match draw(4) {
                        0 => COLLISION,
                        1 => Verdict::Stopped(StopReason::Keepout),
                        _ => Verdict::Admit,
                    };
                    let following = h.nav.state() == NavState::Following;
                    let prop = h.tick(v);
                    if !following {
                        assert_eq!(prop, Proposal::REST, "case {case} step {step}");
                    }
                }
            }
            let after = h.nav.state();
            assert!(
                after == before || events.iter().any(|&e| next(before, e) == after),
                "case {case} step {step}: {before:?} -> {after:?}"
            );
            assert_eq!(
                h.nav.report().is_some(),
                after == NavState::Blocked,
                "case {case} step {step}: {after:?}"
            );
            let (a, b) = (h.nav.plan_request(h.now), h.nav.plan_request(h.now));
            assert_eq!(a, b);
            if let Some(r) = a {
                assert!(r.seq >= last_seq, "case {case} step {step}");
                last_seq = r.seq;
            }
            if !after.holds_goal() {
                assert_eq!(h.nav.plan_request(h.now), None, "case {case} step {step}");
            }
        }
    }
}

/// A way back past which the tail would hit a wall and a nose would not: with a controller that
/// follows legs it is driven back and judged by the tail, as a plan too; by its points alone it
/// would be clear.
#[test]
fn a_way_back_is_judged_by_the_end_that_goes_first() {
    let tail = Footprint::Rect {
        x_min_m: -0.53,
        x_max_m: 0.25,
        y_min_m: -0.2,
        y_max_m: 0.2,
    };
    let crop = |walls: &[(f64, f64, f64, f64)]| {
        let cost = CostParams {
            footprint: tail,
            ..CostParams::default()
        };
        costmap(&room(6.0, 0.05, walls), &cost)
    };
    let wall = [(-1.4, -0.5, -1.35, 0.5)];
    let goal = Pose2 {
        x_m: -1.0,
        y_m: 0.0,
        theta_rad: 0.0,
    };
    let legs = vec![Leg::back(Pose2::default(), 1.0, 0.0)];
    let plan = Planned {
        path: path_of(&legs, 0.01),
        legs,
        unknown_m: 0.0,
        outline: None,
    };
    let curves = CurveFollower::new(FollowParams::default(), CurveFollowParams::default());
    let mut h = Host::new(params(OnBlock::Recover), curves);
    h.nav = Navigator::new(params(OnBlock::Recover), tail, h.nav.controller().clone()).unwrap();
    h.drive = true;
    h.set_crop(crop(&[]));
    h.nav.set_goal(goal, h.now);
    h.answer(Ok(plan.clone())).unwrap();
    assert_eq!(h.nav.legs(), plan.legs);
    assert!(h.tick(Verdict::Admit).aimed.cmd.v < 0.0);
    let mut open = h.clone();
    open.ticks(400, Verdict::Admit);
    assert_eq!(open.nav.state(), NavState::Succeeded);
    assert!((open.pose.x_m + 1.0).abs() < 0.05, "{:?}", open.pose);
    for _ in 0..2 {
        h.set_crop(crop(&wall));
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.cause(), Some(BlockCause::PathBlocked));
    // The same way again is no way out.
    let revision = h.nav.path_revision();
    h.answer(Ok(plan.clone()))
        .expect("a request for another way");
    assert_eq!(h.nav.path_revision(), revision);

    let mut h = rpp_host(OnBlock::Recover);
    h.nav = Navigator::new(params(OnBlock::Recover), tail, Probe::rpp()).unwrap();
    h.set_crop(crop(&[]));
    h.nav.set_goal(goal, h.now);
    h.answer(Ok(plan)).unwrap();
    assert!(h.nav.legs().is_empty());
    for _ in 0..2 {
        h.set_crop(crop(&wall));
        h.tick(Verdict::Admit);
    }
    assert_eq!(h.nav.cause(), None);
}

/// A door shut by its cells' centres and open by the points seen in them: with the points the way
/// through it is taken and stays clear crop after crop, by the cells it is neither.
#[test]
fn a_door_open_by_its_points_is_no_block() {
    let (door, points) = tight_door(&[]);
    let start = Pose2 {
        y_m: 0.025,
        ..Pose2::default()
    };
    let legs = vec![Leg::ahead(start, 1.5, 0.0)];
    let plan = Planned {
        path: path_of(&legs, 0.01),
        legs,
        unknown_m: 0.0,
        outline: None,
    };
    for (seen, blocked) in [(Some(points), false), (None, true)] {
        let curves = CurveFollower::new(FollowParams::default(), CurveFollowParams::default());
        let mut h = Host::new(params(OnBlock::Recover), curves.clone());
        h.nav = Navigator::new(params(OnBlock::Recover), TIGHT, curves).unwrap();
        h.pose = start;
        h.points = seen;
        h.nav.set_goal(Pose2 { x_m: 1.5, ..start }, h.now);
        h.answer(Ok(plan.clone())).unwrap();
        for _ in 0..3 {
            h.set_crop(door.clone());
            h.tick(Verdict::Admit);
        }
        let cause = blocked.then_some(BlockCause::PathBlocked);
        assert_eq!(h.nav.cause(), cause);
        if !blocked {
            continue;
        }
        // A plan offered for the block is judged the same way.
        let revision = h.nav.path_revision();
        let mut told = h.clone();
        h.answer(Ok(plan.clone()))
            .expect("a request for another way");
        assert_eq!(h.nav.path_revision(), revision);
        told.points = Some(tight_door(&[]).1);
        told.answer(Ok(plan.clone())).expect("the same request");
        assert_eq!(told.nav.path_revision(), revision + 1);
    }
}

/// With [`NavigatorParams::park_within_m`] a block farther off stops nothing, while a way round is asked for;
/// nearer, the base stands.
#[test]
fn a_block_farther_off_than_it_parks_within_is_driven_towards() {
    let within = NavigatorParams {
        park_within_m: Some(0.5),
        ..params(OnBlock::Recover)
    };
    let mut h = Host::new(within, Probe::rpp());
    h.following();
    h.confirm_block();
    assert_eq!(h.nav.cause(), Some(BlockCause::PathBlocked));
    let steps = h.nav.controller().steps;
    h.tick(Verdict::Admit);
    assert_eq!(h.nav.controller().steps, steps + 1, "it drives on");
    assert!(
        h.nav.plan_request(h.now).is_some(),
        "and asks for a way round"
    );

    h.pose.x_m = 0.6;
    h.set_crop(blocked_crop());
    h.tick(Verdict::Admit);
    assert_eq!(h.tick(Verdict::Admit), Proposal::REST);
}

/// A wall 5 mm inside the outline all along the way is no block with a centimetre of slack, for the way kept and
/// for one offered; one across the way still is.
#[test]
fn a_wall_that_noise_puts_inside_the_outline_is_no_block_with_slack() {
    // Shorter ahead than wide, so that the map's own ring round an obstacle is smaller than its half width.
    let outline = Footprint::Rect {
        x_min_m: -0.3,
        x_max_m: 0.15,
        y_min_m: -0.23,
        y_max_m: 0.23,
    };
    let crop = |wall| {
        let cost = CostParams {
            footprint: outline,
            ..CostParams::default()
        };
        costmap(&room(6.0, 0.05, &[wall]), &cost)
    };
    // The middle of its cells is 0.225 off the way, from farther on than the base stands: what it stands in is no block.
    let (beside, across) = ((0.8, 0.2, 2.5, 0.25), (1.0, -0.5, 1.05, 0.5));
    let legs = vec![Leg::ahead(Pose2::default(), 2.0, 0.0)];
    let plan = Planned {
        path: path_of(&legs, 0.01),
        legs,
        ..Planned::default()
    };
    let curves = CurveFollower::new(FollowParams::default(), CurveFollowParams::default());
    for (slack, wall, blocked) in [
        (0.0, beside, true),
        (0.01, beside, false),
        (0.01, across, true),
    ] {
        let with = NavigatorParams {
            block_slack_m: slack,
            ..params(OnBlock::Recover)
        };
        reads(curves.clone(), with, outline, &plan, crop(wall), blocked);
        // Without legs the points are checked, by the same outline.
        let points = Planned {
            legs: Vec::new(),
            ..plan.clone()
        };
        reads(Probe::rpp(), with, outline, &points, crop(wall), blocked);
    }
}

/// Follow `plan` with `crop` in sight: whether the way kept, and the same one offered, are blocked.
fn reads<C: Controller + Clone>(
    controller: C,
    params: NavigatorParams,
    outline: Footprint,
    plan: &Planned,
    crop: Grid<u8>,
    blocked: bool,
) {
    let mut h = Host::new(params, controller);
    h.nav = Navigator::new(params, outline, h.nav.controller().clone()).unwrap();
    h.nav.set_goal(GOAL, h.now);
    h.answer(Ok(plan.clone())).unwrap();
    for _ in 0..3 {
        h.set_crop(crop.clone());
        h.tick(Verdict::Admit);
    }
    let cause = blocked.then_some(BlockCause::PathBlocked);
    assert_eq!(h.nav.cause(), cause, "{} m of slack", params.block_slack_m);
    assert_eq!(*h.nav.outline(), outline, "the guard's is the whole one");
    assert_eq!(h.nav.clear_on(plan, &h.view()), !blocked);
}

/// A plan for a slimmer outline is followed, stepped and checked with it for as long as it is
/// followed, and no longer: whoever drives next is judged by the whole one.
#[test]
fn a_ways_own_outline_lasts_as_long_as_the_way() {
    let slim = Footprint::Circle { radius_m: 0.15 };
    let slimmer = |plan: Planned| Planned {
        outline: Some(slim),
        ..plan
    };
    let mut h = rpp_host(OnBlock::Ask);
    h.nav.set_goal(GOAL, h.now);
    assert_eq!(*h.nav.outline(), FP);
    h.answer(Ok(slimmer(straight()))).unwrap();
    assert_eq!(*h.nav.outline(), slim);
    h.tick(Verdict::Admit);
    assert_eq!(h.nav.controller().outline, slim, "the step is given it");

    type End = fn(&mut Host<Probe>);
    let ends: [(&str, End); 5] = [
        ("a new goal", |h| h.nav.set_goal(GOAL, h.now)),
        ("cancelled", |h| h.nav.cancel()),
        ("paused", |h| h.nav.pause()),
        ("aborted", |h| {
            h.ticks(ticks_in(5.0) + 1, COLLISION);
            h.answer(Err(PlanError::GoalOffGrid));
            let seq = h.nav.report().expect("held and no other way").seq;
            assert_ne!(*h.nav.outline(), FP, "blocked, the way is kept");
            h.nav.resolve(seq, Choice::GiveUp, h.now).unwrap();
        }),
        ("reached", |h| {
            h.drive = true;
            h.ticks(600, Verdict::Admit);
            assert_eq!(h.nav.state(), NavState::Succeeded);
        }),
    ];
    for (how, end) in ends {
        let mut h = h.clone();
        end(&mut h);
        assert_eq!(*h.nav.outline(), FP, "{how}");
    }

    // A way round without one of its own is judged and driven by the whole outline again.
    h.confirm_block();
    h.answer(Ok(short_detour())).unwrap();
    assert_eq!(h.nav.path(), short_detour().path);
    assert_eq!(*h.nav.outline(), FP);

    // An outline without the turn centre says nothing is in the way.
    let mut h = rpp_host(OnBlock::Recover);
    h.nav.set_goal(GOAL, h.now);
    h.answer(Ok(Planned {
        outline: Some(Footprint::Circle { radius_m: f64::NAN }),
        ..straight()
    }))
    .unwrap();
    assert_eq!(h.nav.state(), NavState::Planning, "no plan");
}

/// A door too tight for the whole outline and not for the way's own: with it the way is taken as a
/// way round and stays clear, without it neither.
#[test]
fn a_way_is_checked_with_its_own_outline() {
    let wide = TIGHT.grown(0.05);
    let (door, points) = tight_door(&[]);
    let start = Pose2 {
        y_m: 0.025,
        ..Pose2::default()
    };
    let legs = vec![Leg::ahead(start, 1.5, 0.0)];
    for outline in [Some(TIGHT), None] {
        let plan = Planned {
            path: path_of(&legs, 0.01),
            legs: legs.clone(),
            outline,
            ..Planned::default()
        };
        let curves = CurveFollower::new(FollowParams::default(), CurveFollowParams::default());
        let mut h = Host::new(params(OnBlock::Recover), curves.clone());
        h.nav = Navigator::new(params(OnBlock::Recover), wide, curves).unwrap();
        h.pose = start;
        h.points = Some(points.clone());
        h.nav.set_goal(Pose2 { x_m: 1.5, ..start }, h.now);
        h.answer(Ok(plan.clone())).unwrap();
        for _ in 0..3 {
            h.set_crop(door.clone());
            h.tick(Verdict::Admit);
        }
        let blocked = outline.is_none();
        assert_eq!(h.nav.cause(), blocked.then_some(BlockCause::PathBlocked));
        if blocked {
            let mut taken = h.clone();
            h.answer(Ok(plan.clone()))
                .expect("another way is asked for");
            assert_eq!(h.nav.path_revision(), 1);
            let slim = Planned {
                outline: Some(TIGHT),
                ..plan
            };
            taken.answer(Ok(slim)).expect("the same request");
            assert_eq!(taken.nav.path_revision(), 2);
        }
    }
}

/// Held on legs, the same way again is taken: its first motion begins where the base stands now. A
/// controller that drives the points alone is held on them again, legs or no legs.
#[test]
fn the_same_way_again_is_another_only_as_legs() {
    let legs = vec![Leg::ahead(Pose2::default(), 2.0, 0.0)];
    let plan = Planned {
        path: path_of(&legs, 0.01),
        legs,
        ..Planned::default()
    };
    fn held<C: Controller>(controller: C, plan: &Planned) -> (NavState, u64) {
        let mut h = Host::new(params(OnBlock::Recover), controller);
        h.nav.set_goal(GOAL, h.now);
        h.answer(Ok(plan.clone())).unwrap();
        h.ticks(ticks_in(5.0) + 1, COLLISION);
        h.answer(Ok(plan.clone()))
            .expect("another way is asked for");
        (h.nav.state(), h.nav.path_revision())
    }
    let curves = CurveFollower::new(FollowParams::default(), CurveFollowParams::default());
    assert_eq!(held(curves, &plan), (NavState::Following, 2));
    let aborted = NavState::Aborted(AbortReason::GuardHeld);
    assert_eq!(held(Probe::rpp(), &plan), (aborted, 1));
}

/// Driving on towards a block, a way round from where the base was when it asked is not taken: it
/// stands, asks once more and takes the way from there.
#[test]
fn a_way_round_from_a_place_left_behind_is_not_taken() {
    for within in [Some(0.2), None] {
        let p = NavigatorParams {
            park_within_m: within,
            ..params(OnBlock::Recover)
        };
        let mut h = Host::new(p, Probe::rpp());
        at_speed(&mut h);
        h.confirm_block();
        let asked_at = h.pose;
        h.ticks(ticks_in(0.6), Verdict::Admit);
        let gone = h.pose.x_m - asked_at.x_m;
        assert_eq!(gone > 0.1, within.is_some(), "{gone}");
        let round = |from: Pose2| Planned {
            path: vec![(from.x_m, 0.0), (0.7, 0.8), (1.4, 0.8), (2.0, 0.0)],
            ..Planned::default()
        };
        h.answer(Ok(round(asked_at))).expect("it asked");
        if within.is_none() {
            assert_eq!(h.nav.path_revision(), 2, "it stood, so it is where it was");
            continue;
        }
        assert_eq!(h.nav.path_revision(), 1);
        assert_eq!(h.tick(Verdict::Admit), Proposal::REST, "it stands for it");
        assert_eq!(h.nav.state(), NavState::Following);
        h.answer(Ok(round(h.pose))).expect("and asks at once");
        assert_eq!(h.nav.path_revision(), 2);
        assert!(h.tick(Verdict::Admit) != Proposal::REST, "it drives");
    }
}

/// Under [`OnBlock::Ask`] a long way round kept while the base still drove on is not offered from
/// where it stands in the end.
#[test]
fn a_kept_way_round_is_offered_only_where_it_begins() {
    let p = NavigatorParams {
        park_within_m: Some(0.5),
        ..params(OnBlock::Ask)
    };
    let mut h = Host::new(p, Probe::rpp());
    h.following();
    h.confirm_block();
    h.answer(Ok(long_detour())).expect("it asked");
    let mut near = h.clone();
    while near.nav.state() == NavState::Following {
        near.set_crop(blocked_crop());
        near.tick(Verdict::Admit);
    }
    assert!(
        near.nav.report().unwrap().options[0].feasible,
        "still there"
    );
    h.pose.x_m = 0.6;
    h.ticks(ticks_in(0.6), Verdict::Admit);
    let report = h.nav.report().expect("near the block it asks");
    assert!(!report.options[0].feasible);
}

/// A way of two legs blocked on the second one and clear again: the base goes on where it stood,
/// not back to the first.
#[test]
fn a_path_that_clears_is_followed_on_from_where_the_base_is() {
    let corner = Pose2 {
        x_m: 0.5,
        y_m: 0.0,
        theta_rad: std::f64::consts::FRAC_PI_2,
    };
    let start = Pose2::default();
    let legs = vec![
        Leg::ahead(start, 0.5, 0.0),
        Leg::turn(
            Pose2 {
                theta_rad: 0.0,
                ..corner
            },
            corner.theta_rad,
        ),
        Leg::ahead(corner, 1.5, 0.0),
    ];
    let plan = Planned {
        path: path_of(&legs, 0.01),
        legs,
        ..Planned::default()
    };
    let goal = Pose2 { y_m: 1.5, ..corner };
    let wall = costmap(&room(6.0, 0.05, &[(0.0, 1.2, 1.0, 1.3)]), &cost_params());
    fn goes_on<C: Controller>(controller: C, plan: &Planned, goal: Pose2, wall: &Grid<u8>) {
        let mut h = Host::new(params(OnBlock::Ask), controller);
        h.drive = true;
        h.nav.set_goal(goal, h.now);
        h.answer(Ok(plan.clone())).unwrap();
        while h.pose.y_m < 0.5 {
            h.tick(Verdict::Admit);
            assert_eq!(h.nav.state(), NavState::Following, "{:?}", h.pose);
        }
        while h.nav.state() == NavState::Following {
            h.set_crop(wall.clone());
            h.tick(Verdict::Admit);
        }
        assert_eq!(h.nav.state(), NavState::Blocked);
        let stood = h.pose;
        while h.nav.state() == NavState::Blocked {
            h.set_crop(clear_crop());
            h.tick(Verdict::Admit);
        }
        while h.nav.state() == NavState::Following {
            h.tick(Verdict::Admit);
            assert!(h.pose.y_m > stood.y_m - 0.01, "{stood:?} {:?}", h.pose);
            assert!(wrap(h.pose.theta_rad - stood.theta_rad).abs() < 0.2);
        }
        assert_eq!(h.nav.state(), NavState::Succeeded);
    }
    let follow = FollowParams::default();
    let curves = CurveFollower::new(follow, CurveFollowParams::default());
    goes_on(curves, &plan, goal, &wall);
    goes_on(LegFollower::new(follow), &plan, goal, &wall);
    goes_on(Follower::new(follow), &plan, goal, &wall);
}
