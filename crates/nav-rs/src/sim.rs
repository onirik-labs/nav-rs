//! A kinematic closed loop over the whole stack, with no clock and no I/O: a world grid, the
//! costmap and the crop round the base built from it, a plan, the controller, the guard on
//! every command, the command mux, and a base model that integrates what comes out.
//!
//! ```text
//! world -> costmap -> planner -> controller -> guard -> mux -> base model
//!            \-> crop (round the base) ----^-----------^
//! ```
//!
//! One [`Sim::step`] is one control tick of [`SimParams::dt_s`]. The base model is
//! [`DiffDriveBase`]: it holds the twist the mux let through for the tick, with no slip and no
//! lag, so what the sim proves is the stack's decisions, not a robot's dynamics. The world is
//! known exactly; an obstacle that appears is [`Sim::set_world`].
//!
//! Every twist that moves the base goes through [`guard_aimed`] on every tick it is held: the
//! controller's, the operator's ([`Sim::teleop`]) and a caller's own ([`Sim::step_with`]) alike.
//!
//! Deterministic: the same world, parameters and calls give the same poses on any machine,
//! except under MPPI with a finite [`MppiParams::budget`](crate::mppi::MppiParams::budget),
//! which reads the clock.

use crate::controller::{ControlInput, ControlStep, Controller, ControllerSpec, LocalController};
use crate::costmap::{CostParams, costmap, crop_costmap};
use crate::follow::{Base, DiffDriveBase, DiffTwist, FollowParams, Limits};
use crate::footprint::Footprint;
use crate::guard::{Aimed, GuardParams, Verdict, guard_aimed};
use crate::mux::{Holds, Mux, Owner};
use crate::planner::{PlanError, PlanOpts, Planner, TurningAStar, first_blocked};
use crate::state::{AbortReason, Event, NavState, next};
use crate::{Grid, Pose2};

/// `(x0, y0, x1, y1)`, metres.
pub type Rect = (f64, f64, f64, f64);

/// What the synthetic worlds write: floor seen free, and an occupied cell.
pub const FLOOR_LOGIT: i8 = -10;
pub const WALL_LOGIT: i8 = 54;

/// A square room `side_m` across, centred on the origin, at `res` metres per cell: all of it
/// seen, free floor, occupied wherever `occupied` says of a cell's centre.
pub fn room_where(side_m: f64, res: f64, occupied: impl Fn(f64, f64) -> bool) -> Grid<i8> {
    let n = (side_m / res).round() as usize;
    let mut g = Grid::new(-side_m / 2.0, -side_m / 2.0, res, n, n, FLOOR_LOGIT);
    for iy in 0..n {
        for ix in 0..n {
            let (x, y) = g.center(ix, iy);
            if occupied(x, y) {
                g.data[iy * n + ix] = WALL_LOGIT;
            }
        }
    }
    g
}

/// [`room_where`] with `walls` occupied, their edges included.
pub fn room(side_m: f64, res: f64, walls: &[Rect]) -> Grid<i8> {
    room_where(side_m, res, |x, y| {
        walls
            .iter()
            .any(|&(x0, y0, x1, y1)| (x0..=x1).contains(&x) && (y0..=y1).contains(&y))
    })
}

/// What a [`Sim`] runs with. The default rates: control at 20 Hz, a crop every second tick, the
/// kept path checked once a second.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct SimParams {
    /// The control period, s.
    pub dt_s: f64,
    /// Control ticks between two crops of the world round the base.
    pub crop_every: u32,
    /// The crop's side, cells.
    pub crop_cells: usize,
    /// Control ticks between two checks of the kept path against the crop; blocked, it is
    /// planned again.
    pub replan_every: u32,
    /// The base's outline: the one the costmap, the planner and the guard all use, whatever
    /// `cost.footprint`, `plan.footprint` and `guard.footprint` say.
    pub footprint: Footprint,
    pub limits: Limits,
    pub cost: CostParams,
    pub plan: PlanOpts,
    pub guard: GuardParams,
    pub controller: ControllerSpec,
    pub holds: Holds,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            dt_s: 0.05,
            crop_every: 2,
            crop_cells: 80,
            replan_every: 20,
            footprint: Footprint::default(),
            limits: Limits::default(),
            cost: CostParams::default(),
            plan: PlanOpts::default(),
            guard: GuardParams::default(),
            controller: ControllerSpec::Rpp(FollowParams::default()),
            holds: Holds::default(),
        }
    }
}

impl SimParams {
    /// The follower's parameters, whichever controller drives.
    pub fn follow(&self) -> FollowParams {
        match self.controller {
            ControllerSpec::Rpp(follow) | ControllerSpec::Mppi { follow, .. } => follow,
        }
    }

    /// Refuse a set the loop cannot run.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.dt_s > 0.0 && self.dt_s.is_finite()) {
            return Err(format!("dt_s {} must be > 0", self.dt_s));
        }
        if self.crop_every == 0 || self.replan_every == 0 || self.crop_cells == 0 {
            return Err("crop_every, replan_every and crop_cells must be >= 1".into());
        }
        self.footprint.validate()?;
        self.with_one_footprint().cost.validate()?;
        if let ControllerSpec::Mppi { mppi, .. } = self.controller {
            mppi.validate()?;
        }
        Ok(())
    }

    /// The set with [`SimParams::footprint`] written into every part that carries an outline.
    fn with_one_footprint(mut self) -> Self {
        self.cost.footprint = self.footprint;
        self.plan.footprint = self.footprint;
        self.guard.footprint = self.footprint;
        self
    }
}

/// What one control tick did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tick {
    /// Seconds since the sim started, this tick included.
    pub t_s: f64,
    /// Where the base stands after the tick.
    pub pose: Pose2,
    /// What the controller (or the caller, in [`Sim::step_with`]) asked for...
    pub asked: DiffTwist,
    /// ...and what the guard made of it.
    pub verdict: Verdict,
    /// The twist the base held over the tick: the mux's pick of the guarded commands.
    pub cmd: DiffTwist,
    pub owner: Owner,
    pub state: NavState,
    /// The controller's account of its step (MPPI's rollout counts); the default on a tick it
    /// did not run.
    pub control: ControlStep,
    /// The kept path was blocked and planned again this tick.
    pub replanned: bool,
    /// An occupied cell is under the outline where the base now stands.
    pub contact: bool,
}

/// The closed loop. See the [module](self) for what it models.
#[derive(Clone, Debug)]
pub struct Sim {
    params: SimParams,
    base: DiffDriveBase,
    world: Grid<i8>,
    /// The world's costmap: what the planner plans on and contact is judged by.
    cost: Grid<u8>,
    crop: Grid<u8>,
    planner: TurningAStar,
    controller: LocalController,
    mux: Mux,
    state: NavState,
    goal: Option<Pose2>,
    path: Vec<(f64, f64)>,
    pose: Pose2,
    /// The twist the base is holding.
    wheels: DiffTwist,
    teleop: Option<DiffTwist>,
    estop: bool,
    ticks: u64,
}

impl Sim {
    /// The base at rest at `start` in `world`, no goal.
    pub fn new(world: Grid<i8>, start: Pose2, params: SimParams) -> Result<Self, String> {
        params.validate()?;
        let params = params.with_one_footprint();
        let cost = costmap(&world, &params.cost);
        let crop = crop_costmap(
            &world,
            start.x_m,
            start.y_m,
            params.crop_cells,
            &params.cost,
        );
        Ok(Self {
            base: DiffDriveBase {
                limits: params.limits,
            },
            planner: TurningAStar {
                opts: params.plan,
                follow: params.follow(),
                v_max: params.limits.v_max,
            },
            controller: LocalController::new(params.controller),
            mux: Mux::new(params.holds),
            state: NavState::Idle,
            goal: None,
            path: Vec::new(),
            pose: start,
            wheels: DiffTwist::ZERO,
            teleop: None,
            estop: false,
            ticks: 0,
            params,
            world,
            cost,
            crop,
        })
    }

    /// The parameters in force: [`SimParams::footprint`] is in every part.
    pub fn params(&self) -> &SimParams {
        &self.params
    }

    pub fn pose(&self) -> Pose2 {
        self.pose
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

    pub fn world(&self) -> &Grid<i8> {
        &self.world
    }

    /// The crop round the base the controller and the guard last read.
    pub fn crop(&self) -> &Grid<u8> {
        &self.crop
    }

    /// The controller following the goal, for inspection: under MPPI,
    /// `LocalController::Mppi(m)` gives `m.mppi.rollouts()`.
    pub fn controller(&self) -> &LocalController {
        &self.controller
    }

    /// Seconds simulated so far.
    pub fn time_s(&self) -> f64 {
        self.ticks as f64 * self.params.dt_s
    }

    /// Replace the world: an obstacle appears, or goes. The next crop sees it; the kept path is
    /// planned again once the crop blocks it.
    pub fn set_world(&mut self, world: Grid<i8>) {
        self.cost = costmap(&world, &self.params.cost);
        self.world = world;
    }

    /// A new goal, planned at once from where the base stands. A refusal aborts the goal and
    /// says why; whatever was running is preempted either way.
    pub fn set_goal(&mut self, goal: Pose2) -> Result<(), PlanError> {
        self.state = next(self.state, Event::Goal);
        self.goal = Some(goal);
        self.plan_goal(goal)
    }

    /// Give the goal up: the base stops on its next tick.
    pub fn cancel(&mut self) {
        self.state = next(self.state, Event::Cancel);
    }

    /// An operator's twist for the next tick. The operator owns the base while they keep
    /// speaking ([`Holds::teleop_hold_ms`]) and a goal in progress pauses until [`Sim::resume`].
    pub fn teleop(&mut self, cmd: DiffTwist) {
        self.teleop = Some(cmd);
    }

    /// Press or release the emergency stop: pressed, nothing drives.
    pub fn set_estop(&mut self, pressed: bool) {
        self.estop = pressed;
    }

    /// Carry on with a goal an operator paused, on a fresh plan from where the base now stands.
    /// While the operator still owns the base ([`Holds::teleop_hold_ms`] after their last twist,
    /// or the estop pressed) the next tick pauses it again.
    pub fn resume(&mut self) -> Result<(), PlanError> {
        let (NavState::PausedTeleop, Some(goal)) = (self.state, self.goal) else {
            return Ok(());
        };
        self.state = next(self.state, Event::Resume { has_plan: false });
        self.plan_goal(goal)
    }

    /// One control tick: the controller's command while a goal is followed, rest otherwise.
    pub fn step(&mut self) -> Tick {
        self.sense();
        let mut replanned = false;
        let mut control = ControlStep::default();
        let mut aimed = Aimed {
            cmd: DiffTwist::ZERO,
            turn_to: None,
        };
        if let (NavState::Following, Some(goal)) = (self.state, self.goal) {
            let fp = self.params.footprint;
            if self
                .ticks
                .is_multiple_of(u64::from(self.params.replan_every))
                && first_blocked(&self.path, &self.crop, &fp).is_some()
                && let Ok(fresh) = self.planner.plan(&self.cost, self.pose, goal)
                && fresh.len() >= 2
            {
                self.path = fresh;
                self.controller.new_path();
                replanned = true;
            }
            let input = ControlInput {
                pose: self.pose,
                path: &self.path,
                goal_yaw: goal.theta_rad,
                crop: Some(&self.crop),
                movers: &[],
                dt: self.params.dt_s,
                footprint: fp,
            };
            self.controller.prepare(&self.base, &input);
            control = self.controller.step(&self.base, &input);
            aimed = Aimed {
                cmd: control.cmd,
                turn_to: self.controller.turning_to(),
            };
        }
        let mut tick = self.drive(aimed);
        if self.state == NavState::Following && self.controller.done() {
            self.state = next(self.state, Event::Reached);
            tick.state = self.state;
        }
        tick.control = control;
        tick.replanned = replanned;
        tick
    }

    /// One control tick on a twist of the caller's in nav's place (a policy of your own):
    /// guarded, muxed and integrated as the controller's is. The goal's state is left alone.
    pub fn step_with(&mut self, cmd: DiffTwist) -> Tick {
        self.sense();
        self.drive(Aimed { cmd, turn_to: None })
    }

    /// [`Sim::step`] until the goal is no longer being worked on, or `max_s` more seconds have
    /// run; `each` is told every tick. The state it ended in.
    pub fn run(&mut self, max_s: f64, mut each: impl FnMut(&Tick)) -> NavState {
        let ticks = (max_s / self.params.dt_s) as u64;
        for _ in 0..ticks {
            if !self.state.is_active() {
                break;
            }
            each(&self.step());
        }
        self.state
    }

    fn plan_goal(&mut self, goal: Pose2) -> Result<(), PlanError> {
        let planned = match self.planner.plan(&self.cost, self.pose, goal) {
            Ok(path) if path.len() < 2 => Err(PlanError::NoPath),
            planned => planned,
        };
        match planned {
            Ok(path) => {
                self.path = path;
                self.controller.new_path();
                self.state = next(self.state, Event::PlanOk);
                Ok(())
            }
            Err(e) => {
                self.path.clear();
                self.state = next(self.state, Event::PlanFailed(AbortReason::of_plan(e)));
                Err(e)
            }
        }
    }

    /// A fresh crop round the base, on the ticks one is due.
    fn sense(&mut self) {
        if self.ticks.is_multiple_of(u64::from(self.params.crop_every)) {
            self.crop = crop_costmap(
                &self.world,
                self.pose.x_m,
                self.pose.y_m,
                self.params.crop_cells,
                &self.params.cost,
            );
        }
    }

    /// The tick's tail, the same for every source: guard, mux, base model.
    fn drive(&mut self, nav: Aimed) -> Tick {
        let p = &self.params;
        let guarded = |aimed| {
            guard_aimed(
                aimed,
                self.pose,
                Some(&self.crop),
                0,
                &[],
                &self.base,
                &p.guard,
            )
        };
        let (nav_cmd, verdict) = guarded(nav);
        let teleop_cmd = self
            .teleop
            .take()
            .map(|cmd| guarded(Aimed { cmd, turn_to: None }).0);
        if matches!(verdict, Verdict::Stopped(_)) {
            self.controller.note_stopped();
        }
        // Nav speaks on every tick (rest, with no goal), so the wheels never run on a stale twist.
        let now_ns = self.ticks * (p.dt_s * 1e9).round() as u64;
        // When the owner did not speak this tick (an operator between two stick samples) the
        // wheels hold their last twist: guarded again, from where the base now stands.
        let held = Aimed {
            cmd: self.wheels,
            turn_to: None,
        };
        self.wheels = self
            .mux
            .tick(now_ns, teleop_cmd, Some(nav_cmd), self.estop, true)
            .unwrap_or_else(|| guarded(held).0);
        let owner = self.mux.owner();
        if owner.is_operator() {
            self.state = next(self.state, Event::Pause);
        }
        self.pose = self.base.step(self.pose, self.wheels, p.dt_s);
        self.ticks += 1;
        let (x, y, th) = (self.pose.x_m, self.pose.y_m, self.pose.theta_rad);
        Tick {
            t_s: self.time_s(),
            pose: self.pose,
            asked: nav.cmd,
            verdict,
            cmd: self.wheels,
            owner,
            state: self.state,
            control: ControlStep::default(),
            replanned: false,
            contact: p.footprint.first_hit(&self.cost, x, y, th).is_some(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard::StopReason;
    use crate::test_support::pose;

    fn open_floor() -> Sim {
        Sim::new(
            room(6.0, 0.05, &[]),
            pose(0.0, 0.0, 0.0),
            SimParams::default(),
        )
        .unwrap()
    }

    #[test]
    fn a_room_is_centred_seen_floor_with_its_walls_occupied_edges_included() {
        let g = room(8.0, 0.05, &[(1.0, -0.5, 1.2, 0.5)]);
        assert_eq!((g.width, g.height), (160, 160));
        assert_eq!((g.origin_x, g.origin_y), (-4.0, -4.0));
        assert_eq!(g.at_xy(0.0, 0.0), Some(FLOOR_LOGIT));
        assert_eq!(g.at_xy(1.1, 0.0), Some(WALL_LOGIT));
        assert_eq!(g.at_xy(1.1, 0.6), Some(FLOOR_LOGIT));
        let walls = g.data.iter().filter(|&&c| c == WALL_LOGIT).count();
        // Cell centres at 1.025 .. 1.175 (4) by -0.475 .. 0.475 (20).
        assert_eq!(walls, 80);
        assert_eq!(
            room_where(8.0, 0.05, |x, _| x > 3.9).at_xy(3.95, 0.0),
            Some(WALL_LOGIT)
        );
    }

    #[test]
    fn a_goal_on_open_floor_is_reached_within_the_followers_tolerances() {
        let mut sim = open_floor();
        assert_eq!(sim.state(), NavState::Idle);
        let goal = pose(2.0, 1.0, 90.0);
        sim.set_goal(goal).unwrap();
        assert_eq!(sim.state(), NavState::Following);
        let mut contacts = 0;
        let end = sim.run(60.0, |t| contacts += usize::from(t.contact));
        assert_eq!(end, NavState::Succeeded, "at {:?}", sim.pose());
        assert_eq!(contacts, 0);
        let (q, f) = (sim.pose(), sim.params().follow());
        let last = *sim.path().last().unwrap();
        assert!((q.x_m - last.0).hypot(q.y_m - last.1) <= f.xy_tol_m + 0.01);
        assert!((q.x_m - goal.x_m).hypot(q.y_m - goal.y_m) <= 0.25 + f.xy_tol_m + 0.01);
        assert!(crate::wrap(q.theta_rad - goal.theta_rad).abs() <= f.yaw_tol_rad + 1e-6);
        // At rest once there: more ticks move nothing.
        let rest = sim.step();
        assert_eq!(
            (rest.cmd, rest.state),
            (DiffTwist::ZERO, NavState::Succeeded)
        );
    }

    #[test]
    fn a_goal_off_the_grid_or_in_a_wall_is_refused_and_aborts() {
        let mut sim = Sim::new(
            room(6.0, 0.05, &[(1.5, -3.0, 1.6, 3.0)]),
            pose(0.0, 0.0, 0.0),
            SimParams::default(),
        )
        .unwrap();
        assert_eq!(
            sim.set_goal(pose(9.0, 0.0, 0.0)),
            Err(PlanError::GoalOffGrid)
        );
        assert_eq!(sim.state(), NavState::Aborted(AbortReason::OffGrid));
        // A wall across the whole room: nothing behind it can be reached.
        assert_eq!(sim.set_goal(pose(2.5, 0.0, 0.0)), Err(PlanError::NoPath));
        assert_eq!(sim.state(), NavState::Aborted(AbortReason::NoPath));
        assert!(sim.path().is_empty());
        let t = sim.step();
        assert_eq!((t.cmd, t.pose), (DiffTwist::ZERO, pose(0.0, 0.0, 0.0)));
    }

    /// A twist of the caller's own goes through the guard like any other: driven at a wall, the
    /// base is stopped short of it and never touches.
    #[test]
    fn a_callers_twist_at_a_wall_is_stopped_by_the_guard_before_contact() {
        let mut sim = Sim::new(
            room(6.0, 0.05, &[(1.5, -3.0, 1.6, 3.0)]),
            pose(0.0, 0.0, 0.0),
            SimParams::default(),
        )
        .unwrap();
        let ahead = DiffTwist { v: 0.3, w: 0.0 };
        let mut stops = 0;
        for _ in 0..400 {
            let t = sim.step_with(ahead);
            assert!(!t.contact, "touched the wall at {:?}", t.pose);
            stops += usize::from(t.verdict == Verdict::Stopped(StopReason::Collision));
        }
        assert!(stops > 0, "the guard never stopped it");
        let r = sim.params().footprint.circumscribed_m();
        assert!(sim.pose().x_m > 0.5, "it drove: {:?}", sim.pose());
        assert!(
            sim.pose().x_m + r < 1.5,
            "short of the wall: {:?}",
            sim.pose()
        );
    }

    /// The wheels hold an operator's twist between two stick samples, and the guard judges it
    /// on each of those ticks too: a stick held at a wall and sampled only every 2 s (0.6 m of
    /// travel, far past what the guard swept when the sample arrived) still stops short.
    #[test]
    fn an_operators_held_twist_is_guarded_on_the_ticks_between_samples() {
        let params = SimParams {
            holds: Holds {
                teleop_hold_ms: 2000,
                ..Holds::default()
            },
            ..SimParams::default()
        };
        let world = room(6.0, 0.05, &[(1.5, -3.0, 1.6, 3.0)]);
        let mut sim = Sim::new(world, pose(0.0, 0.0, 0.0), params).unwrap();
        let mut held = 0;
        for n in 0..800 {
            if n % 40 == 0 {
                sim.teleop(DiffTwist { v: 0.3, w: 0.0 });
            }
            let t = sim.step();
            assert!(!t.contact, "touched the wall at {:?}", t.pose);
            held += usize::from(n % 40 != 0 && t.owner == Owner::Teleop && t.cmd.v > 0.0);
        }
        assert!(
            held > 50,
            "the wheels held the stick between samples: {held}"
        );
        let r = sim.params().footprint.circumscribed_m();
        assert!(sim.pose().x_m > 0.5, "it drove: {:?}", sim.pose());
        assert!(
            sim.pose().x_m + r < 1.5,
            "short of the wall: {:?}",
            sim.pose()
        );
    }

    #[test]
    fn the_estop_holds_the_base_and_an_operator_pauses_the_goal_until_resumed() {
        let mut sim = open_floor();
        sim.set_goal(pose(2.0, 0.0, 0.0)).unwrap();
        for _ in 0..40 {
            sim.step();
        }
        assert!(sim.pose().x_m > 0.1, "under way: {:?}", sim.pose());
        sim.set_estop(true);
        let t = sim.step();
        assert_eq!((t.owner, t.cmd), (Owner::Estop, DiffTwist::ZERO));
        assert_eq!(t.state, NavState::PausedTeleop);
        let held = sim.pose();
        for _ in 0..20 {
            assert_eq!(sim.step().pose, held);
        }
        // Released, the goal stays paused: only an explicit resume drives again.
        sim.set_estop(false);
        for _ in 0..20 {
            assert_eq!(sim.step().pose, held);
        }
        // The operator's stick drives meanwhile, guarded.
        sim.teleop(DiffTwist { v: -0.1, w: 0.0 });
        sim.step();
        sim.teleop(DiffTwist { v: -0.1, w: 0.0 });
        let t = sim.step();
        assert_eq!((t.owner, t.verdict), (Owner::Teleop, Verdict::Admit));
        assert!(sim.pose().x_m < held.x_m);
        // Resumed while the operator still holds the base, the goal pauses again...
        sim.resume().unwrap();
        assert_eq!(sim.step().state, NavState::PausedTeleop);
        // ...and carries on once their hold has run out.
        for _ in 0..12 {
            sim.step();
        }
        sim.resume().unwrap();
        assert_eq!(sim.run(60.0, |_| {}), NavState::Succeeded);
    }

    #[test]
    fn a_cancel_stops_the_base_and_a_bad_parameter_set_is_refused() {
        let mut sim = open_floor();
        sim.set_goal(pose(2.0, 0.0, 0.0)).unwrap();
        for _ in 0..40 {
            sim.step();
        }
        sim.cancel();
        assert_eq!(sim.state(), NavState::Canceled);
        let t = sim.step();
        assert_eq!(t.cmd, DiffTwist::ZERO);
        assert_eq!(sim.step().pose, t.pose);
        let bad = SimParams {
            dt_s: 0.0,
            ..SimParams::default()
        };
        assert!(Sim::new(room(2.0, 0.05, &[]), Pose2::default(), bad).is_err());
    }

    /// One outline everywhere: the costmap's ring, the planner's check and the guard's sweep.
    #[test]
    fn the_footprint_is_written_into_every_part() {
        let fp = Footprint::Circle { radius_m: 0.2 };
        let params = SimParams {
            footprint: fp,
            ..SimParams::default()
        };
        let sim = Sim::new(room(2.0, 0.05, &[]), Pose2::default(), params).unwrap();
        let p = sim.params();
        assert_eq!(
            (p.cost.footprint, p.plan.footprint, p.guard.footprint),
            (fp, fp, fp)
        );
    }
}
