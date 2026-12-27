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
//! Every twist that moves the base goes through [`guard_zoned`] on every tick it is held: the
//! controller's, the operator's ([`Sim::teleop`]) and a caller's own ([`Sim::step_with`]) alike.
//!
//! Deterministic: the same world, parameters and calls give the same poses on any machine,
//! except under MPPI with a finite [`MppiParams::budget`](crate::mppi::MppiParams::budget),
//! which reads the clock.

use crate::check::non_negative;
use crate::controller::{ControlInput, ControlStep, Controller, ControllerSpec, LocalController};
use crate::costmap::{Circle, CostParams, costmap, crop_costmap, paint_keepouts};
use crate::explore::unknown_m;
use crate::follow::{Base, DiffDriveBase, DiffTwist, FollowParams, Limits};
use crate::footprint::Footprint;
use crate::guard::{Aimed, Areas, GuardParams, Verdict, guard_zoned};
use crate::mapping::RangeScan;
use crate::mppi::XorShift;
use crate::mux::{Holds, Mux, Owner};
use crate::navigator::{
    BlockedReport, Navigator, NavigatorParams, Planned, ResolveError, View, clear_around,
};
use crate::planner::{
    Leg, PlanError, PlanOpts, Planner, TurningAStar, first_blocked, legs_blocked, legs_of, path_of,
    round_corners,
};
use crate::state::{AbortReason, Choice, Event, NavState, next};
use crate::zones::SpeedZones;
use crate::{Grid, Pose2};

/// `(x0, y0, x1, y1)`, metres.
pub type Rect = (f64, f64, f64, f64);

/// What the synthetic worlds write: floor seen free, and an occupied cell.
pub const FLOOR_LOGIT: i8 = -10;
pub const WALL_LOGIT: i8 = 54;

/// How far off a bend its points on the path may leave it, m.
const LEG_POINTS_OFF_M: f64 = 0.005;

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

/// A seeded generator for sensor and odometry noise. Its own state: no draw here moves MPPI's.
#[derive(Clone, Debug)]
pub struct Noise(XorShift);

impl Noise {
    pub fn new(seed: u64) -> Self {
        Self(XorShift::new(seed))
    }

    /// Uniform on `(0, 1]`.
    pub fn uniform(&mut self) -> f64 {
        self.0.uniform()
    }

    /// A standard normal.
    pub fn gauss(&mut self) -> f64 {
        self.0.gauss2().0
    }
}

/// A planar range sensor at the base's centre: `rays` evenly over `fov_rad`, centred on the
/// heading. A single ray looks along the heading.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct RangeSensor {
    pub rays: u32,
    /// The field of view, rad; a full turn has no seam ray twice.
    pub fov_rad: f64,
    /// Past this nothing returns, m.
    pub max_range_m: f64,
    /// Standard deviation of each range, m.
    pub noise_m: f64,
    /// Share of rays that return nothing.
    pub dropout: f64,
    /// Seeds the sensor's own noise.
    pub seed: u64,
}

impl Default for RangeSensor {
    fn default() -> Self {
        Self {
            rays: 180,
            fov_rad: std::f64::consts::TAU,
            max_range_m: 6.0,
            noise_m: 0.01,
            dropout: 0.0,
            seed: 1,
        }
    }
}

impl RangeSensor {
    /// Refuse a sensor that cannot scan.
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=100_000).contains(&self.rays) {
            return Err(format!("rays {} must be in 1..=100000", self.rays));
        }
        if !(self.fov_rad > 0.0 && self.fov_rad <= std::f64::consts::TAU) {
            return Err(format!("fov_rad {} must be in (0, 2 pi]", self.fov_rad));
        }
        if !(self.max_range_m.is_finite() && self.max_range_m > 0.0 && self.max_range_m <= 1e4) {
            return Err(format!(
                "max_range_m {} must be finite, > 0 and at most 1e4",
                self.max_range_m
            ));
        }
        non_negative(&[("noise_m", self.noise_m)])?;
        if !(0.0..=1.0).contains(&self.dropout) {
            return Err(format!("dropout {} must be in 0..=1", self.dropout));
        }
        Ok(())
    }

    /// Rays from `pose` over `world`: a ray ends in the first occupied cell
    /// ([`is_occupied`](crate::cells::is_occupied)), at a point inside it, or leaves the grid
    /// with no return. `noise` is advanced by the draws made: none with no noise and no dropout.
    pub fn scan(&self, world: &Grid<i8>, pose: Pose2, noise: &mut Noise) -> RangeScan {
        use std::f64::consts::TAU;
        let n = self.rays.max(1) as usize;
        let (angle_min_rad, angle_step_rad) = if n == 1 {
            (0.0, self.fov_rad)
        } else if self.fov_rad >= TAU {
            (-std::f64::consts::PI, TAU / n as f64)
        } else {
            (-self.fov_rad / 2.0, self.fov_rad / (n - 1) as f64)
        };
        let step = world.res / 4.0;
        let ranges_m = (0..n)
            .map(|i| {
                if self.dropout > 0.0 && noise.uniform() <= self.dropout {
                    return f64::INFINITY;
                }
                let (s, c) = (pose.theta_rad + angle_min_rad + i as f64 * angle_step_rad).sin_cos();
                let mut k = 1.0;
                loop {
                    let d = k * step;
                    if d >= self.max_range_m {
                        return f64::INFINITY;
                    }
                    match world.at_xy(pose.x_m + d * c, pose.y_m + d * s) {
                        None => return f64::INFINITY,
                        Some(v) if crate::cells::is_occupied(v) => {
                            return if self.noise_m > 0.0 {
                                (d + self.noise_m * noise.gauss()).max(0.0)
                            } else {
                                d
                            };
                        }
                        Some(_) => k += 1.0,
                    }
                }
            })
            .collect();
        RangeScan {
            angle_min_rad,
            angle_step_rad,
            ranges_m,
            max_range_m: self.max_range_m,
        }
    }
}

/// The largest slip gain: the odometry reads at most twice what the wheels did.
const MAX_SLIP_GAIN: f64 = 1.0;
/// The largest odometry noise, m/s or rad/s.
const MAX_SLIP_NOISE: f64 = 1.0;

/// How the odometry misreads the wheels. All zero by default: no slip.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct Slip {
    /// The odometry reads `v * (1 + v_gain)`.
    pub v_gain: f64,
    /// The odometry reads `w * (1 + w_gain)`.
    pub w_gain: f64,
    /// Standard deviation added to the `v` it reads, m/s.
    pub v_noise: f64,
    /// The same for `w`, rad/s.
    pub w_noise: f64,
    /// Seeds the odometry's own noise.
    pub seed: u64,
}

impl Default for Slip {
    fn default() -> Self {
        Self {
            v_gain: 0.0,
            w_gain: 0.0,
            v_noise: 0.0,
            w_noise: 0.0,
            seed: 2,
        }
    }
}

impl Slip {
    /// Refuse a slip the odometry cannot integrate: a gain outside (-1, 1] or a noise outside
    /// 0..=1. Past those the believed pose runs off any map within a tick, and every grid index
    /// taken from it overflows.
    pub fn validate(&self) -> Result<(), String> {
        for (name, g) in [("v_gain", self.v_gain), ("w_gain", self.w_gain)] {
            if !(g > -1.0 && g <= MAX_SLIP_GAIN) {
                return Err(format!(
                    "{name} {g} must be finite, > -1 and <= {MAX_SLIP_GAIN}"
                ));
            }
        }
        for (name, n) in [("v_noise", self.v_noise), ("w_noise", self.w_noise)] {
            if !(0.0..=MAX_SLIP_NOISE).contains(&n) {
                return Err(format!(
                    "{name} {n} must be finite and in 0..={MAX_SLIP_NOISE}"
                ));
            }
        }
        Ok(())
    }

    /// The twist the odometry reads for `t`, drawing noise only where its sigma is not zero
    /// and only for a twist that is not zero.
    fn read(&self, t: DiffTwist, noise: &mut Noise) -> DiffTwist {
        let mut v = t.v * (1.0 + self.v_gain);
        let mut w = t.w * (1.0 + self.w_gain);
        if !t.is_zero() {
            if self.v_noise != 0.0 {
                v += self.v_noise * noise.gauss();
            }
            if self.w_noise != 0.0 {
                w += self.w_noise * noise.gauss();
            }
        }
        DiffTwist { v, w }
    }
}

/// What a [`Sim`] runs with. The default rates: control at 20 Hz, a crop every second tick, the
/// kept path checked once a second.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct SimParams {
    /// The control period, s.
    pub dt_s: f64,
    /// Control ticks between two crops of the world round the base. The guard stops the base on
    /// a crop older than `guard.max_costmap_age_ms`.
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
    /// `Some`: the loop runs through a [`Navigator`] with these parameters, which confirms
    /// blocks, replans, reroutes out of guard holds and asks or aborts when recovery runs out.
    /// `None`: the plain loop, which replans a blocked path every `replan_every` ticks and
    /// otherwise stands against what blocks it.
    pub navigator: Option<NavigatorParams>,
    /// The range sensor [`Sim::scan`] reads.
    pub sensor: RangeSensor,
    /// How the odometry ([`Sim::odom`]) misreads the wheels.
    pub slip: Slip,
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
            navigator: None,
            sensor: RangeSensor::default(),
            slip: Slip::default(),
        }
    }
}

impl SimParams {
    /// The follower's parameters, whichever controller drives.
    pub fn follow(&self) -> FollowParams {
        match self.controller {
            ControllerSpec::Rpp(follow)
            | ControllerSpec::Mppi { follow, .. }
            | ControllerSpec::Curves { follow, .. }
            | ControllerSpec::Legs(follow) => follow,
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
        self.limits.validate()?;
        self.follow().validate()?;
        let one = self.with_one_footprint();
        one.cost.validate()?;
        one.plan.validate()?;
        one.guard.validate()?;
        if let ControllerSpec::Mppi { mppi, .. } = self.controller {
            mppi.validate()?;
        }
        if let ControllerSpec::Curves { curve, .. } = self.controller {
            curve.validate()?;
        }
        if let Some(nav) = self.navigator {
            nav.validate()?;
        }
        self.sensor.validate()?;
        self.slip.validate()?;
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
    /// The world's costmap: what contact is judged by, and with no keep-out what the planner
    /// plans on.
    cost: Grid<u8>,
    /// Discs the stack keeps out of ([`Sim::set_keepouts`]).
    keepouts: Vec<Circle>,
    /// With keep-outs: the world with them painted in as walls, and its costmap. The planner and
    /// the crop read these in place of the world's.
    walled: Option<(Grid<i8>, Grid<u8>)>,
    crop: Grid<u8>,
    planner: TurningAStar,
    controller: LocalController,
    mux: Mux,
    state: NavState,
    goal: Option<Pose2>,
    path: Vec<(f64, f64)>,
    /// `path` as legs, for a controller that follows them.
    legs: Vec<Leg>,
    pose: Pose2,
    /// The twist the base is holding.
    wheels: DiffTwist,
    teleop: Option<DiffTwist>,
    estop: bool,
    ticks: u64,
    speed_zones: SpeedZones,
    /// The navigator, in navigator mode ([`SimParams::navigator`]).
    nav: Option<Navigator>,
    /// Grows with every crop taken.
    crop_seq: u64,
    /// The tick the crop was taken on: the guard reads its age from it.
    crop_tick: u64,
    /// The navigator's path revision before the goal's first plan.
    goal_rev0: u64,
    /// The world as it is, and its costmap, when the world set is only what was mapped.
    truth: Option<(Grid<i8>, Grid<u8>)>,
    /// Dead reckoning, and how it misreads the wheels.
    odom: Pose2,
    slip: Slip,
    slip_noise: Noise,
    sensor_noise: Noise,
    /// `map <- odom`: the stack believes it stands at `correction.compose(odom)`.
    correction: Option<Pose2>,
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
        let nav = match params.navigator {
            Some(np) => Some(Navigator::new(
                np,
                params.footprint,
                LocalController::new(params.controller),
            )?),
            None => None,
        };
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
            legs: Vec::new(),
            pose: start,
            wheels: DiffTwist::ZERO,
            teleop: None,
            estop: false,
            ticks: 0,
            speed_zones: SpeedZones::default(),
            nav,
            crop_seq: 0,
            crop_tick: 0,
            goal_rev0: 0,
            truth: None,
            odom: start,
            slip: params.slip,
            slip_noise: Noise::new(params.slip.seed),
            sensor_noise: Noise::new(params.sensor.seed),
            correction: None,
            params,
            world,
            cost,
            keepouts: Vec::new(),
            walled: None,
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
        match &self.nav {
            Some(nav) => nav.path(),
            None => &self.path,
        }
    }

    /// The world as set, without the keep-outs ([`Sim::set_keepouts`]).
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
        match &self.nav {
            Some(nav) => nav.controller(),
            None => &self.controller,
        }
    }

    /// The navigator, in navigator mode ([`SimParams::navigator`]).
    pub fn navigator(&self) -> Option<&Navigator> {
        self.nav.as_ref()
    }

    /// The navigator's report while the goal is [`NavState::Blocked`].
    pub fn report(&self) -> Option<&BlockedReport> {
        self.nav.as_ref().and_then(Navigator::report)
    }

    /// Answer the navigator's report `seq` ([`Navigator::resolve`]); [`ResolveError::NotBlocked`]
    /// without a navigator.
    pub fn resolve(&mut self, seq: u64, choice: Choice) -> Result<(), ResolveError> {
        let now = self.now_ns();
        let Some(nav) = self.nav.as_mut() else {
            return Err(ResolveError::NotBlocked);
        };
        let out = nav.resolve(seq, choice, now);
        self.state = nav.state();
        out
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
        self.walled = walled(&self.world, &self.keepouts, &self.params.cost);
    }

    /// Discs the stack keeps out of, from the next tick on: the planner and the crop round the
    /// base read them as walls ([`paint_keepouts`]), painted in after the clearing a plan request
    /// asks for ([`PlanRequest::clear_around_m`](crate::navigator::PlanRequest::clear_around_m)),
    /// so no clearing lifts one, and the guard reads them as keep-outs. They are rules, not
    /// things: the sensor and [`Tick::contact`] read the world without them. Empty: none.
    ///
    /// A disc that is not [`Circle::is_valid`] is refused and the set before is kept: the guard
    /// would stop every command, teleop included.
    pub fn set_keepouts(&mut self, keepouts: &[Circle]) -> Result<(), String> {
        if let Some(c) = keepouts.iter().find(|c| !c.is_valid()) {
            return Err(format!(
                "keep-out {c:?}: the centre and radius must be finite and the radius > 0"
            ));
        }
        self.keepouts = keepouts.to_vec();
        self.walled = walled(&self.world, &self.keepouts, &self.params.cost);
        Ok(())
    }

    /// The world as it is, when [`Sim::set_world`] holds only what was mapped. The sensor and
    /// [`Tick::contact`] read it. Unset: the world itself.
    pub fn set_truth(&mut self, truth: Grid<i8>) {
        let cost = costmap(&truth, &self.params.cost);
        self.truth = Some((truth, cost));
    }

    /// One reading of [`SimParams::sensor`] from where the base truly stands.
    pub fn scan(&mut self) -> RangeScan {
        let world = self.truth.as_ref().map_or(&self.world, |t| &t.0);
        self.params
            .sensor
            .scan(world, self.pose, &mut self.sensor_noise)
    }

    /// The dead-reckoned pose: the start pose, stepped by the twists the odometry read.
    pub fn odom(&self) -> Pose2 {
        self.odom
    }

    /// Change the slip from the next tick on; its noise starts again from its seed.
    pub fn set_slip(&mut self, slip: Slip) {
        self.slip = slip;
        self.slip_noise = Noise::new(slip.seed);
    }

    /// `Some(c)`: the stack believes it stands at `c.compose(odom())` (the crop's centre, the
    /// plan's start, the controller and the guard all read it). The base still moves by the base
    /// model from where it truly stands. `None` (the default): the stack reads the true pose.
    ///
    /// The guard then keeps the base off what the stack believes is there; where the belief is
    /// wrong the base can touch a true wall, which [`Tick::contact`] (read on the truth) shows.
    pub fn set_correction(&mut self, correction: Option<Pose2>) {
        self.correction = correction;
    }

    /// The pose the stack believes: the true pose with no correction set.
    pub fn believed(&self) -> Pose2 {
        match self.correction {
            None => self.pose,
            Some(c) => c.compose(self.odom),
        }
    }

    /// Top speeds by area, applied by the guard to every command from the next tick on: the
    /// controller's, the operator's and a held one. Empty, nothing is limited.
    pub fn set_speed_zones(&mut self, zones: SpeedZones) {
        self.speed_zones = zones;
    }

    /// The speed zones in force.
    pub fn speed_zones(&self) -> &SpeedZones {
        &self.speed_zones
    }

    /// A new goal, planned at once from where the base stands. A refusal aborts the goal and
    /// says why; whatever was running is preempted either way.
    ///
    /// With a navigator a refusal the navigator recovers from (a speck on the start, the goal or
    /// the way) is `Ok`: the goal stays in planning and the navigator asks again.
    pub fn set_goal(&mut self, goal: Pose2) -> Result<(), PlanError> {
        let now = self.now_ns();
        if let Some(nav) = self.nav.as_mut() {
            self.goal = Some(goal);
            nav.set_goal(goal, now);
            self.goal_rev0 = nav.path_revision();
            return self.serve_settled(now);
        }
        self.state = next(self.state, Event::Goal);
        self.goal = Some(goal);
        self.plan_goal(goal)
    }

    /// Give the goal up: the base stops on its next tick.
    pub fn cancel(&mut self) {
        if let Some(nav) = self.nav.as_mut() {
            nav.cancel();
            self.state = nav.state();
            return;
        }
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
        let now = self.now_ns();
        if let Some(nav) = self.nav.as_mut() {
            nav.resume(now);
            return self.serve_settled(now);
        }
        self.state = next(self.state, Event::Resume { has_plan: false });
        self.plan_goal(goal)
    }

    /// One control tick: the controller's command while a goal is followed, rest otherwise.
    pub fn step(&mut self) -> Tick {
        if self.nav.is_some() {
            return self.step_navigated();
        }
        self.sense();
        let mut replanned = false;
        let mut control = ControlStep::default();
        let mut aimed = Aimed {
            cmd: DiffTwist::ZERO,
            turn_to: None,
        };
        if let (NavState::Following, Some(goal)) = (self.state, self.goal) {
            let fp = self.params.footprint;
            let blocked = |crop| match self.legs.is_empty() {
                true => first_blocked(&self.path, crop, &fp),
                false => legs_blocked(&self.legs, crop, None, &fp),
            };
            if self
                .ticks
                .is_multiple_of(u64::from(self.params.replan_every))
                && blocked(&self.crop).is_some()
                && let Ok(fresh) = self.planner.plan(
                    self.walled.as_ref().map_or(&self.cost, |w| &w.1),
                    self.believed(),
                    goal,
                )
                && fresh.len() >= 2
            {
                (self.path, self.legs) = self.rounded(fresh, goal.theta_rad);
                self.controller.new_path();
                replanned = true;
            }
            let input = ControlInput {
                pose: self.believed(),
                path: &self.path,
                legs: &self.legs,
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
        let stepped = self.state == NavState::Following && self.goal.is_some();
        let mut tick = self.drive(aimed, true, stepped);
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
        let plain = self.nav.is_none();
        let tick = self.drive(Aimed { cmd, turn_to: None }, plain, true);
        if let Some(nav) = self.nav.as_mut()
            && tick.owner.is_operator()
        {
            nav.pause();
            self.state = nav.state();
            return Tick {
                state: self.state,
                ..tick
            };
        }
        tick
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

    /// `path` from where the base stands as legs with its corners rounded, and their points; as it
    /// is, without legs, for a controller that follows the points.
    fn rounded(&self, path: Vec<(f64, f64)>, goal_yaw: f64) -> (Vec<(f64, f64)>, Vec<Leg>) {
        if !self.controller.follows_legs() {
            return (path, Vec::new());
        }
        let cost = self.walled.as_ref().map_or(&self.cost, |w| &w.1);
        let legs = legs_of(&path, self.believed().theta_rad, goal_yaw);
        let legs = round_corners(&legs, cost, None, &self.params.footprint);
        match legs.is_empty() {
            true => (path, legs),
            false => (path_of(&legs, LEG_POINTS_OFF_M), legs),
        }
    }

    fn plan_goal(&mut self, goal: Pose2) -> Result<(), PlanError> {
        let cost = self.walled.as_ref().map_or(&self.cost, |w| &w.1);
        let planned = match self.planner.plan(cost, self.believed(), goal) {
            Ok(path) if path.len() < 2 => Err(PlanError::NoPath),
            planned => planned,
        };
        match planned {
            Ok(path) => {
                (self.path, self.legs) = self.rounded(path, goal.theta_rad);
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

    /// One tick in navigator mode, the host's order: serve the plan request, the navigator's
    /// proposal, one guard pass, the verdict back, an operator's take-over.
    fn step_navigated(&mut self) -> Tick {
        self.sense();
        let now = self.now_ns();
        let rev0 = self.nav.as_ref().map_or(0, Navigator::path_revision);
        self.serve(now);
        let pose = self.believed();
        let nav = self.nav.as_mut().expect("navigator mode");
        let view = View {
            now_ns: now,
            pose,
            crop: Some(&self.crop),
            crop_seq: self.crop_seq,
            points: None,
            movers: &[],
            dt: self.params.dt_s,
        };
        let proposal = nav.tick(&self.base, &view);
        let mut tick = self.drive(proposal.aimed, false, true);
        let nav = self.nav.as_mut().expect("navigator mode");
        nav.judged(tick.verdict, now);
        if tick.owner.is_operator() {
            nav.pause();
        }
        self.state = nav.state();
        let rev = nav.path_revision();
        tick.state = self.state;
        tick.control = proposal.control;
        tick.replanned = rev > rev0 && rev > self.goal_rev0 + 1;
        tick
    }

    /// Serve the navigator's plan request, if one is due; the planner's refusal, if it refused.
    fn serve(&mut self, now: u64) -> Option<PlanError> {
        let start = self.believed();
        let nav = self.nav.as_mut()?;
        let req = nav.plan_request(now)?;
        let planned = match req.clear_around_m {
            None => self.planner.plan(
                self.walled.as_ref().map_or(&self.cost, |w| &w.1),
                start,
                req.goal,
            ),
            Some(r) => {
                // The keep-outs go in after the clearing: a zone is not a speck.
                let mut cleared = clear_around(&self.world, start.x_m, start.y_m, r);
                paint_keepouts(&mut cleared, &self.keepouts, WALL_LOGIT);
                let cost = costmap(&cleared, &self.params.cost);
                self.planner.plan(&cost, start, req.goal)
            }
        };
        let err = planned.as_ref().err().copied();
        let result = planned.map(|path| {
            let (path, legs) = self.rounded(path, req.goal.theta_rad);
            Planned {
                outline: None,
                unknown_m: unknown_m(&self.world, &path),
                legs,
                path,
            }
        });
        let nav = self.nav.as_mut()?;
        let view = View {
            now_ns: now,
            pose: start,
            crop: Some(&self.crop),
            crop_seq: self.crop_seq,
            points: None,
            movers: &[],
            dt: self.params.dt_s,
        };
        nav.plan_result(req.seq, result, &view);
        err
    }

    /// [`Sim::serve`] on a goal just set or resumed: `Err` only when it aborted the goal.
    fn serve_settled(&mut self, now: u64) -> Result<(), PlanError> {
        let err = self.serve(now);
        let state = self.nav.as_ref().map_or(self.state, Navigator::state);
        self.state = state;
        match (state, err) {
            (NavState::Aborted(_), Some(e)) => Err(e),
            (NavState::Aborted(_), None) => Err(PlanError::NoPath),
            _ => Ok(()),
        }
    }

    /// Nanoseconds since the sim started, on the tick about to run.
    fn now_ns(&self) -> u64 {
        self.ticks * (self.params.dt_s * 1e9).round() as u64
    }

    /// A fresh crop round the base, on the ticks one is due.
    fn sense(&mut self) {
        if self.ticks.is_multiple_of(u64::from(self.params.crop_every)) {
            self.crop_seq += 1;
            self.crop_tick = self.ticks;
            let at = self.believed();
            self.crop = crop_costmap(
                self.walled.as_ref().map_or(&self.world, |w| &w.0),
                at.x_m,
                at.y_m,
                self.params.crop_cells,
                &self.params.cost,
            );
        }
    }

    /// The tick's tail, the same for every source: guard, mux, base model. `plain`: the loop
    /// without a navigator, which tells the controller of a stop and pauses the goal itself.
    /// `stepped`: the controller made the twist it is given.
    fn drive(&mut self, nav: Aimed, plain: bool, stepped: bool) -> Tick {
        let p = &self.params;
        let areas = Areas {
            keepouts: &self.keepouts,
            speed: Some(&self.speed_zones),
            points: None,
        };
        let at = self.believed();
        let age_ms = ((self.ticks - self.crop_tick) as f64 * p.dt_s * 1e3).round() as u64;
        let guarded = |aimed| {
            guard_zoned(
                aimed,
                at,
                Some(&self.crop),
                age_ms,
                areas,
                &self.base,
                &p.guard,
            )
        };
        let (nav_cmd, verdict) = guarded(nav);
        let teleop_cmd = self
            .teleop
            .take()
            .map(|cmd| guarded(Aimed { cmd, turn_to: None }).0);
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
        let operated = plain && owner.is_operator();
        if operated {
            self.state = next(self.state, Event::Pause);
        }
        // The controller's twist did not run: it was not stepped, the guard stopped it, or an
        // operator's ran. The next step starts from standstill.
        if plain && (!stepped || operated || matches!(verdict, Verdict::Stopped(_))) {
            self.controller.note_stopped();
        }
        self.pose = self.base.step(self.pose, self.wheels, p.dt_s);
        let read = self.slip.read(self.wheels, &mut self.slip_noise);
        self.odom = self.base.step(self.odom, read, p.dt_s);
        self.ticks += 1;
        let (x, y, th) = (self.pose.x_m, self.pose.y_m, self.pose.theta_rad);
        let truth = self.truth.as_ref().map_or(&self.cost, |t| &t.1);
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
            contact: p.footprint.first_hit(truth, x, y, th).is_some(),
        }
    }
}

/// `world` with `keepouts` painted in as walls, and its costmap; `None` without keep-outs.
fn walled(
    world: &Grid<i8>,
    keepouts: &[Circle],
    cost: &CostParams,
) -> Option<(Grid<i8>, Grid<u8>)> {
    if keepouts.is_empty() {
        return None;
    }
    let mut w = world.clone();
    paint_keepouts(&mut w, keepouts, WALL_LOGIT);
    let c = costmap(&w, cost);
    Some((w, c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::follow_curve::CurveFollowParams;
    use crate::guard::StopReason;
    use crate::planner::path_length;
    use crate::test_support::pose;
    use crate::wrap;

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

    /// With legs the path is their points, rounded corners and all: a metre driven on the legs is a
    /// metre of it, with a navigator and without.
    #[test]
    fn the_path_of_a_leg_follower_is_its_legs_points() {
        let world = room(8.0, 0.05, &[(0.6, -1.5, 3.0, 0.8)]);
        for navigated in [false, true] {
            let params = SimParams {
                controller: ControllerSpec::Curves {
                    follow: FollowParams::default(),
                    curve: CurveFollowParams::default(),
                },
                navigator: navigated.then(NavigatorParams::default),
                ..SimParams::default()
            };
            let mut sim = Sim::new(world.clone(), pose(0.0, 0.0, 90.0), params).unwrap();
            sim.set_goal(pose(2.0, 1.6, 0.0)).unwrap();
            let sharpest = |path: &[(f64, f64)]| {
                let turn = |w: &[(f64, f64)]| {
                    let yaw = |a: (f64, f64), b: (f64, f64)| (b.1 - a.1).atan2(b.0 - a.0);
                    wrap(yaw(w[1], w[2]) - yaw(w[0], w[1])).abs()
                };
                path.windows(3).map(turn).fold(0.0, f64::max)
            };
            assert!(sharpest(sim.path()) < 0.6, "{:?}", sim.path());
            if !navigated {
                let metres: f64 = sim.legs.iter().map(Leg::metres).sum();
                assert!((path_length(sim.path()) - metres).abs() < 0.02);
            }
        }
    }

    /// Up to speed towards (2, 0), held by the estop, released, resumed: the first three ticks
    /// stay within what the acceleration limit allows from rest.
    fn resumed_after_the_estop(mut sim: Sim) {
        sim.set_goal(pose(2.0, 0.0, 0.0)).unwrap();
        for _ in 0..40 {
            sim.step();
        }
        sim.set_estop(true);
        sim.step();
        assert_eq!(sim.state(), NavState::PausedTeleop);
        sim.set_estop(false);
        for _ in 0..12 {
            sim.step();
        }
        sim.resume().unwrap();
        assert_eq!(sim.state(), NavState::Following);
        let dv = sim.params.limits.a_lin * sim.params.dt_s;
        for n in 1..=3 {
            let asked = sim.step().asked.v;
            let navigated = sim.nav.is_some();
            assert!(
                asked <= dv * f64::from(n) + 1e-9,
                "navigated {navigated}, tick {n}: {asked}"
            );
        }
    }

    #[test]
    fn after_the_estop_a_resumed_goal_starts_from_rest() {
        resumed_after_the_estop(open_floor());
        let navigated = SimParams {
            navigator: Some(NavigatorParams::default()),
            ..SimParams::default()
        };
        resumed_after_the_estop(
            Sim::new(room(6.0, 0.05, &[]), pose(0.0, 0.0, 0.0), navigated).unwrap(),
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

    /// The guard reads the crop's age: crops further apart than its limit stop the base on the
    /// first tick the crop is older than that.
    #[test]
    fn a_crop_older_than_the_guard_allows_stops_the_base() {
        let params = SimParams {
            crop_every: 40,
            ..SimParams::default()
        };
        let tick_ms = params.dt_s * 1e3;
        let limit_ms = params.guard.max_costmap_age_ms as f64;
        assert!(f64::from(params.crop_every) * tick_ms > limit_ms);
        // The crop is taken on tick 0; tick `n` reads it `n` ticks old.
        let last_fresh = (limit_ms / tick_ms).floor() as usize;
        let mut sim = Sim::new(room(6.0, 0.05, &[]), pose(0.0, 0.0, 0.0), params).unwrap();
        sim.set_goal(pose(2.0, 0.0, 0.0)).unwrap();
        for n in 0..=last_fresh {
            let t = sim.step();
            assert_ne!(
                t.verdict,
                Verdict::Stopped(StopReason::StaleCostmap),
                "tick {n}"
            );
        }
        assert_eq!(
            sim.step().verdict,
            Verdict::Stopped(StopReason::StaleCostmap)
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

    /// One bad set per rule of the limits', the follower's and the planner's checks: each is
    /// refused on its own and as part of a loop's parameters.
    #[test]
    fn params_refuse_what_the_loop_cannot_run() {
        assert_eq!(Limits::default().validate(), Ok(()));
        assert_eq!(FollowParams::default().validate(), Ok(()));
        assert_eq!(PlanOpts::default().validate(), Ok(()));
        let l = Limits::default();
        let f = FollowParams::default();
        let o = PlanOpts::default();
        let limits = [
            Limits { a_lin: -0.8, ..l },
            Limits { v_max: 0.0, ..l },
            Limits {
                a_ang: f64::INFINITY,
                ..l
            },
        ];
        let follow = [
            FollowParams {
                v_min: f64::NAN,
                ..f
            },
            FollowParams {
                approach_dist_m: -0.1,
                ..f
            },
            FollowParams { k_rot: 0.0, ..f },
            FollowParams {
                lookahead_min_m: 0.0,
                ..f
            },
            FollowParams {
                lookahead_min_m: 1.0,
                ..f
            },
            FollowParams {
                lookahead_max_m: f64::INFINITY,
                ..f
            },
            FollowParams {
                aligned_rad: 0.0,
                ..f
            },
            FollowParams {
                aligned_rad: 0.7,
                ..f
            },
            FollowParams {
                rotate_to_heading_rad: 4.0,
                ..f
            },
            FollowParams {
                cost_slow_min_frac: 1.5,
                ..f
            },
        ];
        let plan = [
            PlanOpts {
                goal_tolerance_m: -0.1,
                ..o
            },
            PlanOpts {
                cost_weight: f64::NAN,
                ..o
            },
            PlanOpts {
                max_expansions: 0,
                ..o
            },
        ];
        let mut sets = Vec::new();
        for l in limits {
            assert!(l.validate().is_err(), "{l:?}");
            sets.push(SimParams {
                limits: l,
                ..SimParams::default()
            });
        }
        for f in follow {
            assert!(f.validate().is_err(), "{f:?}");
            sets.push(SimParams {
                controller: ControllerSpec::Rpp(f),
                ..SimParams::default()
            });
        }
        for o in plan {
            assert!(o.validate().is_err(), "{o:?}");
            sets.push(SimParams {
                plan: o,
                ..SimParams::default()
            });
        }
        for p in sets {
            assert!(Sim::new(room(2.0, 0.05, &[]), Pose2::default(), p).is_err());
        }
        // The loop writes its own outline into the planner's: a bad one is refused on its own.
        let bad_outline = PlanOpts {
            footprint: Footprint::Circle { radius_m: 0.0 },
            ..o
        };
        assert!(bad_outline.validate().is_err());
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

#[cfg(test)]
mod sensing_tests {
    use super::*;

    /// A closed square room, walls 0.1 m thick, inner faces at +-2 m.
    fn square() -> Grid<i8> {
        room(
            6.0,
            0.05,
            &[
                (-2.1, -2.1, 2.1, -2.0),
                (-2.1, 2.0, 2.1, 2.1),
                (-2.1, -2.1, -2.0, 2.1),
                (2.0, -2.1, 2.1, 2.1),
            ],
        )
    }

    #[test]
    fn a_scan_reads_the_walls_within_a_cell_and_its_noise() {
        let world = square();
        let sensor = RangeSensor {
            rays: 360,
            ..RangeSensor::default()
        };
        let at = Pose2 {
            x_m: 0.4,
            y_m: -0.3,
            theta_rad: 0.7,
        };
        let scan = sensor.scan(&world, at, &mut Noise::new(1));
        assert_eq!(scan.ranges_m.len(), 360);
        for (i, &r) in scan.ranges_m.iter().enumerate() {
            let a = at.theta_rad + scan.angle(i);
            let (c, s) = (a.cos(), a.sin());
            // The ray's first crossing of a wall's inner face.
            let tx = if c > 0.0 {
                (2.0 - at.x_m) / c
            } else {
                (-2.0 - at.x_m) / c
            };
            let ty = if s > 0.0 {
                (2.0 - at.y_m) / s
            } else {
                (-2.0 - at.y_m) / s
            };
            let truth = tx.min(ty);
            assert!(
                (r - truth).abs() <= 0.05 + 3.0 * sensor.noise_m,
                "ray {i}: {r} against {truth}"
            );
        }
    }

    #[test]
    fn a_scan_without_noise_draws_nothing_and_a_seed_repeats() {
        let world = square();
        let quiet = RangeSensor {
            noise_m: 0.0,
            ..RangeSensor::default()
        };
        let mut n = Noise::new(5);
        let a = quiet.scan(&world, Pose2::IDENTITY, &mut n);
        let b = quiet.scan(&world, Pose2::IDENTITY, &mut n);
        let bits = |s: &RangeScan| s.ranges_m.iter().map(|r| r.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b));
        assert_eq!(n.uniform(), Noise::new(5).uniform(), "no draw was made");
        let noisy = RangeSensor::default();
        let one = noisy.scan(&world, Pose2::IDENTITY, &mut Noise::new(1));
        let again = noisy.scan(&world, Pose2::IDENTITY, &mut Noise::new(1));
        let other = noisy.scan(&world, Pose2::IDENTITY, &mut Noise::new(2));
        assert_eq!(bits(&one), bits(&again));
        assert_ne!(bits(&one), bits(&other));
        // Dropout: rays with no return.
        let lossy = RangeSensor {
            dropout: 0.5,
            ..quiet
        };
        let s = lossy.scan(&world, Pose2::IDENTITY, &mut Noise::new(3));
        let lost = s.ranges_m.iter().filter(|r| !r.is_finite()).count();
        assert!((40..140).contains(&lost), "{lost} of 180 lost");
    }

    #[test]
    fn a_single_ray_looks_along_the_heading() {
        let world = square();
        let at = Pose2 {
            x_m: 1.0,
            y_m: 0.0,
            theta_rad: 0.0,
        };
        for fov_rad in [0.5, std::f64::consts::TAU] {
            let one = RangeSensor {
                rays: 1,
                fov_rad,
                noise_m: 0.0,
                ..RangeSensor::default()
            };
            let scan = one.scan(&world, at, &mut Noise::new(1));
            assert_eq!(scan.angle(0), 0.0, "fov {fov_rad}");
            // The wall ahead is 1 m off; the one behind, 3 m.
            assert!(
                (scan.ranges_m[0] - 1.0).abs() <= 0.05,
                "fov {fov_rad}: {:?}",
                scan.ranges_m
            );
        }
    }

    fn drive_round(sim: &mut Sim) {
        for i in 0..200 {
            let cmd = if i < 100 {
                DiffTwist { v: 0.2, w: 0.3 }
            } else {
                DiffTwist { v: 0.1, w: -0.2 }
            };
            sim.step_with(cmd);
        }
    }

    #[test]
    fn with_no_slip_the_odometry_is_the_pose() {
        let mut sim =
            Sim::new(room(8.0, 0.05, &[]), Pose2::default(), SimParams::default()).unwrap();
        drive_round(&mut sim);
        assert!(sim.pose().x_m > 0.5);
        assert_eq!(sim.odom(), sim.pose());
        assert_eq!(sim.believed(), sim.pose());
    }

    #[test]
    fn a_slip_past_its_bounds_is_refused() {
        assert_eq!(Slip::default().validate(), Ok(()));
        let edge = Slip {
            v_gain: 1.0,
            w_gain: -0.9,
            v_noise: 1.0,
            ..Slip::default()
        };
        assert_eq!(edge.validate(), Ok(()));
        let bad = [
            Slip {
                v_gain: 1e300,
                ..Slip::default()
            },
            Slip {
                w_gain: 1.5,
                ..Slip::default()
            },
            Slip {
                v_gain: -1.0,
                ..Slip::default()
            },
            Slip {
                w_gain: f64::NAN,
                ..Slip::default()
            },
            Slip {
                v_noise: 1e300,
                ..Slip::default()
            },
            Slip {
                w_noise: -0.1,
                ..Slip::default()
            },
        ];
        for s in bad {
            assert!(s.validate().is_err(), "{s:?}");
            let params = SimParams {
                slip: s,
                ..SimParams::default()
            };
            assert!(Sim::new(room(2.0, 0.05, &[]), Pose2::default(), params).is_err());
        }
    }

    #[test]
    fn a_turn_gain_over_reads_a_quarter_turn() {
        let mut sim =
            Sim::new(room(8.0, 0.05, &[]), Pose2::default(), SimParams::default()).unwrap();
        sim.set_slip(Slip {
            w_gain: 0.1,
            ..Slip::default()
        });
        let target = std::f64::consts::FRAC_PI_2;
        while sim.pose().theta_rad < target - 1e-3 {
            let left = target - sim.pose().theta_rad;
            sim.step_with(DiffTwist {
                v: 0.0,
                w: (left / sim.params().dt_s).min(0.5),
            });
        }
        let turned = sim.odom().theta_rad.to_degrees();
        assert!((sim.pose().theta_rad.to_degrees() - 90.0).abs() < 0.1);
        assert!((turned - 99.0).abs() < 0.5, "odometry turned {turned} deg");
    }

    #[test]
    fn an_identity_correction_reaches_the_goal_as_the_true_pose_does() {
        let world = room(6.0, 0.05, &[]);
        let goal = Pose2 {
            x_m: 1.5,
            y_m: 0.5,
            theta_rad: 0.0,
        };
        let mut a = Sim::new(world.clone(), Pose2::default(), SimParams::default()).unwrap();
        let mut b = Sim::new(world, Pose2::default(), SimParams::default()).unwrap();
        b.set_correction(Some(Pose2::IDENTITY));
        a.set_goal(goal).unwrap();
        b.set_goal(goal).unwrap();
        assert_eq!(a.run(60.0, |_| {}), NavState::Succeeded);
        assert_eq!(b.run(60.0, |_| {}), NavState::Succeeded);
        let (p, q) = (a.pose(), b.pose());
        assert!((p.x_m - q.x_m).hypot(p.y_m - q.y_m) < 0.02, "{p:?} {q:?}");
    }

    #[test]
    fn contact_reads_the_truth_and_not_the_map() {
        let mapped = room(6.0, 0.05, &[]);
        let truth = room(6.0, 0.05, &[(-0.1, -0.1, 0.1, 0.1)]);
        let mut sim = Sim::new(mapped, Pose2::default(), SimParams::default()).unwrap();
        assert!(!sim.step_with(DiffTwist::ZERO).contact);
        sim.set_truth(truth);
        assert!(
            sim.step_with(DiffTwist::ZERO).contact,
            "the true box under the base"
        );
        // The sensor reads the truth too: the box is right there.
        let r = sim
            .scan()
            .ranges_m
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        assert!(r < 0.15, "{r}");
    }

    #[test]
    fn a_keepout_is_planned_round_never_cleared_and_never_seen() {
        let navigated = || SimParams {
            navigator: Some(NavigatorParams::default()),
            ..SimParams::default()
        };
        let goal = Pose2 {
            x_m: 2.0,
            y_m: 0.0,
            theta_rad: 0.0,
        };
        // Across the straight way: the plan goes round it.
        let across = Circle {
            x: 1.0,
            y: 0.0,
            r: 0.3,
        };
        let mut sim = Sim::new(room(6.0, 0.05, &[]), Pose2::default(), navigated()).unwrap();
        sim.set_keepouts(&[across]).unwrap();
        sim.set_goal(goal).unwrap();
        assert!(sim.path().len() >= 2);
        assert!(
            sim.path().iter().all(|&(x, y)| !across.contains(x, y)),
            "{:?}",
            sim.path()
        );
        // Over the start: refused from where the base stands, so the navigator asks again on a
        // map cleared round the base. The keep-out goes back in after the clearing, and the goal
        // never gets a way out through it.
        let over = Circle {
            x: 0.0,
            y: 0.0,
            r: 0.3,
        };
        let mut sim = Sim::new(room(6.0, 0.05, &[]), Pose2::default(), navigated()).unwrap();
        sim.set_keepouts(&[over]).unwrap();
        let _ = sim.set_goal(goal);
        for _ in 0..400 {
            if !sim.state().is_active() {
                break;
            }
            assert!(!sim.step().contact, "a keep-out is no wall to touch");
            assert!(sim.path().is_empty(), "a way out: {:?}", sim.path());
        }
        assert_eq!(sim.state(), NavState::Aborted(AbortReason::StartInLethal));
        // The sensor reads the world without it: the empty room returns nothing.
        assert!(sim.scan().ranges_m.iter().all(|r| !r.is_finite()));
        // The guard reads the discs too: inside one, a twist towards its centre is a keep-out stop.
        let ahead = Circle {
            x: 0.2,
            y: 0.0,
            r: 0.3,
        };
        let mut sim = Sim::new(room(6.0, 0.05, &[]), Pose2::default(), navigated()).unwrap();
        sim.set_keepouts(&[ahead]).unwrap();
        let t = sim.step_with(DiffTwist { v: 0.2, w: 0.0 });
        assert_eq!(
            t.verdict,
            Verdict::Stopped(crate::guard::StopReason::Keepout)
        );
        // A disc the guard cannot judge is refused, and the set before is kept.
        for bad in [
            Circle { r: 0.0, ..ahead },
            Circle {
                x: f64::NAN,
                ..ahead
            },
        ] {
            assert!(sim.set_keepouts(&[bad]).is_err(), "{bad:?}");
        }
        let t = sim.step_with(DiffTwist { v: 0.2, w: 0.0 });
        assert_eq!(
            t.verdict,
            Verdict::Stopped(crate::guard::StopReason::Keepout)
        );
    }
}
