//! What the server needs of a navigation back end, and the one shipped: the kinematic simulator.
//!
//! The trait has no velocity command. A base moves only toward a goal ([`NavBackend::send_goal`])
//! that the stack plans and follows, and every twist on the way passes the guard; a back end
//! that drove a real base would have to keep that, and nothing here gives a caller a way round it.
//!
//! The simulator runs through the navigator with [`OnBlock::Ask`]: a goal whose recovery runs
//! out parks in [`NavState::Blocked`] with a [`BlockedReport`] for the caller to answer
//! ([`NavBackend::resolve`]), instead of the base standing against what blocks it.

use crate::costmap::{Circle, costmap, paint_keepouts};
use crate::goals::{self, Evidence, GoalCheck, GoalRefusal, Mission, MissionCmd, MissionPhase};
use crate::guard::{StopReason, Verdict};
use crate::localize::{LocalizeParams, LocalizeStatus, Localizer, Reference, SearchWindow};
use crate::navigator::{BlockCause, BlockedReport, NavigatorParams, OnBlock, ResolveError};
use crate::planner::{PlanError, Planner, TurningAStar, first_blocked};
use crate::sim::{Sim, SimParams, Slip, WALL_LOGIT};
use crate::state::{Choice, NavState};
use crate::zones::SpeedZones;
use crate::{Grid, Pose2};

/// Where the base is and what it is doing about its goal.
#[derive(Clone, Debug, PartialEq)]
pub struct Status {
    pub pose: Pose2,
    pub state: NavState,
    /// The goal last sent, reached or not.
    pub goal: Option<Pose2>,
    /// The path being followed; empty with no plan.
    pub path: Vec<(f64, f64)>,
    /// Seconds simulated so far.
    pub time_s: f64,
    /// The goal is parked on a report the caller must answer ([`NavBackend::report`]).
    pub blocked: bool,
    /// What the navigator is recovering from or blocked on, if anything.
    pub cause: Option<BlockCause>,
}

/// How well the base knows where it is, once the odometry can slip ([`NavBackend::set_slip`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Localization {
    /// Scans correct the odometry. `false` before [`NavBackend::set_slip`], or when it was told
    /// not to.
    pub enabled: bool,
    /// The localizer's last status, when enabled.
    pub status: Option<LocalizeStatus>,
    /// `map <- odom` in force: the stack believes it is at `correction.compose(odom)`.
    pub correction: Pose2,
    /// From the pose the stack believes to the true one, metres.
    pub error_m: f64,
}

/// What a [`NavBackend::step`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct StepReport {
    /// Seconds that ran: less than asked once the goal stopped being worked on, none with no goal.
    pub ran_s: f64,
    /// Ticks on which the guard stopped the base, and the reason of the last.
    pub stops: usize,
    pub last_stop: Option<StopReason>,
    /// Ticks the guard slowed the base for cost on its sweep.
    pub slowed: usize,
    /// Ticks the guard held the base to a speed zone's limit.
    pub limited: usize,
    /// Times the kept path was blocked and planned again.
    pub replans: usize,
    /// Ticks with the base's outline on an occupied cell. The guard keeps this at zero.
    pub contacts: usize,
    /// The goal became blocked and the step stopped there.
    pub blocked: bool,
    /// Where the mission is after the step, when there is one.
    pub mission: Option<MissionPhase>,
    pub status: Status,
}

/// A navigation back end behind the MCP tools.
pub trait NavBackend: Send {
    /// Replace the map and put the base at rest on `start`, no goal, no keep-outs.
    fn load_map(&mut self, map: Grid<i8>, start: Pose2) -> Result<(), String>;
    /// The map as the stack sees it: keep-outs are occupied cells in it.
    fn map(&self) -> &Grid<i8>;
    /// How far from the base's centre its outline reaches: the radius a goal needs clear.
    fn clearance_m(&self) -> f64;
    /// The path a goal would be given from where the stack believes the base stands, with
    /// nothing sent.
    fn plan(&self, goal: Pose2) -> Result<Vec<(f64, f64)>, PlanError>;
    /// Where `path` first meets an obstacle for the base's outline, if it does.
    fn first_blocked(&self, path: &[(f64, f64)]) -> Option<(f64, f64)>;
    /// Make `circles` the keep-outs (none clears them): discs nothing may enter. The server
    /// refuses more than [`MAX_KEEPOUTS`] before it calls this.
    fn set_keepouts(&mut self, circles: &[Circle]) -> Result<(), String>;
    fn keepouts(&self) -> &[Circle];
    /// Plan to `goal` and start following it, preempting any goal held. A refused goal is not
    /// sent, and a goal held stops: nothing moves.
    fn send_goal(&mut self, goal: Pose2) -> Result<(), PlanError>;
    fn status(&self) -> Status;
    /// Give the goal up: the base stops on its next tick.
    fn cancel(&mut self);
    /// Run the loop for up to `seconds`, stopping early when the goal is done or becomes
    /// blocked. Time runs while a goal is worked on or a mission is in progress.
    fn step(&mut self, seconds: f64) -> StepReport;
    /// Why a goal would be refused: [`goals::check_goal`] on what the stack knows, then the
    /// planner ([`goals::refuse_plan`]). The path it would be given when it would not be.
    fn check_goal(&self, goal: Pose2) -> Result<Vec<(f64, f64)>, GoalRefusal>;
    /// The report in force while the goal is blocked.
    fn report(&self) -> Option<BlockedReport>;
    /// Answer the report `seq` with `choice`.
    fn resolve(&mut self, seq: u64, choice: Choice) -> Result<(), ResolveError>;
    /// Replace the speed zones; empty clears them.
    fn set_speed_zones(&mut self, zones: SpeedZones);
    fn speed_zones(&self) -> &SpeedZones;
    fn localization(&self) -> Localization;
    /// Make the odometry slip, and choose whether scans correct it. A map scans cannot be
    /// matched against is refused when `localize` is asked, and nothing changes.
    fn set_slip(&mut self, slip: Slip, localize: bool) -> Result<(), String>;
    /// Start `mission`, replacing one in progress: its first goal is sent at once.
    fn start_mission(&mut self, mission: Mission);
    fn mission(&self) -> Option<&Mission>;
    /// Stop the mission and the goal it is driving; whether there was one in progress.
    fn cancel_mission(&mut self) -> bool;
}

/// Scans between two updates of the localizer, in control ticks.
pub const LOCALIZE_EVERY: u64 = 4;

/// The stack's own simulator: a world grid, the base on it, every command guarded.
pub struct SimBackend {
    params: SimParams,
    /// The map as the stack sees it: the map as loaded with the keep-outs painted in. The sim
    /// holds the map as loaded and the keep-outs apart ([`Sim::set_keepouts`]): its sensor and
    /// its contact count read no keep-out, and no clearing round the base lifts one.
    world: Grid<i8>,
    keepouts: Vec<Circle>,
    sim: Sim,
    /// The costmap of the world with its keep-outs: what `plan` and `first_blocked` read.
    cost: Grid<u8>,
    planner: TurningAStar,
    mission: Option<Mission>,
    /// The localizer correcting the odometry; `None` before `set_slip`, or when it was told not
    /// to localise.
    localizer: Option<Localizer>,
    /// Ticks run since the session started.
    ticks: u64,
}

impl SimBackend {
    /// A session on `map` with the base at `start`, the stack's default parameters with the
    /// navigator on and asking when recovery runs out.
    pub fn new(map: Grid<i8>, start: Pose2) -> Result<Self, String> {
        let params = SimParams {
            navigator: Some(NavigatorParams {
                on_block: OnBlock::Ask,
                ..NavigatorParams::default()
            }),
            ..SimParams::default()
        };
        Self::with_params(map, start, params)
    }

    pub fn with_params(map: Grid<i8>, start: Pose2, params: SimParams) -> Result<Self, String> {
        check_map(&map, start)?;
        let sim = Sim::new(map.clone(), start, params)?;
        // The sim's own copy carries the one footprint everywhere.
        let params = *sim.params();
        let cost = costmap(sim.world(), &params.cost);
        Ok(Self {
            planner: TurningAStar {
                opts: params.plan,
                follow: params.follow(),
                v_max: params.limits.v_max,
            },
            params,
            world: map,
            keepouts: Vec::new(),
            sim,
            cost,
            mission: None,
            localizer: None,
            ticks: 0,
        })
    }

    fn now_ns(&self) -> u64 {
        (self.sim.time_s() * 1e9).round() as u64
    }

    fn evidence(&self) -> Evidence<'_> {
        Evidence {
            pose: Some(self.sim.believed()),
            pose_age_s: 0.0,
            map: Some(&self.world),
            map_age_s: 0.0,
            keepouts: &self.keepouts,
            zones: None,
            footprint: &self.params.footprint,
        }
    }

    /// Carry out what the mission asks. A goal the planner refuses aborts it, which the mission
    /// reads as a failed try.
    fn apply(&mut self, cmd: MissionCmd) {
        match cmd {
            MissionCmd::Goto(goal) => {
                let _ = self.sim.set_goal(goal);
            }
            MissionCmd::Cancel => self.sim.cancel(),
            _ => {}
        }
    }

    fn mission_running(&self) -> bool {
        self.mission.as_ref().is_some_and(|m| {
            matches!(
                m.phase(),
                MissionPhase::Driving { .. } | MissionPhase::Dwelling { .. }
            )
        })
    }

    /// One scan matched, and the correction it leaves in force handed to the stack.
    fn localize(&mut self) {
        let Some(loc) = self.localizer.as_mut() else {
            return;
        };
        let scan = self.sim.scan();
        loc.update(&scan.points(), self.sim.odom(), SearchWindow::default());
        self.sim.set_correction(Some(loc.correction()));
    }
}

/// The most cells a session's map may have (a 250 m square at 5 cm): the costmap and every
/// replan cover the whole map while the backend is held.
pub const MAX_CELLS: usize = 25_000_000;

/// The largest keep-out radius, metres: wider than any map a session holds.
pub const MAX_KEEPOUT_R_M: f64 = 500.0;
/// The farthest a keep-out's centre may be from the origin, metres.
pub const MAX_KEEPOUT_COORD_M: f64 = 1e5;
/// The most keep-out discs a session holds, as many as [`crate::zones::MAX_ZONES`]: painting each
/// disc is a pass over its cells while the backend is held.
pub const MAX_KEEPOUTS: usize = crate::zones::MAX_ZONES;

/// `n` keep-outs fit a session: at most [`MAX_KEEPOUTS`].
pub(crate) fn keepouts_fit(n: usize) -> Result<(), String> {
    if n > MAX_KEEPOUTS {
        return Err(format!(
            "{n} keep-outs: a session holds at most {MAX_KEEPOUTS}"
        ));
    }
    Ok(())
}

/// The finest and the coarsest map cell a session takes, metres.
pub const MIN_RES_M: f64 = 0.005;
pub const MAX_RES_M: f64 = 1.0;

fn check_map(map: &Grid<i8>, start: Pose2) -> Result<(), String> {
    if map.width == 0 || map.height == 0 || map.data.len() != map.width * map.height {
        return Err(format!(
            "malformed grid: {}x{} cells but {} values",
            map.width,
            map.height,
            map.data.len()
        ));
    }
    if map.data.len() > MAX_CELLS {
        return Err(format!(
            "{}x{} cells: a map has at most {MAX_CELLS}",
            map.width, map.height
        ));
    }
    // Every footprint-sized scan grows with the square of cells per metre: a micron grid would
    // hold the backend for hours on one query.
    if !(MIN_RES_M..=MAX_RES_M).contains(&map.res) {
        return Err(format!(
            "resolution {} m: a map's cells are {MIN_RES_M} to {MAX_RES_M} m",
            map.res
        ));
    }
    if map.cell_of(start.x_m, start.y_m).is_none() {
        return Err(format!(
            "the start ({:.2}, {:.2}) is off the map",
            start.x_m, start.y_m
        ));
    }
    Ok(())
}

impl NavBackend for SimBackend {
    fn load_map(&mut self, map: Grid<i8>, start: Pose2) -> Result<(), String> {
        *self = Self::with_params(map, start, self.params)?;
        Ok(())
    }

    fn map(&self) -> &Grid<i8> {
        &self.world
    }

    fn clearance_m(&self) -> f64 {
        self.params.footprint.circumscribed_m()
    }

    fn plan(&self, goal: Pose2) -> Result<Vec<(f64, f64)>, PlanError> {
        let mut planner = self.planner;
        match planner.plan(&self.cost, self.sim.believed(), goal) {
            Ok(path) if path.len() < 2 => Err(PlanError::NoPath),
            planned => planned,
        }
    }

    fn first_blocked(&self, path: &[(f64, f64)]) -> Option<(f64, f64)> {
        first_blocked(path, &self.cost, &self.params.footprint)
    }

    fn set_keepouts(&mut self, circles: &[Circle]) -> Result<(), String> {
        keepouts_fit(circles.len())?;
        // Painting works in whole cells: a centre or radius far past any map saturates that
        // arithmetic.
        let ok = |c: &&Circle| {
            c.is_valid()
                && c.x.abs() <= MAX_KEEPOUT_COORD_M
                && c.y.abs() <= MAX_KEEPOUT_COORD_M
                && c.r <= MAX_KEEPOUT_R_M
        };
        if let Some(c) = circles.iter().find(|c| !ok(c)) {
            return Err(format!(
                "keep-out {c:?}: x and y within {MAX_KEEPOUT_COORD_M} m and 0 < r <= \
                 {MAX_KEEPOUT_R_M} m are required"
            ));
        }
        let mut world = self.sim.world().clone();
        paint_keepouts(&mut world, circles, WALL_LOGIT);
        self.cost = costmap(&world, &self.params.cost);
        self.sim.set_keepouts(circles)?;
        self.world = world;
        self.keepouts = circles.to_vec();
        Ok(())
    }

    fn keepouts(&self) -> &[Circle] {
        &self.keepouts
    }

    fn send_goal(&mut self, goal: Pose2) -> Result<(), PlanError> {
        // Planned here first: the navigator keeps a goal it may still recover in planning, and
        // a refused goal must not move the base.
        if let Err(e) = self.plan(goal) {
            if self.sim.state().holds_goal() {
                self.sim.cancel();
            }
            return Err(e);
        }
        self.sim.set_goal(goal)
    }

    fn status(&self) -> Status {
        let state = self.sim.state();
        Status {
            pose: self.sim.pose(),
            state,
            goal: self.sim.goal(),
            path: self.sim.path().to_vec(),
            time_s: self.sim.time_s(),
            blocked: state == NavState::Blocked,
            cause: self.sim.navigator().and_then(|n| n.cause()),
        }
    }

    fn cancel(&mut self) {
        self.sim.cancel();
    }

    fn step(&mut self, seconds: f64) -> StepReport {
        let t0 = self.sim.time_s();
        let (mut stops, mut slowed, mut limited, mut replans, mut contacts) = (0, 0, 0, 0, 0);
        let mut last_stop = None;
        let mut blocked = false;
        let ticks = (seconds / self.params.dt_s) as u64;
        for _ in 0..ticks {
            let state = self.sim.state();
            if !(state.is_active() || self.mission_running()) {
                break;
            }
            let t = self.sim.step();
            self.ticks += 1;
            match t.verdict {
                Verdict::Stopped(why) => {
                    stops += 1;
                    last_stop = Some(why);
                }
                Verdict::Slowed => slowed += 1,
                Verdict::Limited => limited += 1,
                _ => {}
            }
            replans += usize::from(t.replanned);
            contacts += usize::from(t.contact);
            if self.ticks.is_multiple_of(LOCALIZE_EVERY) {
                self.localize();
            }
            if self.mission_running() {
                let now = self.now_ns();
                let after = self.sim.state();
                if let Some(cmd) = self.mission.as_mut().map(|m| m.tick(after, now)) {
                    self.apply(cmd);
                }
            }
            if t.state == NavState::Blocked && state != NavState::Blocked {
                blocked = true;
                break;
            }
        }
        StepReport {
            ran_s: self.sim.time_s() - t0,
            stops,
            last_stop,
            slowed,
            limited,
            replans,
            contacts,
            blocked,
            mission: self.mission.as_ref().map(Mission::phase),
            status: self.status(),
        }
    }

    fn check_goal(&self, goal: Pose2) -> Result<Vec<(f64, f64)>, GoalRefusal> {
        let ev = self.evidence();
        let p = GoalCheck::default();
        goals::check_goal(goal, &ev, &p)?;
        self.plan(goal)
            .map_err(|e| goals::refuse_plan(e, goal, &ev, &p))
    }

    fn report(&self) -> Option<BlockedReport> {
        self.sim.report().cloned()
    }

    fn resolve(&mut self, seq: u64, choice: Choice) -> Result<(), ResolveError> {
        self.sim.resolve(seq, choice)
    }

    fn set_speed_zones(&mut self, zones: SpeedZones) {
        self.sim.set_speed_zones(zones);
    }

    fn speed_zones(&self) -> &SpeedZones {
        self.sim.speed_zones()
    }

    fn localization(&self) -> Localization {
        let (believed, truth) = (self.sim.believed(), self.sim.pose());
        let odom = self.sim.odom();
        Localization {
            enabled: self.localizer.is_some(),
            status: self.localizer.as_ref().map(Localizer::status),
            correction: believed.compose(odom.inverse()),
            error_m: (believed.x_m - truth.x_m).hypot(believed.y_m - truth.y_m),
        }
    }

    fn set_slip(&mut self, slip: Slip, localize: bool) -> Result<(), String> {
        slip.validate()?;
        // The stack's belief as it stands is the prior the scans refine; without them, the
        // correction stays where it is and the odometry's drift is the stack's.
        let correction = self.sim.believed().compose(self.sim.odom().inverse());
        let localizer = if localize {
            let params = LocalizeParams::default();
            // Built before anything changes: a refused map leaves the session as it was.
            let reference = Reference::new(self.sim.world(), &params)
                .map_err(|e| format!("this map cannot be localised against ({e:?}): {e}"))?;
            Some(Localizer::new(reference, params, correction)?)
        } else {
            None
        };
        self.sim.set_slip(slip);
        self.sim.set_correction(Some(correction));
        self.localizer = localizer;
        Ok(())
    }

    fn start_mission(&mut self, mut mission: Mission) {
        let cmd = mission.start(self.now_ns());
        self.mission = Some(mission);
        self.apply(cmd);
    }

    fn mission(&self) -> Option<&Mission> {
        self.mission.as_ref()
    }

    fn cancel_mission(&mut self) -> bool {
        let running = self.mission_running();
        if let Some(cmd) = self.mission.as_mut().map(Mission::cancel) {
            self.apply(cmd);
        }
        running
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::room;

    fn at(x_m: f64, y_m: f64) -> Pose2 {
        Pose2 {
            x_m,
            y_m,
            theta_rad: 0.0,
        }
    }

    #[test]
    fn a_map_finer_or_coarser_than_the_bounds_is_refused() {
        let mut fine = room(1.0, 0.05, &[]);
        fine.res = MIN_RES_M / 2.0;
        let err = SimBackend::new(fine, at(0.0, 0.0)).err().expect("refused");
        assert!(err.contains("resolution"), "{err}");
        let mut coarse = room(4.0, 0.05, &[]);
        coarse.res = MAX_RES_M * 2.0;
        assert!(SimBackend::new(coarse, at(0.0, 0.0)).is_err());
        assert!(SimBackend::new(room(4.0, 0.05, &[]), at(0.0, 0.0)).is_ok());
    }

    #[test]
    fn a_keepout_far_past_any_map_is_refused_and_the_set_kept() {
        let mut b = SimBackend::new(room(4.0, 0.05, &[]), at(0.0, 0.0)).unwrap();
        let fine = Circle {
            x: 1.0,
            y: 1.0,
            r: 0.3,
        };
        b.set_keepouts(&[fine]).unwrap();
        for bad in [
            Circle {
                x: 1e300,
                y: 0.0,
                r: 0.3,
            },
            Circle {
                x: 0.0,
                y: -1e300,
                r: 0.3,
            },
            Circle {
                x: 0.0,
                y: 0.0,
                r: 1e300,
            },
            Circle {
                x: 0.0,
                y: 0.0,
                r: 0.0,
            },
        ] {
            assert!(b.set_keepouts(&[bad]).is_err(), "{bad:?}");
        }
        let err = b.set_keepouts(&[fine; MAX_KEEPOUTS + 1]).unwrap_err();
        assert!(err.contains(&MAX_KEEPOUTS.to_string()), "{err}");
        assert_eq!(b.keepouts(), [fine]);
        b.set_keepouts(&[fine; MAX_KEEPOUTS]).unwrap();
        assert_eq!(b.keepouts().len(), MAX_KEEPOUTS);
    }

    /// A keep-out is a rule the stack keeps, not a thing in the room: the stack's map holds it as
    /// a wall, but the sensor does not see it and a base inside one touches nothing.
    #[test]
    fn a_keepout_is_in_the_stacks_map_and_not_in_the_room() {
        let mut b = SimBackend::new(room(8.0, 0.05, &[]), at(0.0, 0.0)).unwrap();
        b.send_goal(at(2.0, 0.0)).unwrap();
        let over = Circle {
            x: 0.0,
            y: 0.0,
            r: 0.4,
        };
        b.set_keepouts(&[over]).unwrap();
        assert_eq!(b.map().at_xy(0.0, 0.0), Some(WALL_LOGIT));
        let r = b.step(0.5);
        assert!(r.ran_s > 0.0, "{r:?}");
        assert_eq!(r.contacts, 0, "{r:?}");
        let scan = b.sim.scan();
        assert!(
            scan.ranges_m.iter().all(|r| !r.is_finite()),
            "the empty room returns nothing: {:?}",
            scan.ranges_m.iter().filter(|r| r.is_finite()).count()
        );
    }

    #[test]
    fn a_map_over_the_cell_cap_is_refused() {
        let side = 5001;
        let big = Grid::new(0.0, 0.0, 0.05, side, side, 0i8);
        let err = SimBackend::new(big, at(1.0, 1.0)).err().expect("refused");
        assert!(err.contains("at most"), "{err}");
    }
}
