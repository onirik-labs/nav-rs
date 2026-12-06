//! What the server needs of a navigation back end, and the one shipped: the kinematic simulator.
//!
//! The trait has no velocity command. A base moves only toward a goal ([`NavBackend::send_goal`])
//! that the stack plans and follows, and every twist on the way passes the guard; a back end
//! that drove a real base would have to keep that, and nothing here gives a caller a way round it.

use nav_core::{Grid, Pose2};
use nav_rs::costmap::{Circle, costmap, paint_keepouts};
use nav_rs::guard::{StopReason, Verdict};
use nav_rs::planner::{PlanError, Planner, TurningAStar, first_blocked};
use nav_rs::sim::{Sim, SimParams, WALL_LOGIT};
use nav_rs::state::NavState;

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
}

/// What a [`NavBackend::step`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct StepReport {
    /// Seconds that ran: less than asked once the goal stopped being worked on, none with no goal.
    pub ran_s: f64,
    /// Ticks on which the guard stopped the base, and the reason of the last.
    pub stops: usize,
    pub last_stop: Option<StopReason>,
    /// Ticks the guard slowed the base.
    pub slowed: usize,
    /// Times the kept path was blocked and planned again.
    pub replans: usize,
    /// Ticks with the base's outline on an occupied cell. The guard keeps this at zero.
    pub contacts: usize,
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
    /// The path a goal would be given from where the base stands, with nothing sent.
    fn plan(&self, goal: Pose2) -> Result<Vec<(f64, f64)>, PlanError>;
    /// Where `path` first meets an obstacle for the base's outline, if it does.
    fn first_blocked(&self, path: &[(f64, f64)]) -> Option<(f64, f64)>;
    /// Make `circles` the keep-outs (none clears them): discs nothing may enter.
    fn set_keepouts(&mut self, circles: &[Circle]) -> Result<(), String>;
    fn keepouts(&self) -> &[Circle];
    /// Plan to `goal` and start following it, preempting any goal held. A refusal aborts it.
    fn send_goal(&mut self, goal: Pose2) -> Result<(), PlanError>;
    fn status(&self) -> Status;
    /// Give the goal up: the base stops on its next tick.
    fn cancel(&mut self);
    /// Run the loop for up to `seconds`, stopping early when the goal is done.
    fn step(&mut self, seconds: f64) -> StepReport;
}

/// The stack's own simulator: a world grid, the base on it, every command guarded.
pub struct SimBackend {
    params: SimParams,
    /// The map as loaded, without keep-outs.
    base: Grid<i8>,
    keepouts: Vec<Circle>,
    sim: Sim,
    /// The costmap of the world with its keep-outs: what `plan` and `first_blocked` read.
    cost: Grid<u8>,
    planner: TurningAStar,
}

impl SimBackend {
    /// A session on `map` with the base at `start`, the stack's default parameters.
    pub fn new(map: Grid<i8>, start: Pose2) -> Result<Self, String> {
        Self::with_params(map, start, SimParams::default())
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
            base: map,
            keepouts: Vec::new(),
            sim,
            cost,
        })
    }
}

/// The most cells a session's map may have (a 250 m square at 5 cm): the costmap and every
/// replan cover the whole map while the backend is held.
pub const MAX_CELLS: usize = 25_000_000;

/// The largest keep-out radius, metres: wider than any map a session holds.
pub const MAX_KEEPOUT_R_M: f64 = 500.0;
/// The farthest a keep-out's centre may be from the origin, metres.
pub const MAX_KEEPOUT_COORD_M: f64 = 1e5;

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
        self.sim.world()
    }

    fn clearance_m(&self) -> f64 {
        self.params.footprint.circumscribed_m()
    }

    fn plan(&self, goal: Pose2) -> Result<Vec<(f64, f64)>, PlanError> {
        let mut planner = self.planner;
        match planner.plan(&self.cost, self.sim.pose(), goal) {
            Ok(path) if path.len() < 2 => Err(PlanError::NoPath),
            planned => planned,
        }
    }

    fn first_blocked(&self, path: &[(f64, f64)]) -> Option<(f64, f64)> {
        first_blocked(path, &self.cost, &self.params.footprint)
    }

    fn set_keepouts(&mut self, circles: &[Circle]) -> Result<(), String> {
        // Painting works in whole cells: a centre or radius far past any map saturates that
        // arithmetic.
        let ok = |c: &&Circle| {
            c.x.is_finite()
                && c.y.is_finite()
                && c.x.abs() <= MAX_KEEPOUT_COORD_M
                && c.y.abs() <= MAX_KEEPOUT_COORD_M
                && c.r > 0.0
                && c.r <= MAX_KEEPOUT_R_M
        };
        if let Some(c) = circles.iter().find(|c| !ok(c)) {
            return Err(format!(
                "keep-out {c:?}: x and y within {MAX_KEEPOUT_COORD_M} m and 0 < r <= \
                 {MAX_KEEPOUT_R_M} m are required"
            ));
        }
        let mut world = self.base.clone();
        paint_keepouts(&mut world, circles, WALL_LOGIT);
        self.cost = costmap(&world, &self.params.cost);
        self.sim.set_world(world);
        self.keepouts = circles.to_vec();
        Ok(())
    }

    fn keepouts(&self) -> &[Circle] {
        &self.keepouts
    }

    fn send_goal(&mut self, goal: Pose2) -> Result<(), PlanError> {
        self.sim.set_goal(goal)
    }

    fn status(&self) -> Status {
        Status {
            pose: self.sim.pose(),
            state: self.sim.state(),
            goal: self.sim.goal(),
            path: self.sim.path().to_vec(),
            time_s: self.sim.time_s(),
        }
    }

    fn cancel(&mut self) {
        self.sim.cancel();
    }

    fn step(&mut self, seconds: f64) -> StepReport {
        let t0 = self.sim.time_s();
        let (mut stops, mut slowed, mut replans, mut contacts) = (0, 0, 0, 0);
        let mut last_stop = None;
        self.sim.run(seconds, |t| {
            match t.verdict {
                Verdict::Stopped(why) => {
                    stops += 1;
                    last_stop = Some(why);
                }
                Verdict::Slowed => slowed += 1,
                Verdict::Admit => {}
            }
            replans += usize::from(t.replanned);
            contacts += usize::from(t.contact);
        });
        StepReport {
            ran_s: self.sim.time_s() - t0,
            stops,
            last_stop,
            slowed,
            replans,
            contacts,
            status: self.status(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nav_rs::sim::room;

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
        assert_eq!(b.keepouts(), [fine]);
    }

    #[test]
    fn a_map_over_the_cell_cap_is_refused() {
        let side = 5001;
        let big = Grid::new(0.0, 0.0, 0.05, side, side, 0i8);
        let err = SimBackend::new(big, at(1.0, 1.0)).err().expect("refused");
        assert!(err.contains("at most"), "{err}");
    }
}
