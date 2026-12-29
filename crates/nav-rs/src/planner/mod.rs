//! A global planner on the cost grid: 8-connected A* with cost-weighted edges, the goal snapped to
//! the nearest cell the robot's centre may occupy, and a string-pull that never trades a cheap
//! cell for a costlier one. A box footprint is checked at each edge's heading wherever an
//! obstacle is within its circumscribed radius; [`first_blocked`] runs the same check, so a
//! path check never refuses a path its planner made.
//!
//! Seven parts: [`plan`] and [`simplify`] (plain A*), [`plan_turning`] (where the base may turn in
//! place), [`SpinAStar`] (cells and headings), [`CurveAStar`] (arcs and legs back too),
//! [`Through`] (a straight leg through a gap that leaves nothing to spare), [`plan_with_zones`]
//! (keep-out attribution), [`Leg`]s (a way that says how the base faces on it: [`legs_of`] makes
//! them of a path, [`round_corners`] puts arcs at its corners) and the path checks [`plan_valid`] and
//! [`first_blocked`]; the [`Planner`] trait and its wrappers are here.

mod astar;
mod check;
mod curve;
#[cfg(test)]
pub(crate) mod fixtures;
mod leg;
mod spin;
mod through;
mod turning;
mod zones;

pub(crate) use astar::near_occupied;
pub use astar::{plan, simplify};
pub use check::{first_blocked, path_length, plan_valid};
pub use curve::{
    CurveAStar, CurveFloor, CurveGoal, CurveHold, CurveNearest, CurveParams, CurveProgress,
    CurveUnreached,
};
pub use leg::{Gear, Leg, legs_blocked, legs_clear, legs_of, path_of, round_corners};
pub(crate) use spin::{LEG_YAW_TOL_RAD, both_ways};
pub use spin::{Nearest, SpinAStar, SpinTable, Unreached};
pub use through::{Refused, SCAN_STEP_RAD, Through, Tight, TightWhy};
pub use turning::{Turns, plan_turning};
pub use zones::plan_with_zones;

use crate::check::non_negative;
use crate::costmap::{CostParams, INSCRIBED};
use crate::follow::FollowParams;
use crate::footprint::Footprint;
use crate::zones::ZoneLayer;
use crate::{Grid, Pose2};

/// Why there is no plan. The discriminants are stable wire codes: never renumber.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum PlanError {
    StartOffGrid = 1,
    GoalOffGrid = 2,
    /// The start cell is an obstacle (an inscribed start is allowed: the robot has to leave it).
    StartInLethal = 3,
    /// No cell within `goal_tolerance_m` of the goal is clear for the footprint.
    GoalInLethal = 4,
    NoPath = 5,
    /// A turn in place the plan needs (RPP aligning at the start, or onto the goal's heading) has
    /// an occupied cell in the box's corner circle, and no lead-out, goal nearby or straight
    /// approach onto the goal's heading avoids it.
    TurnBlocked = 6,
    /// The footprint at the goal (on its heading) touches a keep-out zone inflated by its margin:
    /// refused, never snapped out ([`plan_with_zones`]).
    GoalInKeepout = 7,
    /// The footprint at the start touches a keep-out zone inflated by its margin.
    StartInKeepout = 8,
    /// No path with the keep-out zones, but one without them: the zones block the way.
    RouteBlockedByKeepout = 9,
}

impl PlanError {
    pub fn from_code(c: u8) -> Option<Self> {
        Some(match c {
            1 => Self::StartOffGrid,
            2 => Self::GoalOffGrid,
            3 => Self::StartInLethal,
            4 => Self::GoalInLethal,
            5 => Self::NoPath,
            6 => Self::TurnBlocked,
            7 => Self::GoalInKeepout,
            8 => Self::StartInKeepout,
            9 => Self::RouteBlockedByKeepout,
            _ => return None,
        })
    }

    /// The variant's snake_case name, e.g. `no_path`: the spelling goal refusals
    /// (`plan_no_path`) and the Python bindings give it.
    pub fn name(self) -> &'static str {
        match self {
            Self::StartOffGrid => "start_off_grid",
            Self::GoalOffGrid => "goal_off_grid",
            Self::StartInLethal => "start_in_lethal",
            Self::GoalInLethal => "goal_in_lethal",
            Self::NoPath => "no_path",
            Self::TurnBlocked => "turn_blocked",
            Self::GoalInKeepout => "goal_in_keepout",
            Self::StartInKeepout => "start_in_keepout",
            Self::RouteBlockedByKeepout => "route_blocked_by_keepout",
        }
    }

    /// A keep-out zone, not an obstacle, refused the plan.
    pub fn is_keepout(self) -> bool {
        matches!(
            self,
            Self::GoalInKeepout | Self::StartInKeepout | Self::RouteBlockedByKeepout
        )
    }

    /// Whether clearing the costmap round the base and planning again may help (Nav2's
    /// clear-then-retry): a speckle on the start, the goal or the way. Never a keep-out: a zone
    /// is not a speckle, and no clearing may lift it.
    pub fn is_recoverable(self) -> bool {
        match self {
            Self::StartInLethal | Self::GoalInLethal | Self::NoPath => true,
            Self::StartOffGrid
            | Self::GoalOffGrid
            | Self::TurnBlocked
            | Self::GoalInKeepout
            | Self::StartInKeepout
            | Self::RouteBlockedByKeepout => false,
        }
    }

    /// Whether the refusal may hold only from where the base stands, not for the goal itself: a
    /// start off the grid, in an obstacle or in a keep-out zone, or a turn in place the plan
    /// needs. The same goal may plan from elsewhere.
    pub fn depends_on_start(self) -> bool {
        match self {
            Self::StartOffGrid | Self::StartInLethal | Self::StartInKeepout | Self::TurnBlocked => {
                true
            }
            Self::GoalOffGrid
            | Self::GoalInLethal
            | Self::NoPath
            | Self::GoalInKeepout
            | Self::RouteBlockedByKeepout => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct PlanOpts {
    /// How far the goal may move to the nearest clear cell.
    pub goal_tolerance_m: f64,
    /// Edge multiplier at cost 252: an edge costs `len * (1 + cost_weight * cost / 252)`.
    pub cost_weight: f64,
    /// Expansions before giving up (NoPath). 400x400 is 160k cells.
    pub max_expansions: usize,
    /// The outline checked along every edge; a circle needs no check past the cost grid's own.
    pub footprint: Footprint,
}

impl Default for PlanOpts {
    fn default() -> Self {
        Self {
            goal_tolerance_m: 0.25,
            cost_weight: 3.0,
            max_expansions: 400_000,
            footprint: Footprint::default(),
        }
    }
}

impl PlanOpts {
    /// Refuse a set the planner cannot run.
    pub fn validate(&self) -> Result<(), String> {
        non_negative(&[
            ("goal_tolerance_m", self.goal_tolerance_m),
            ("cost_weight", self.cost_weight),
        ])?;
        if self.max_expansions == 0 {
            return Err("max_expansions must be >= 1".into());
        }
        self.footprint.validate()
    }
}

fn clear(c: u8) -> bool {
    c < INSCRIBED
}

/// A global planner: a path for the base from `start` to `goal` on a map.
///
/// The seam for a planner of your own. The built-in ones wrap this module's A* entry points and
/// add nothing to them: [`AStar`] is [`plan`], [`TurningAStar`] is [`plan_turning`], both on a
/// cost grid, and [`ZonedAStar`] is [`plan_with_zones`] on the logits (`Planner<Grid<i8>>`).
/// Whatever a planner returns can be checked the way the built-in plans are: [`plan_valid`],
/// [`first_blocked`].
///
/// The path is in the map's frame, from the start to the goal (or where the planner moved the
/// goal within its tolerance). Headings matter only to a planner that models turns.
pub trait Planner<Map: ?Sized = Grid<u8>> {
    fn plan(&mut self, map: &Map, start: Pose2, goal: Pose2) -> Result<Vec<(f64, f64)>, PlanError>;
}

/// [`plan`] as a [`Planner`]: A* through cell centres, not simplified, headings ignored.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AStar {
    pub opts: PlanOpts,
}

impl Planner for AStar {
    fn plan(
        &mut self,
        cost: &Grid<u8>,
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, PlanError> {
        plan(
            cost,
            (start.x_m, start.y_m),
            (goal.x_m, goal.y_m),
            &self.opts,
        )
    }
}

/// [`plan_turning`] as a [`Planner`]: simplified, for a base that turns in place as the
/// follower with `follow` does at up to `v_max` ([`Turns::rpp`] from the two headings).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurningAStar {
    pub opts: PlanOpts,
    pub follow: FollowParams,
    /// The base's top speed, m/s: it sets the follower's lookahead at speed.
    pub v_max: f64,
}

impl TurningAStar {
    fn turns(&self, start: Pose2, goal: Pose2) -> Turns {
        Turns::rpp(&self.follow, self.v_max, start.theta_rad, goal.theta_rad)
    }
}

impl Planner for TurningAStar {
    fn plan(
        &mut self,
        cost: &Grid<u8>,
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, PlanError> {
        plan_turning(
            cost,
            (start.x_m, start.y_m),
            (goal.x_m, goal.y_m),
            &self.opts,
            &self.turns(start, goal),
        )
    }
}

/// [`plan_with_zones`] as a [`Planner`] on the logits: the costmap is built from them with
/// `cost`, the keep-out `zones` painted in first, and a zone's refusals are told from an
/// obstacle's.
#[derive(Clone, Debug, PartialEq)]
pub struct ZonedAStar {
    pub turning: TurningAStar,
    pub cost: CostParams,
    pub zones: Option<ZoneLayer>,
}

impl Planner<Grid<i8>> for ZonedAStar {
    fn plan(
        &mut self,
        logits: &Grid<i8>,
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, PlanError> {
        plan_with_zones(
            logits,
            &self.cost,
            (start.x_m, start.y_m),
            (goal.x_m, goal.y_m),
            &self.turning.opts,
            &self.turning.turns(start, goal),
            self.zones.as_ref(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::*;
    use super::*;

    use crate::costmap::costmap;
    use crate::test_support::floor;

    /// The wire codes: the keep-out ones appended at 7 to 9, nothing renumbered; only an
    /// obstacle's failures may be cleared and retried, never a zone's.
    #[test]
    fn keepout_codes_are_appended_and_never_recoverable() {
        use PlanError::*;
        let all = [
            (StartOffGrid, 1, false),
            (GoalOffGrid, 2, false),
            (StartInLethal, 3, true),
            (GoalInLethal, 4, true),
            (NoPath, 5, true),
            (TurnBlocked, 6, false),
            (GoalInKeepout, 7, false),
            (StartInKeepout, 8, false),
            (RouteBlockedByKeepout, 9, false),
        ];
        for (e, c, recoverable) in all {
            assert_eq!(e as u8, c);
            assert_eq!(PlanError::from_code(c), Some(e));
            assert_eq!(e.is_recoverable(), recoverable, "{e:?}");
            assert_eq!(e.is_keepout(), c >= 7, "{e:?}");
            assert_eq!(e.depends_on_start(), matches!(c, 1 | 3 | 6 | 8), "{e:?}");
        }
        assert_eq!(PlanError::from_code(10), None);
    }

    /// The [`Planner`] trait's three A* wrappers return what the functions they wrap do, plan
    /// or refusal: open floor, a wall across it, a zone on the way, a goal off the grid.
    #[test]
    fn the_planner_trait_plans_what_the_free_functions_do() {
        let pose = |(x_m, y_m): (f64, f64), theta_rad| Pose2 {
            x_m,
            y_m,
            theta_rad,
        };
        let g = floor();
        let mut walled = g.clone();
        wall_x(&mut walled, 60, 0..80);
        let layer = zones(vec![square()]);
        let follow = FollowParams::default();
        let mut planned = 0;
        for grid in [&g, &walled] {
            let cost = costmap(grid, &params());
            for (s, e) in [((0.5, 2.0), (5.5, 2.0)), ((0.5, 2.0), (30.0, 2.0))] {
                for opts in [
                    PlanOpts {
                        footprint: FP,
                        ..PlanOpts::default()
                    },
                    box_opts(),
                ] {
                    let (from, to) = (pose(s, std::f64::consts::PI), pose(e, 1.0));
                    let t = Turns::rpp(&follow, 0.2, from.theta_rad, to.theta_rad);
                    let raw = AStar { opts }.plan(&cost, from, to);
                    assert_eq!(raw, plan(&cost, s, e, &opts));
                    let mut turning = TurningAStar {
                        opts,
                        follow,
                        v_max: 0.2,
                    };
                    let turned = turning.plan(&cost, from, to);
                    assert_eq!(turned, plan_turning(&cost, s, e, &opts, &t));
                    for zones in [None, Some(layer.clone())] {
                        let want =
                            plan_with_zones(grid, &params(), s, e, &opts, &t, zones.as_ref());
                        let mut zoned = ZonedAStar {
                            turning,
                            cost: params(),
                            zones,
                        };
                        assert_eq!(zoned.plan(grid, from, to), want);
                    }
                    planned += usize::from(turned.is_ok());
                }
            }
        }
        assert!(planned > 0, "at least one case must plan");
    }
}
