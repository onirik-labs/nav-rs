//! Goals before they are driven: why one is refused before anything is planned
//! ([`check_goal`]), named poses ([`places`]) and goals in sequence ([`mission`]).
//!
//! [`check_goal`] is a pre-check, not a promise: a goal it passes can still be refused by the
//! planner ([`refuse_plan`] turns that refusal into the same shape) or abort later.

use std::fmt;

use crate::costmap::Circle;
use crate::explore::{known_free, occupied_within};
use crate::footprint::Footprint;
use crate::planner::PlanError;
use crate::zones::ZoneLayer;
use crate::{Grid, Pose2};

pub mod mission;
pub mod places;

pub use mission::{
    Leg, LegEnd, LegRecord, Mission, MissionCmd, MissionParams, MissionPhase, OnFailure,
};
pub use places::{Place, PlaceError, Places};

/// What [`check_goal`] holds a goal to.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct GoalCheck {
    /// A goal farther than this from the base is refused, m; `None`: any distance.
    pub max_goal_m: Option<f64>,
    /// How far from the goal to look for a free spot to suggest, m.
    pub hint_reach_m: f64,
    /// A pose or a map older than this is not evidence, s.
    pub max_age_s: f64,
}

impl Default for GoalCheck {
    fn default() -> Self {
        Self {
            max_goal_m: None,
            hint_reach_m: 1.5,
            max_age_s: 2.0,
        }
    }
}

impl GoalCheck {
    /// Refuse a set the check cannot use.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(m) = self.max_goal_m
            && !(m.is_finite() && m > 0.0)
        {
            return Err(format!("max_goal_m {m} must be finite and > 0"));
        }
        if !(self.hint_reach_m.is_finite() && self.hint_reach_m >= 0.0) {
            return Err(format!(
                "hint_reach_m {} must be finite and >= 0",
                self.hint_reach_m
            ));
        }
        if !(self.max_age_s.is_finite() && self.max_age_s >= 0.0) {
            return Err(format!(
                "max_age_s {} must be finite and >= 0",
                self.max_age_s
            ));
        }
        Ok(())
    }
}

/// What the check reads. Ages are seconds since each was produced (0.0 in a simulator).
#[derive(Clone, Copy, Debug)]
pub struct Evidence<'a> {
    pub pose: Option<Pose2>,
    pub pose_age_s: f64,
    pub map: Option<&'a Grid<i8>>,
    pub map_age_s: f64,
    /// Discs nothing may enter.
    pub keepouts: &'a [Circle],
    /// Keep-out polygons, if any.
    pub zones: Option<&'a ZoneLayer>,
    pub footprint: &'a Footprint,
}

/// Why a goal is refused.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum RefusalReason {
    /// The goal's position or heading is not finite.
    NotFinite,
    /// No pose of the base to judge from.
    NoPose,
    /// The pose is older than [`GoalCheck::max_age_s`].
    StalePose,
    NoMap,
    /// The map is older than [`GoalCheck::max_age_s`].
    StaleMap,
    /// The goal is off the map.
    OffMap,
    /// An occupied cell within the outline's reach of the goal, and where.
    Occupied {
        at: (f64, f64),
    },
    /// Cells nobody has seen within the outline's reach of the goal.
    Unknown,
    /// The goal is inside a keep-out disc.
    InKeepout,
    /// The outline at the goal touches keep-out polygon `zone`, inflated by its margin.
    InZone {
        zone: usize,
    },
    /// The goal is farther than [`GoalCheck::max_goal_m`] from the base.
    TooFar {
        distance_m: f64,
    },
    /// The planner's own refusal.
    Plan(PlanError),
}

impl RefusalReason {
    /// The snake_case name: `not_finite`, `occupied`, ..., and for a planner refusal `plan_`
    /// and the error's name, e.g. `plan_no_path`.
    pub fn name(&self) -> String {
        match self {
            Self::NotFinite => "not_finite".into(),
            Self::NoPose => "no_pose".into(),
            Self::StalePose => "stale_pose".into(),
            Self::NoMap => "no_map".into(),
            Self::StaleMap => "stale_map".into(),
            Self::OffMap => "off_map".into(),
            Self::Occupied { .. } => "occupied".into(),
            Self::Unknown => "unknown".into(),
            Self::InKeepout => "in_keepout".into(),
            Self::InZone { .. } => "in_zone".into(),
            Self::TooFar { .. } => "too_far".into(),
            Self::Plan(e) => format!("plan_{}", plan_error_name(*e)),
        }
    }
}

fn plan_error_name(e: PlanError) -> &'static str {
    match e {
        PlanError::StartOffGrid => "start_off_grid",
        PlanError::GoalOffGrid => "goal_off_grid",
        PlanError::StartInLethal => "start_in_lethal",
        PlanError::GoalInLethal => "goal_in_lethal",
        PlanError::NoPath => "no_path",
        PlanError::TurnBlocked => "turn_blocked",
        PlanError::GoalInKeepout => "goal_in_keepout",
        PlanError::StartInKeepout => "start_in_keepout",
        PlanError::RouteBlockedByKeepout => "route_blocked_by_keepout",
    }
}

/// A goal refused, why, and the nearest spot that would do.
#[derive(Clone, Debug, PartialEq)]
pub struct GoalRefusal {
    pub reason: RefusalReason,
    /// The nearest spot with the outline's clearance observed free, within
    /// [`GoalCheck::hint_reach_m`] of the goal.
    pub nearest_free: Option<(f64, f64)>,
}

impl fmt::Display for GoalRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.reason {
            RefusalReason::NotFinite => write!(f, "the goal is not finite")?,
            RefusalReason::NoPose => write!(f, "there is no pose of the base")?,
            RefusalReason::StalePose => write!(f, "the pose of the base is stale")?,
            RefusalReason::NoMap => write!(f, "there is no map")?,
            RefusalReason::StaleMap => write!(f, "the map is stale")?,
            RefusalReason::OffMap => write!(f, "the goal is off the map")?,
            RefusalReason::Occupied { at } => write!(
                f,
                "the goal is occupied: an obstacle at ({:.2}, {:.2}) is within the base's reach",
                at.0, at.1
            )?,
            RefusalReason::Unknown => {
                write!(f, "nobody has seen all the floor the base would cover")?
            }
            RefusalReason::InKeepout => write!(f, "the goal is inside a keep-out disc")?,
            RefusalReason::InZone { zone } => write!(f, "the goal is in keep-out zone {zone}")?,
            RefusalReason::TooFar { distance_m } => {
                write!(f, "the goal is too far: {distance_m:.2} m from the base")?
            }
            RefusalReason::Plan(e) => write!(f, "the planner refused it: {}", plan_error_name(e))?,
        }
        if let Some((x, y)) = self.nearest_free {
            write!(f, "; nearest free spot ({x:.2}, {y:.2})")?;
        }
        Ok(())
    }
}

impl std::error::Error for GoalRefusal {}

/// `Ok` when nothing known speaks against sending the base to `goal`. Checks, in this order: a
/// finite goal; a pose, fresh; a map, fresh; the goal on the map; its distance; the keep-out
/// discs (the goal's centre inside one); the keep-out polygons (the outline at the goal within
/// the layer's margin of one); an occupied cell within the outline's circumscribed radius
/// ([`occupied_within`]); every cell within that radius observed free ([`known_free`]), else
/// `Unknown`. The nearest free spot is filled for `Occupied`, `Unknown`, `InKeepout` and
/// `InZone`.
pub fn check_goal(goal: Pose2, ev: &Evidence, p: &GoalCheck) -> Result<(), GoalRefusal> {
    let refuse = |reason| {
        Err(GoalRefusal {
            reason,
            nearest_free: None,
        })
    };
    if !(goal.x_m.is_finite() && goal.y_m.is_finite() && goal.theta_rad.is_finite()) {
        return refuse(RefusalReason::NotFinite);
    }
    let Some(pose) = ev.pose else {
        return refuse(RefusalReason::NoPose);
    };
    // Each comparison passes only when it holds: an age, a bound or a distance that is not a
    // number refuses, whether or not `p` was validated.
    let fresh = |age_s: f64| age_s <= p.max_age_s;
    if !fresh(ev.pose_age_s) {
        return refuse(RefusalReason::StalePose);
    }
    let Some(map) = ev.map else {
        return refuse(RefusalReason::NoMap);
    };
    if !fresh(ev.map_age_s) {
        return refuse(RefusalReason::StaleMap);
    }
    if map.cell_of(goal.x_m, goal.y_m).is_none() {
        return refuse(RefusalReason::OffMap);
    }
    let distance_m = (goal.x_m - pose.x_m).hypot(goal.y_m - pose.y_m);
    if !p.max_goal_m.is_none_or(|m| distance_m <= m) {
        return refuse(RefusalReason::TooFar { distance_m });
    }
    let hinted = |reason| {
        Err(GoalRefusal {
            reason,
            nearest_free: nearest_free_spot(goal, map, ev, p),
        })
    };
    if ev.keepouts.iter().any(|c| c.contains(goal.x_m, goal.y_m)) {
        return hinted(RefusalReason::InKeepout);
    }
    if let Some(zone) = zone_at(goal, ev) {
        return hinted(RefusalReason::InZone { zone });
    }
    let r = ev.footprint.circumscribed_m();
    if let Some(at) = occupied_within(map, goal.x_m, goal.y_m, r) {
        return hinted(RefusalReason::Occupied { at });
    }
    if !known_free(map, goal.x_m, goal.y_m, r) {
        return hinted(RefusalReason::Unknown);
    }
    Ok(())
}

/// A planner's refusal as a [`GoalRefusal`] ([`RefusalReason::Plan`]), the nearest free spot
/// filled when there is a map and the error is [`PlanError::GoalInLethal`].
pub fn refuse_plan(e: PlanError, goal: Pose2, ev: &Evidence, p: &GoalCheck) -> GoalRefusal {
    let nearest_free = match (e, ev.map) {
        (PlanError::GoalInLethal, Some(map)) => nearest_free_spot(goal, map, ev, p),
        _ => None,
    };
    GoalRefusal {
        reason: RefusalReason::Plan(e),
        nearest_free,
    }
}

/// The first keep-out polygon the outline at `goal` is within the layer's margin of.
fn zone_at(goal: Pose2, ev: &Evidence) -> Option<usize> {
    let zones = ev.zones?;
    zones.polygons().iter().position(|poly| {
        ZoneLayer::new(vec![poly.clone()], 0.0, 0).is_ok_and(|one| {
            one.distance_m(ev.footprint, goal.x_m, goal.y_m, goal.theta_rad) <= zones.margin_m()
        })
    })
}

/// The nearest cell centre within `hint_reach_m` of the goal where the outline's circumscribed
/// circle is observed free, off every keep-out disc and polygon.
fn nearest_free_spot(
    goal: Pose2,
    map: &Grid<i8>,
    ev: &Evidence,
    p: &GoalCheck,
) -> Option<(f64, f64)> {
    let r = ev.footprint.circumscribed_m();
    // No reach looks past the grid: from the goal's cell, `max(width, height)` cells each way
    // covers every cell, so a larger reach visits the same ones and the loops stay bounded.
    let n = (p.hint_reach_m / map.res)
        .ceil()
        .min(map.width.max(map.height) as f64) as i64;
    let (cx, cy) = map.cell_of(goal.x_m, goal.y_m)?;
    let mut cells: Vec<(f64, (f64, f64))> = Vec::new();
    for dy in -n..=n {
        for dx in -n..=n {
            let (ix, iy) = (cx as i64 + dx, cy as i64 + dy);
            if ix < 0 || iy < 0 || ix as usize >= map.width || iy as usize >= map.height {
                continue;
            }
            let q = map.center(ix as usize, iy as usize);
            let d = (q.0 - goal.x_m).hypot(q.1 - goal.y_m);
            if d <= p.hint_reach_m {
                cells.push((d, q));
            }
        }
    }
    cells.sort_by(|a, b| a.0.total_cmp(&b.0));
    cells.into_iter().map(|(_, q)| q).find(|&q| {
        let at = Pose2 {
            x_m: q.0,
            y_m: q.1,
            theta_rad: goal.theta_rad,
        };
        known_free(map, q.0, q.1, r)
            && !ev.keepouts.iter().any(|c| c.contains(q.0, q.1))
            && zone_at(at, ev).is_none()
    })
}

#[cfg(test)]
mod tests;
