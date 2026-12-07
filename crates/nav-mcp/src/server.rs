//! The tools an agent sees. There is no velocity command and no way to switch the guard off: a
//! base moves only toward a pose goal the stack plans, and every twist it is given on the way
//! passes [`nav_rs::guard`] (see [`crate::backend`]).

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use nav_core::Pose2;
use nav_rs::costmap::Circle;
use nav_rs::explore;
use nav_rs::planner::{PlanError, path_length};
use nav_rs::state::NavState;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::{schemars, tool, tool_handler, tool_router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::backend::{NavBackend, Status};
use crate::maps::{self, Placement, SYNTHETIC};
use crate::view::{self, Overlay};

/// Most waypoints a path is described by; the rest are dropped evenly.
const MAX_WAYPOINTS: usize = 24;
/// The longest one `step_sim` runs, seconds.
const MAX_STEP_S: f64 = 120.0;
/// The farthest `nearest_free` looks, metres: its scan grows with the square of the reach and
/// holds the backend while it runs.
const MAX_REACH_M: f64 = 8.0;

#[derive(Deserialize, schemars::JsonSchema)]
pub struct LoadMapParams {
    /// `empty`, `wall` (a wall across the room, no way round) or `doorway` (the wall with a
    /// 1.4 m gap): 8 m square rooms at 5 cm cells, the base at (-2, 0) facing +x. Or the path
    /// of a `.pgm` image (dark occupied, light free, grey unknown; the first row is the top) or
    /// a `.json` occupancy grid `{width, height, resolution, origin: [x, y], data}`, row-major
    /// from the lower-left cell, -1 unknown, above 50 occupied.
    pub map: String,
    /// Metres per pixel of a `.pgm`; ignored otherwise. Default 0.05.
    pub resolution_m: Option<f64>,
    /// The lower-left corner of a `.pgm`'s bottom-left pixel; ignored otherwise. Default (0, 0).
    pub origin: Option<[f64; 2]>,
    /// Where the base starts. Default: the room's start for a synthetic map, else the centre.
    pub start: Option<PoseParams>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct PoseParams {
    pub x: f64,
    pub y: f64,
    /// Heading in degrees, counter-clockwise from +x. Default 0.
    #[serde(default)]
    pub yaw_deg: f64,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MapViewParams {
    /// Half the side of the square shown, metres, 1 to 8. Default 4.
    pub radius_m: Option<f64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct GoalParams {
    /// Goal x, metres.
    pub x: f64,
    /// Goal y, metres.
    pub y: f64,
    /// Heading to end on, degrees. Default 0.
    #[serde(default)]
    pub yaw_deg: f64,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct RouteParams {
    /// Goal x, metres: the route is planned there. Give x and y, or neither to check the path
    /// being followed.
    pub x: Option<f64>,
    pub y: Option<f64>,
    /// Heading to end on, degrees. Default 0.
    #[serde(default)]
    pub yaw_deg: f64,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct FrontierParams {
    /// Smallest frontier worth a visit, in cells. Default 5.
    pub min_cells: Option<usize>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct NearestFreeParams {
    pub x: f64,
    pub y: f64,
    /// How far to look, metres, up to 8. Default 1.5.
    pub reach_m: Option<f64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct KeepoutParams {
    /// The discs nothing may enter, replacing any set before; empty clears them.
    pub circles: Vec<KeepoutCircle>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct KeepoutCircle {
    /// Centre, metres, within 1e5 of the origin.
    pub x: f64,
    pub y: f64,
    /// Radius, metres: above 0, at most 500.
    pub r: f64,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct StepParams {
    /// Seconds to simulate, up to 120. Default 1. Stops early once the goal is done.
    pub seconds: Option<f64>,
}

/// The MCP server over one [`NavBackend`].
#[derive(Clone)]
pub struct Server {
    backend: Arc<Mutex<Box<dyn NavBackend>>>,
}

impl Server {
    pub fn new(backend: impl NavBackend + 'static) -> Self {
        Self {
            backend: Arc::new(Mutex::new(Box::new(backend))),
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, Box<dyn NavBackend>>, String> {
        self.backend.lock().map_err(|_| "backend poisoned".into())
    }
}

#[tool_router]
impl Server {
    #[tool(
        description = "Load a map and put the base at rest on it, no goal, no keep-outs. `map` is a \
                       synthetic room (empty, wall, doorway) or the path of a .pgm or .json grid. \
                       The session starts on `empty`."
    )]
    fn load_map(&self, Parameters(p): Parameters<LoadMapParams>) -> Result<String, String> {
        let (grid, default_start) = match maps::synthetic(&p.map) {
            Some(loaded) => loaded,
            None => {
                let placement = Placement {
                    resolution_m: p.resolution_m.unwrap_or(0.05),
                    origin: p.origin.map_or((0.0, 0.0), |o| (o[0], o[1])),
                };
                let grid = maps::from_file(Path::new(&p.map), placement)
                    .map_err(|e| format!("{e} (synthetic maps: {})", SYNTHETIC.join(", ")))?;
                let (x_m, y_m) = grid.center(grid.width / 2, grid.height / 2);
                (
                    grid,
                    Pose2 {
                        x_m,
                        y_m,
                        theta_rad: 0.0,
                    },
                )
            }
        };
        let start = match p.start {
            Some(s) => {
                finite(&[s.x, s.y, s.yaw_deg])?;
                pose(s.x, s.y, s.yaw_deg)
            }
            None => default_start,
        };
        let described = json!({
            "width": grid.width, "height": grid.height, "resolution_m": grid.res,
            "origin": [grid.origin_x, grid.origin_y], "start": pose_json(start),
        });
        self.lock()?.load_map(grid, start)?;
        Ok(described.to_string())
    }

    #[tool(
        description = "The map round the base as text, north up, one character per 0.25 m: # \
                       occupied, ? unknown, . free, space off the map, * the path, G the goal, R \
                       the robot."
    )]
    fn map_view(&self, Parameters(p): Parameters<MapViewParams>) -> Result<String, String> {
        let radius = p.radius_m.unwrap_or(4.0);
        if !(1.0..=8.0).contains(&radius) {
            return Err("radius_m is 1 to 8".into());
        }
        let b = self.lock()?;
        let s = b.status();
        Ok(view::summary(
            b.map(),
            &Overlay {
                robot: s.pose,
                goal: s.goal,
                path: &s.path,
            },
            radius,
        ))
    }

    #[tool(
        description = "The base's pose, the map's extent, the keep-outs set and the simulated \
                       time."
    )]
    fn robot_state(&self) -> Result<String, String> {
        let b = self.lock()?;
        let (map, s) = (b.map(), b.status());
        Ok(json!({
            "pose": pose_json(s.pose),
            "time_s": r3(s.time_s),
            "map": {
                "width": map.width, "height": map.height, "resolution_m": map.res,
                "origin": [map.origin_x, map.origin_y],
            },
            "keepouts": b.keepouts().len(),
            "clearance_m": b.clearance_m(),
        })
        .to_string())
    }

    #[tool(
        description = "Plan a path to a pose from where the base stands, without moving. Returns \
                       its length, the metres of it over unknown space and its waypoints, or the \
                       planner's refusal."
    )]
    fn plan_path(&self, Parameters(g): Parameters<GoalParams>) -> Result<String, String> {
        let goal = goal(&g)?;
        let b = self.lock()?;
        let path = b.plan(goal).map_err(refusal)?;
        Ok(plan_json(&**b, &path).to_string())
    }

    #[tool(
        description = "Dry-run a pose goal: would nav_goto_pose take it, and by what path? A \
                       refused goal comes with the planner's reason and, when the target itself \
                       is not clear floor, the nearest point that is."
    )]
    fn preview_goal(&self, Parameters(g): Parameters<GoalParams>) -> Result<String, String> {
        let goal = goal(&g)?;
        let b = self.lock()?;
        Ok(match b.plan(goal) {
            Ok(path) => json!({ "accepted": true, "plan": plan_json(&**b, &path) }),
            Err(e) => {
                let mut v = json!({ "accepted": false, "refusal": refusal_json(e) });
                let clearance = b.clearance_m();
                if !explore::known_free(b.map(), goal.x_m, goal.y_m, clearance)
                    && let Some((x, y)) =
                        explore::nearest_free(b.map(), goal.x_m, goal.y_m, clearance, 1.5)
                {
                    v["nearest_free"] = json!([r3(x), r3(y)]);
                }
                v
            }
        }
        .to_string())
    }

    #[tool(
        description = "Is a route free of obstacles for the base's outline? With x and y: the \
                       route the planner finds there (no route is not clear). With neither: the \
                       path being followed, checked against the map as it is now, keep-outs \
                       included."
    )]
    fn is_route_clear(&self, Parameters(p): Parameters<RouteParams>) -> Result<String, String> {
        let b = self.lock()?;
        let path = match (p.x, p.y) {
            (Some(x), Some(y)) => {
                finite(&[x, y, p.yaw_deg])?;
                match b.plan(pose(x, y, p.yaw_deg)) {
                    Ok(path) => path,
                    Err(e) => {
                        return Ok(
                            json!({ "clear": false, "refusal": refusal_json(e) }).to_string()
                        );
                    }
                }
            }
            (None, None) => {
                let path = b.status().path;
                if path.is_empty() {
                    return Err("no path is being followed: pass x and y".into());
                }
                path
            }
            _ => return Err("give x and y, or neither".into()),
        };
        let blocked = b.first_blocked(&path);
        Ok(json!({
            "clear": blocked.is_none(),
            "first_blocked": blocked.map(|(x, y)| [r3(x), r3(y)]),
            "length_m": r3(path_length(&path)),
        })
        .to_string())
    }

    #[tool(
        description = "Where to look next: frontiers, observed free floor beside space nobody has \
                       seen, nearest first. Each carries a goal the base can reach with \
                       clearance, facing the unknown. None left: the map is closed."
    )]
    fn frontiers(&self, Parameters(p): Parameters<FrontierParams>) -> Result<String, String> {
        let b = self.lock()?;
        let found = explore::frontiers(
            b.map(),
            b.status().pose,
            b.clearance_m(),
            p.min_cells.unwrap_or(5),
        );
        let list: Vec<Value> = found
            .iter()
            .map(|f| {
                json!({
                    "x": r3(f.x), "y": r3(f.y), "cells": f.cells,
                    "goal": pose_json(f.goal), "distance_m": r3(f.distance_m),
                })
            })
            .collect();
        Ok(json!({ "frontiers": list }).to_string())
    }

    #[tool(
        description = "The nearest point to (x, y) that is observed free with the base's \
                       clearance round it, or null within reach_m."
    )]
    fn nearest_free(&self, Parameters(p): Parameters<NearestFreeParams>) -> Result<String, String> {
        let reach = p.reach_m.unwrap_or(1.5);
        finite(&[p.x, p.y])?;
        if !(0.0..=MAX_REACH_M).contains(&reach) {
            return Err(format!("reach_m is 0 to {MAX_REACH_M}"));
        }
        let b = self.lock()?;
        let near = explore::nearest_free(b.map(), p.x, p.y, b.clearance_m(), reach);
        Ok(json!({ "nearest_free": near.map(|(x, y)| [r3(x), r3(y)]) }).to_string())
    }

    #[tool(
        description = "Set the keep-out discs, replacing any set before (empty clears). They are \
                       occupied floor to the planner and the guard; a goal in progress is \
                       planned again once its path is blocked."
    )]
    fn set_keepouts(&self, Parameters(p): Parameters<KeepoutParams>) -> Result<String, String> {
        let circles: Vec<Circle> = p
            .circles
            .iter()
            .map(|c| Circle {
                x: c.x,
                y: c.y,
                r: c.r,
            })
            .collect();
        self.lock()?.set_keepouts(&circles)?;
        Ok(json!({ "keepouts": circles.len() }).to_string())
    }

    #[tool(
        description = "Send the base to a pose. The goal is planned at once and refused if it \
                       cannot be (inside an obstacle or a keep-out, off the map, walled off): \
                       then nothing moves. Accepted, the base moves only as time runs, under \
                       step_sim, and the guard stops any command that would reach an obstacle. \
                       A new goal preempts the one held."
    )]
    fn nav_goto_pose(&self, Parameters(g): Parameters<GoalParams>) -> Result<String, String> {
        let goal = goal(&g)?;
        let mut b = self.lock()?;
        b.send_goal(goal).map_err(refusal)?;
        let s = b.status();
        Ok(json!({
            "accepted": true,
            "state": state_parts(s.state).0,
            "path_length_m": r3(path_length(&s.path)),
        })
        .to_string())
    }

    #[tool(
        description = "The goal's state: Idle, Following, Succeeded, Canceled or Aborted with its \
                       reason, the goal, the metres of path left and the base's pose."
    )]
    fn nav_status(&self) -> Result<String, String> {
        Ok(status_json(&self.lock()?.status()).to_string())
    }

    #[tool(description = "Give the goal up: the base stops on its next tick.")]
    fn nav_cancel(&self) -> Result<String, String> {
        let mut b = self.lock()?;
        b.cancel();
        Ok(status_json(&b.status()).to_string())
    }

    #[tool(
        description = "Run the simulation for up to `seconds` (default 1, at most 120), stopping \
                       early when the goal is done. With no goal, time does not run. Reports how \
                       often the guard stopped or slowed the base, and the state after."
    )]
    fn step_sim(&self, Parameters(p): Parameters<StepParams>) -> Result<String, String> {
        let seconds = p.seconds.unwrap_or(1.0);
        if !(seconds > 0.0 && seconds <= MAX_STEP_S) {
            return Err(format!("seconds is above 0 and at most {MAX_STEP_S}"));
        }
        let r = self.lock()?.step(seconds);
        Ok(json!({
            "ran_s": r3(r.ran_s),
            "guard_stops": r.stops,
            "last_stop": r.last_stop.map(|s| format!("{s:?}")),
            "guard_slowed": r.slowed,
            "replans": r.replans,
            "contacts": r.contacts,
            "status": status_json(&r.status),
        })
        .to_string())
    }
}

#[tool_handler(
    name = "nav-mcp",
    version = "0.1.1",
    instructions = "A navigation stack on a simulated base. Typical order: load_map, map_view, \
        preview_goal, nav_goto_pose, then step_sim and nav_status until the state is Succeeded \
        or Aborted. Time stands still between step_sim calls. The base moves only toward a pose \
        goal the planner accepts, and the guard stops any command that would reach an obstacle; \
        there is no velocity tool. Frame: metres, +x right, +y up, yaw in degrees \
        counter-clockwise from +x."
)]
impl rmcp::ServerHandler for Server {}

fn finite(values: &[f64]) -> Result<(), String> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err("every number must be finite".into())
    }
}

fn pose(x: f64, y: f64, yaw_deg: f64) -> Pose2 {
    Pose2 {
        x_m: x,
        y_m: y,
        theta_rad: yaw_deg.to_radians(),
    }
}

fn goal(g: &GoalParams) -> Result<Pose2, String> {
    finite(&[g.x, g.y, g.yaw_deg])?;
    Ok(pose(g.x, g.y, g.yaw_deg))
}

/// Millimetres: enough for a pose, and short in the text an agent reads.
fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn pose_json(p: Pose2) -> Value {
    json!({ "x": r3(p.x_m), "y": r3(p.y_m), "yaw_deg": r3(p.theta_rad.to_degrees()) })
}

/// Metres of `path` still ahead of `pose`: from the pose's projection on the nearest segment to
/// the end. The status holds the whole path, so its length is not what is left.
fn path_left_m(pose: Pose2, path: &[(f64, f64)]) -> f64 {
    let p = (pose.x_m, pose.y_m);
    let nearest = path
        .windows(2)
        .enumerate()
        .map(|(i, s)| {
            let (a, b) = (s[0], s[1]);
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len2 = dx * dx + dy * dy;
            let t = if len2 > 0.0 {
                (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = (a.0 + t * dx, a.1 + t * dy);
            (i, q, (p.0 - q.0).hypot(p.1 - q.1))
        })
        .min_by(|x, y| x.2.total_cmp(&y.2));
    match nearest {
        Some((i, q, _)) => {
            let b = path[i + 1];
            (b.0 - q.0).hypot(b.1 - q.1) + path_length(&path[i + 1..])
        }
        None => 0.0,
    }
}

/// The state's name and, for an abort, its reason.
fn state_parts(s: NavState) -> (String, Option<String>) {
    match s {
        NavState::Aborted(why) => ("Aborted".into(), Some(format!("{why:?}"))),
        other => (format!("{other:?}"), None),
    }
}

fn status_json(s: &Status) -> Value {
    let (state, reason) = state_parts(s.state);
    json!({
        "state": state,
        "abort_reason": reason,
        "pose": pose_json(s.pose),
        "goal": s.goal.map(pose_json),
        "path_left_m": r3(path_left_m(s.pose, &s.path)),
        "time_s": r3(s.time_s),
    })
}

fn plan_json(b: &dyn NavBackend, path: &[(f64, f64)]) -> Value {
    let keep = path.len().div_ceil(MAX_WAYPOINTS).max(1);
    let mut points: Vec<[f64; 2]> = path
        .iter()
        .step_by(keep)
        .map(|p| [r3(p.0), r3(p.1)])
        .collect();
    if let Some(last) = path.last() {
        points.push([r3(last.0), r3(last.1)]);
    }
    points.dedup();
    json!({
        "length_m": r3(path_length(path)),
        "unknown_m": r3(explore::unknown_m(b.map(), path)),
        "waypoints": points,
    })
}

fn refusal_json(e: PlanError) -> Value {
    let why = match e {
        PlanError::StartOffGrid => "the base is off the map",
        PlanError::GoalOffGrid => "the goal is off the map",
        PlanError::StartInLethal => "the base stands inside an obstacle",
        PlanError::GoalInLethal => {
            "the goal is inside an obstacle or too close to one for the base"
        }
        PlanError::NoPath => "no route: the goal is walled off from the base",
        PlanError::TurnBlocked => "a turn the plan needs has no room",
        PlanError::GoalInKeepout => "the goal is inside a keep-out",
        PlanError::StartInKeepout => "the base stands inside a keep-out",
        PlanError::RouteBlockedByKeepout => "a keep-out blocks the only route",
    };
    json!({ "code": e as u8, "name": format!("{e:?}"), "why": why })
}

/// A refusal as a tool error, which says nothing moved.
fn refusal(e: PlanError) -> String {
    format!("refused, nothing moves: {}", refusal_json(e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_path_left_runs_from_the_pose_to_the_end() {
        let path = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0)];
        let at = |x_m, y_m| Pose2 {
            x_m,
            y_m,
            theta_rad: 0.0,
        };
        assert!((path_left_m(at(0.0, 0.0), &path) - 3.0).abs() < 1e-12);
        assert!((path_left_m(at(1.5, 0.1), &path) - 1.5).abs() < 1e-12);
        assert!((path_left_m(at(2.1, 0.5), &path) - 0.5).abs() < 1e-12);
        assert_eq!(path_left_m(at(1.0, 1.0), &[]), 0.0);
    }
}
