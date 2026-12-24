//! The tools an agent sees. There is no velocity command and no way to switch the guard off: a
//! base moves only toward a pose goal the stack plans, and every twist it is given on the way
//! passes [`crate::guard`] (see [`crate::mcp::backend`]).

use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::Pose2;
use crate::costmap::Circle;
use crate::explore;
use crate::goals::{
    GoalRefusal, Leg, LegEnd, Mission, MissionParams, MissionPhase, OnFailure, Place, Places,
    RefusalReason,
};
use crate::navigator::{BlockCause, BlockedReport, choice_from_name, choice_name};
use crate::planner::{PlanError, path_length};
use crate::sim::Slip;
use crate::state::NavState;
use crate::zones::{SpeedZone, SpeedZones};
use rmcp::handler::server::wrapper::Parameters;
use rmcp::{schemars, tool, tool_handler, tool_router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::mcp::backend::{NavBackend, Status, keepouts_fit};
use crate::mcp::maps::{self, Placement, SYNTHETIC};
use crate::mcp::view::{self, Overlay};

/// Most waypoints a path is described by; the rest are dropped evenly.
const MAX_WAYPOINTS: usize = 24;
/// Most legs a mission takes: each is checked, and may be planned, while the backend is held.
const MAX_LEGS: usize = 24;
/// The longest one `step_sim` runs, seconds.
const MAX_STEP_S: f64 = 120.0;
/// The farthest `nearest_free` looks, metres: its scan grows with the square of the reach and
/// holds the backend while it runs.
const MAX_REACH_M: f64 = 8.0;

#[derive(Deserialize, schemars::JsonSchema)]
pub struct LoadMapParams {
    /// `empty`, `wall` (a wall across the room, no way round) or `doorway` (the wall with a
    /// 1.4 m gap): 8 m square rooms at 5 cm cells, the base at (-2, 0) facing +x. Or `rooms`: two
    /// rooms joined by a doorway with walls all round, the base at (-2.5, -2) facing +y, the one
    /// synthetic map a scan can be localised in. Or the file
    /// name, in the server's data directory, of a `.pgm` image (dark occupied, light free, grey unknown; the first row is the top) or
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
    /// Seconds to simulate, up to 120. Default 1. Stops early once the goal is done or blocked.
    pub seconds: Option<f64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct PlaceNameParams {
    /// The place's name; case and outer spaces are ignored.
    pub name: String,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct PlaceSetParams {
    /// The place's name; a place of that name (case ignored) is replaced.
    pub name: String,
    /// Metres. Give x and y, or neither for where the base stands now.
    pub x: Option<f64>,
    pub y: Option<f64>,
    /// Heading, degrees. Default: the base's heading without x and y, else 0.
    pub yaw_deg: Option<f64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct PathParams {
    /// A file name in the server's data directory, such as `places.json`: no directory part.
    pub path: String,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MissionLegParams {
    /// A named place to go to; or give x and y.
    pub place: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    /// Heading at a pose given by x and y, degrees. Default 0.
    pub yaw_deg: Option<f64>,
    /// Seconds to rest once there, before the next leg. Default 0.
    pub dwell_s: Option<f64>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct MissionParamsIn {
    /// The legs, in order: each a place or x, y and yaw_deg. At most 24.
    pub legs: Vec<MissionLegParams>,
    /// More tries per leg after the first. Default 1. A leg abandoned through resolve_blocked
    /// is not tried again.
    pub retries: Option<u32>,
    /// A leg not ended by then is canceled and counted failed, seconds. Default 120.
    pub leg_timeout_s: Option<f64>,
    /// `stop` (default) ends the mission at a leg that fails; `skip` goes on with the next.
    pub on_failure: Option<String>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct ResolveParams {
    /// The report's seq, as nav_blocked gave it.
    pub seq: u64,
    /// `reroute`, `wait`, `resume` or `abandon`.
    pub choice: String,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct SpeedZonesParams {
    /// The zones, replacing any set before; empty clears them.
    pub zones: Vec<SpeedZoneParams>,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct SpeedZoneParams {
    /// 3 to 32 vertices `[x, y]`, metres, a simple ring, the first not repeated.
    pub polygon: Vec<[f64; 2]>,
    /// The top speed inside, m/s, at least 0.02.
    pub v_max: f64,
}

#[derive(Deserialize, schemars::JsonSchema)]
pub struct SlipParams {
    /// The odometry reads distance this share too long (0.1: 10 % too long), over -1 and at
    /// most 1. Default 0.
    pub v_gain: Option<f64>,
    /// The odometry reads turns this share too large, over -1 and at most 1. Default 0.
    pub w_gain: Option<f64>,
    /// Scans correct the odometry. Default true.
    pub localize: Option<bool>,
}

/// The MCP server over one [`NavBackend`], and the named places it sends the base to.
#[derive(Clone)]
pub struct Server {
    backend: Arc<Mutex<Box<dyn NavBackend>>>,
    places: Arc<Mutex<Places>>,
    /// The one directory the file tools read and write; none turns them off.
    data_dir: Option<PathBuf>,
}

impl Server {
    pub fn new(backend: impl NavBackend + 'static) -> Self {
        Self {
            backend: Arc::new(Mutex::new(Box::new(backend))),
            places: Arc::new(Mutex::new(Places::default())),
            data_dir: None,
        }
    }

    /// Let the file tools (`places_load`, `places_save`, a map file in `load_map`) use `dir`,
    /// and nothing outside it: a tool gives a bare file name, never a path.
    pub fn with_data_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.data_dir = Some(dir.into());
        self
    }

    /// `name` in the data directory, refused unless it is a bare file name with one of `exts`
    /// and not a link: a tool's caller is an agent, and its arguments may come from anywhere.
    fn data_file(&self, name: &str, exts: &[&str]) -> Result<PathBuf, String> {
        let dir = self.data_dir.as_ref().ok_or(
            "file tools are off: start the server with NAV_MCP_DATA_DIR set to a directory",
        )?;
        let path = Path::new(name);
        let bare = matches!(
            path.components().collect::<Vec<_>>().as_slice(),
            [Component::Normal(_)]
        );
        if !bare || name.starts_with('.') {
            return Err(format!(
                "{name:?} is not a bare file name (no directory, no leading dot)"
            ));
        }
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if !exts.contains(&ext) {
            return Err(format!(
                "{name:?}: the file must end in .{}",
                exts.join(" or .")
            ));
        }
        let dir = std::fs::canonicalize(dir)
            .map_err(|e| format!("data directory {}: {e}", dir.display()))?;
        let target = dir.join(path);
        if std::fs::symlink_metadata(&target).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err(format!(
                "{name:?} is a link; the file tools do not follow links"
            ));
        }
        Ok(target)
    }

    fn lock(&self) -> Result<MutexGuard<'_, Box<dyn NavBackend>>, String> {
        self.backend.lock().map_err(|_| "backend poisoned".into())
    }

    fn places(&self) -> Result<MutexGuard<'_, Places>, String> {
        self.places.lock().map_err(|_| "places poisoned".into())
    }

    /// The pose of the place named `name`, or an error that lists the places.
    fn place_pose(&self, name: &str) -> Result<Pose2, String> {
        let places = self.places()?;
        places.find(name).map(Place::pose).ok_or_else(|| {
            format!(
                "no place is named {name:?}; the places: {}",
                places.names().join(", ")
            )
        })
    }

    /// Check `goal`, then send it: a refusal is a tool error and nothing moves. A mission in
    /// progress ends: the caller drives now.
    fn goto(&self, goal: Pose2) -> Result<Value, String> {
        let mut b = self.lock()?;
        if let Err(r) = b.check_goal(goal) {
            // The caller takes over even when refused: a mission ends, dwelling between legs
            // too (no goal is held then, and its next leg would drive off), and a goal held stops.
            b.cancel_mission();
            if b.status().state.holds_goal() {
                b.cancel();
            }
            return Err(refusal(&r));
        }
        b.cancel_mission();
        b.send_goal(goal).map_err(|e| refusal(&plan_refusal(e)))?;
        let s = b.status();
        Ok(json!({
            "accepted": true,
            "state": state_parts(s.state).0,
            "path_length_m": r3(path_length(&s.path)),
        }))
    }
}

#[tool_router]
impl Server {
    #[tool(
        description = "Load a map and put the base at rest on it: no goal, no keep-outs, no speed \
                       zones, no mission, no slip. `map` is a synthetic room (empty, wall, \
                       doorway, or rooms: two rooms with walls all round, the one a scan can be \
                       localised in) or the file name of a .pgm or .json grid in the server's data directory. The session starts on \
                       `empty`. Named places are kept."
    )]
    fn load_map(&self, Parameters(p): Parameters<LoadMapParams>) -> Result<String, String> {
        let (grid, default_start) = match maps::synthetic(&p.map) {
            Some(loaded) => loaded,
            None => {
                let placement = Placement {
                    resolution_m: p.resolution_m.unwrap_or(0.05),
                    origin: p.origin.map_or((0.0, 0.0), |o| (o[0], o[1])),
                };
                let file = self
                    .data_file(&p.map, &["pgm", "json"])
                    .map_err(|e| format!("{e} (synthetic maps: {})", SYNTHETIC.join(", ")))?;
                let grid = maps::from_file(&file, placement)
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
        let path = b.plan(goal).map_err(|e| refusal(&plan_refusal(e)))?;
        Ok(plan_json(&**b, &path).to_string())
    }

    #[tool(
        description = "Dry-run a pose goal: would nav_goto_pose take it, and by what path? A \
                       refused goal comes with the reason (occupied, unknown, off_map, \
                       in_keepout, or plan_ and the planner's refusal) and, when the target \
                       itself is not clear floor, the nearest point that is."
    )]
    fn preview_goal(&self, Parameters(g): Parameters<GoalParams>) -> Result<String, String> {
        let goal = goal(&g)?;
        let b = self.lock()?;
        Ok(match b.check_goal(goal) {
            Ok(path) => json!({ "accepted": true, "plan": plan_json(&**b, &path) }),
            Err(r) => {
                let refusal = refusal_json(&r);
                json!({
                    "accepted": false,
                    "nearest_free": refusal["nearest_free"].clone(),
                    "refusal": refusal,
                })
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
                        let refusal = refusal_json(&plan_refusal(e));
                        return Ok(json!({ "clear": false, "refusal": refusal }).to_string());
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
                    "nearest": [r3(f.nearest.0), r3(f.nearest.1)],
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
                       occupied floor to the planner and the guard, and no clearing round the \
                       base lifts them; the simulated range sensor does not see them. A goal in \
                       progress is planned again once its path is blocked. At most 32 discs; a \
                       longer list is refused."
    )]
    fn set_keepouts(&self, Parameters(p): Parameters<KeepoutParams>) -> Result<String, String> {
        // Refused here, whatever the backend, before the backend is held.
        keepouts_fit(p.circles.len())?;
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
        description = "Send the base to a pose. The goal is checked and planned at once and \
                       refused if it cannot be reached (an obstacle or unseen floor at the goal, \
                       inside a keep-out, off the map, walled off), with the reason and the \
                       nearest free spot: then nothing moves. Accepted, the base moves only as \
                       time runs, under step_sim, and the guard stops any command that would \
                       reach an obstacle. A new goal preempts the one held and ends a mission."
    )]
    fn nav_goto_pose(&self, Parameters(g): Parameters<GoalParams>) -> Result<String, String> {
        let goal = goal(&g)?;
        Ok(self.goto(goal)?.to_string())
    }

    #[tool(
        description = "Send the base to a named place. Refused, with the reason and the nearest \
                       free spot, if the place cannot be reached; nothing moves then."
    )]
    fn nav_goto_place(&self, Parameters(p): Parameters<PlaceNameParams>) -> Result<String, String> {
        let goal = self.place_pose(&p.name)?;
        let mut v = self.goto(goal)?;
        v["place"] = json!(p.name.trim());
        Ok(v.to_string())
    }

    #[tool(
        description = "The goal's state: Idle, Planning, Following, Blocked, Succeeded, Canceled \
                       or Aborted with its reason, whether it is blocked and on what cause, the \
                       goal, the metres of path left and the base's pose."
    )]
    fn nav_status(&self) -> Result<String, String> {
        Ok(status_json(&self.lock()?.status()).to_string())
    }

    #[tool(
        description = "Give the goal up, and a mission in progress: the base stops on its next \
                       tick."
    )]
    fn nav_cancel(&self) -> Result<String, String> {
        let mut b = self.lock()?;
        b.cancel_mission();
        b.cancel();
        Ok(status_json(&b.status()).to_string())
    }

    #[tool(
        description = "Run the simulation for up to `seconds` (default 1, at most 120), stopping \
                       early when the goal is done or becomes blocked (then see nav_blocked). \
                       With no goal and no mission, time does not run. Reports how often the \
                       guard stopped, slowed or speed-limited the base, and the state after."
    )]
    fn step_sim(&self, Parameters(p): Parameters<StepParams>) -> Result<String, String> {
        let seconds = p.seconds.unwrap_or(1.0);
        if !(seconds > 0.0 && seconds <= MAX_STEP_S) {
            return Err(format!("seconds is above 0 and at most {MAX_STEP_S}"));
        }
        let r = self.lock()?.step(seconds);
        let mut v = json!({
            "ran_s": r3(r.ran_s),
            "guard_stops": r.stops,
            "last_stop": r.last_stop.map(|s| format!("{s:?}")),
            "guard_slowed": r.slowed,
            "limited": r.limited,
            "replans": r.replans,
            "contacts": r.contacts,
            "blocked": r.blocked,
            "status": status_json(&r.status),
        });
        if let Some(phase) = r.mission {
            let (phase, leg) = phase_parts(phase);
            v["mission"] = json!({ "phase": phase, "leg": leg });
        }
        Ok(v.to_string())
    }

    #[tool(description = "The named places: poses you can send the base to by name.")]
    fn places_list(&self) -> Result<String, String> {
        let places = self.places()?;
        let list: Vec<Value> = places.as_slice().iter().map(place_json).collect();
        Ok(json!({ "places": list }).to_string())
    }

    #[tool(
        description = "Name a pose, replacing a place of that name. Without x and y: where the \
                       base stands now."
    )]
    fn places_set(&self, Parameters(p): Parameters<PlaceSetParams>) -> Result<String, String> {
        let at = match (p.x, p.y) {
            (Some(x), Some(y)) => {
                let yaw = p.yaw_deg.unwrap_or(0.0);
                finite(&[x, y, yaw])?;
                pose(x, y, yaw)
            }
            (None, None) => {
                let mut here = self.lock()?.status().pose;
                if let Some(yaw) = p.yaw_deg {
                    finite(&[yaw])?;
                    here.theta_rad = yaw.to_radians();
                }
                here
            }
            _ => return Err("give x and y, or neither".into()),
        };
        let mut places = self.places()?;
        let replaced = places.find(&p.name).is_some();
        places
            .set(Place::at(&p.name, at))
            .map_err(|e| e.to_string())?;
        let set = places.find(&p.name).expect("just set");
        let mut v = place_json(set);
        v["replaced"] = json!(replaced);
        Ok(v.to_string())
    }

    #[tool(description = "Forget a named place.")]
    fn places_remove(&self, Parameters(p): Parameters<PlaceNameParams>) -> Result<String, String> {
        let removed = self.places()?.remove(&p.name);
        Ok(json!({ "removed": removed }).to_string())
    }

    #[tool(
        description = "Replace the named places with those in a JSON file (a bare name in the server's data directory): a list of {name, x_m, \
                       y_m, yaw_deg}."
    )]
    fn places_load(&self, Parameters(p): Parameters<PathParams>) -> Result<String, String> {
        let file = self.data_file(&p.path, &["json"])?;
        let text =
            std::fs::read_to_string(&file).map_err(|e| format!("cannot read {}: {e}", p.path))?;
        let loaded: Places = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.path))?;
        let n = loaded.len();
        *self.places()? = loaded;
        Ok(json!({ "places": n }).to_string())
    }

    #[tool(
        description = "Write the named places to a JSON file: a bare name such as places.json, in the server's data directory."
    )]
    fn places_save(&self, Parameters(p): Parameters<PathParams>) -> Result<String, String> {
        let places = self.places()?.clone();
        let text = serde_json::to_string_pretty(&places).map_err(|e| e.to_string())? + "\n";
        write_beside(&self.data_file(&p.path, &["json"])?, &text)?;
        Ok(json!({ "places": places.len(), "path": p.path }).to_string())
    }

    #[tool(
        description = "Visit places or poses in order, waiting dwell_s at each. Runs while \
                       step_sim runs. Replaces a mission in progress."
    )]
    fn mission_start(&self, Parameters(p): Parameters<MissionParamsIn>) -> Result<String, String> {
        if p.legs.len() > MAX_LEGS {
            return Err(format!(
                "{} legs is more than {MAX_LEGS}; split the mission",
                p.legs.len()
            ));
        }
        let mut legs = Vec::with_capacity(p.legs.len());
        for (i, l) in p.legs.iter().enumerate() {
            let (label, goal) = match (&l.place, l.x, l.y) {
                (Some(name), None, None) => (name.trim().to_string(), self.place_pose(name)?),
                (None, Some(x), Some(y)) => {
                    let yaw = l.yaw_deg.unwrap_or(0.0);
                    finite(&[x, y, yaw])?;
                    (format!("({x}, {y})"), pose(x, y, yaw))
                }
                _ => return Err(format!("leg {i}: give a place, or x and y")),
            };
            legs.push(Leg {
                label,
                goal,
                dwell_s: l.dwell_s.unwrap_or(0.0),
            });
        }
        let mut params = MissionParams::default();
        if let Some(r) = p.retries {
            params.retries = r;
        }
        if let Some(t) = p.leg_timeout_s {
            params.leg_timeout_s = t;
        }
        params.on_failure = match p.on_failure.as_deref() {
            None | Some("stop") => OnFailure::Stop,
            Some("skip") => OnFailure::Skip,
            Some(other) => return Err(format!("on_failure {other:?} is not stop or skip")),
        };
        let mission = Mission::new(legs, params)?;
        let mut b = self.lock()?;
        // Every goal is checked against the map as it is; the first is planned from here.
        for (i, leg) in mission.legs().iter().enumerate() {
            let checked = if i == 0 {
                b.check_goal(leg.goal).map(|_| ())
            } else {
                b.check_goal(leg.goal)
                    .map(|_| ())
                    .or_else(|r| match r.reason {
                        // A later leg is planned from the leg before it, not from here.
                        RefusalReason::Plan(_) => Ok(()),
                        _ => Err(r),
                    })
            };
            if let Err(r) = checked {
                return Err(format!("leg {i} ({}) {}", leg.label, refusal(&r)));
            }
        }
        let first = mission.legs()[0].clone();
        let n = mission.legs().len();
        b.start_mission(mission);
        let mut first_json = pose_json(first.goal);
        first_json["label"] = json!(first.label);
        Ok(json!({ "legs": n, "first": first_json }).to_string())
    }

    #[tool(
        description = "Where the mission is: the leg being driven, and how each finished leg \
                       ended."
    )]
    fn mission_status(&self) -> Result<String, String> {
        let b = self.lock()?;
        let Some(m) = b.mission() else {
            return Ok(
                json!({ "phase": "none", "leg": null, "legs": 0, "records": [] }).to_string(),
            );
        };
        let (phase, leg) = phase_parts(m.phase());
        let records: Vec<Value> = m
            .records()
            .iter()
            .map(|r| {
                let (end, reason) = leg_end_parts(r.end);
                json!({
                    "leg": r.leg,
                    "label": m.legs().get(r.leg).map(|l| l.label.as_str()),
                    "tries": r.tries,
                    "end": end,
                    "abort_reason": reason,
                })
            })
            .collect();
        Ok(
            json!({ "phase": phase, "leg": leg, "legs": m.legs().len(), "records": records })
                .to_string(),
        )
    }

    #[tool(description = "Stop the mission and the goal it is driving.")]
    fn mission_cancel(&self) -> Result<String, String> {
        let mut b = self.lock()?;
        if b.mission().is_none() {
            return Err("no mission has been started".into());
        }
        b.cancel_mission();
        let (phase, _) = phase_parts(b.mission().map_or(MissionPhase::Canceled, Mission::phase));
        Ok(json!({ "phase": phase }).to_string())
    }

    #[tool(
        description = "Why the base is not getting on, when the goal is blocked, and what can be \
                       done: reroute, wait, resume or abandon. Answer with resolve_blocked."
    )]
    fn nav_blocked(&self) -> Result<String, String> {
        let b = self.lock()?;
        Ok(match b.report() {
            None => json!({ "blocked": false }),
            Some(r) => report_json(&r),
        }
        .to_string())
    }

    #[tool(
        description = "Answer a blocked goal: reroute (take the way round offered), wait, resume \
                       (plan again to the same goal) or abandon. seq is the one nav_blocked \
                       gave; an old seq is refused."
    )]
    fn resolve_blocked(&self, Parameters(p): Parameters<ResolveParams>) -> Result<String, String> {
        let choice = choice_from_name(&p.choice).ok_or_else(|| {
            format!(
                "choice {:?} is not reroute, wait, resume or abandon",
                p.choice
            )
        })?;
        let mut b = self.lock()?;
        b.resolve(p.seq, choice).map_err(|e| e.to_string())?;
        Ok(status_json(&b.status()).to_string())
    }

    #[tool(
        description = "Set the speed zones, replacing any set before (empty clears): polygons \
                       inside which the base goes no faster than v_max (m/s). The guard applies \
                       the limit to every command."
    )]
    fn speed_zones_set(
        &self,
        Parameters(p): Parameters<SpeedZonesParams>,
    ) -> Result<String, String> {
        let zones = p
            .zones
            .into_iter()
            .map(|z| SpeedZone {
                polygon: z.polygon,
                v_max: z.v_max,
            })
            .collect();
        let mut b = self.lock()?;
        let revision = b.speed_zones().revision() + 1;
        let zones = SpeedZones::new(zones, revision).map_err(|e| e.to_string())?;
        let n = zones.zones().len();
        b.set_speed_zones(zones);
        Ok(json!({ "zones": n, "revision": revision }).to_string())
    }

    #[tool(
        description = "How well the base knows where it is: tracking, uncertain or lost, the \
                       correction in force and why the last scan was refused, if it was."
    )]
    fn localization_status(&self) -> Result<String, String> {
        let l = self.lock()?.localization();
        let (score, refusal) = match l.status.and_then(|s| s.last) {
            Some(Ok(score)) => (Some(r3(score)), None),
            Some(Err(why)) => (None, Some(why.name())),
            None => (None, None),
        };
        Ok(json!({
            "enabled": l.enabled,
            "quality": l.status.map(|s| s.quality.name()),
            "correction": pose_json(l.correction),
            "error_m": r3(l.error_m),
            "last_score": score,
            "last_refusal": refusal,
            "adopted": l.status.map_or(0, |s| s.adopted),
            "updates": l.status.map_or(0, |s| s.updates),
        })
        .to_string())
    }

    #[tool(
        description = "Simulator only: make the odometry misread distance (v_gain) and turns \
                       (w_gain) by that share, and choose whether scans correct it. From then on \
                       the stack drives on its believed pose."
    )]
    fn sim_set_slip(&self, Parameters(p): Parameters<SlipParams>) -> Result<String, String> {
        let slip = Slip {
            v_gain: p.v_gain.unwrap_or(0.0),
            w_gain: p.w_gain.unwrap_or(0.0),
            ..Slip::default()
        };
        let localize = p.localize.unwrap_or(true);
        self.lock()?.set_slip(slip, localize)?;
        Ok(json!({
            "slip": { "v_gain": slip.v_gain, "w_gain": slip.w_gain },
            "localize": localize,
        })
        .to_string())
    }
}

#[tool_handler(
    name = "nav-mcp",
    version = "0.3.0",
    instructions = "A navigation stack on a simulated base. Typical order: load_map, map_view, \
        preview_goal, nav_goto_pose (or places_set then nav_goto_place, or mission_start), then \
        step_sim and nav_status until the state is Succeeded or Aborted. When step_sim stops \
        with blocked true, read nav_blocked and answer with resolve_blocked. Time stands still \
        between step_sim calls. The base moves only toward a pose goal the stack accepts, and \
        the guard stops any command that would reach an obstacle and holds it to speed zones; \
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
        "blocked": s.blocked,
        "cause": s.cause.map(BlockCause::name),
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

/// The planner's refusal `e` as a [`GoalRefusal`], with no nearest free spot.
fn plan_refusal(e: PlanError) -> GoalRefusal {
    GoalRefusal {
        reason: RefusalReason::Plan(e),
        nearest_free: None,
    }
}

/// A refusal as the tools report it: the reason's name, a sentence, the nearest free spot, and
/// for a planner refusal its stable code and variant name.
fn refusal_json(r: &GoalRefusal) -> Value {
    let (why, code, name) = match r.reason {
        RefusalReason::Plan(e) => (
            plan_why(e).to_string(),
            Some(e as u8),
            Some(format!("{e:?}")),
        ),
        reason => (
            GoalRefusal {
                reason,
                nearest_free: None,
            }
            .to_string(),
            None,
            None,
        ),
    };
    json!({
        "reason": r.reason.name(),
        "why": why,
        "nearest_free": r.nearest_free.map(|(x, y)| [r3(x), r3(y)]),
        "code": code,
        "name": name,
    })
}

/// A refusal as a tool error, which says nothing moved.
fn refusal(r: &GoalRefusal) -> String {
    format!("refused, nothing moves: {}", refusal_json(r))
}

fn place_json(p: &Place) -> Value {
    json!({ "name": p.name, "x": r3(p.x_m), "y": r3(p.y_m), "yaw_deg": r3(p.yaw_deg) })
}

/// Write `text` to a file beside `path`, then rename it over `path`: a reader sees the file before
/// the write or after it, never half of one.
fn write_beside(path: &Path, text: &str) -> Result<(), String> {
    let name = path
        .file_name()
        .ok_or_else(|| format!("{} names no file", path.display()))?;
    let mut tmp_name = std::ffi::OsString::from(".");
    tmp_name.push(name);
    tmp_name.push(".tmp");
    let tmp = path.with_file_name(tmp_name);
    let cannot = |e: std::io::Error| format!("cannot write {}: {e}", tmp.display());
    // A temporary file left from before, or a link planted under its name, goes first (a link
    // itself, never what it points at); a new file is then created, which never follows a link.
    if let Err(e) = std::fs::remove_file(&tmp)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        return Err(cannot(e));
    }
    let written = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .and_then(|mut f| std::io::Write::write_all(&mut f, text.as_bytes()));
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(cannot(e));
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("cannot write {}: {e}", path.display())
    })
}

/// `(phase, leg)` of a mission.
fn phase_parts(p: MissionPhase) -> (&'static str, Option<usize>) {
    match p {
        MissionPhase::Idle => ("idle", None),
        MissionPhase::Driving { leg } => ("driving", Some(leg)),
        MissionPhase::Dwelling { leg } => ("dwelling", Some(leg)),
        MissionPhase::Done => ("done", None),
        MissionPhase::Failed { leg } => ("failed", Some(leg)),
        MissionPhase::Canceled => ("canceled", None),
    }
}

/// `(end, abort reason)` of a finished leg.
fn leg_end_parts(e: LegEnd) -> (&'static str, Option<String>) {
    match e {
        LegEnd::Reached => ("reached", None),
        LegEnd::Aborted(r) => ("aborted", Some(format!("{r:?}"))),
        LegEnd::TimedOut => ("timed_out", None),
        LegEnd::Canceled => ("canceled", None),
    }
}

/// The report of a blocked goal, as `nav_blocked` returns it.
fn report_json(r: &BlockedReport) -> Value {
    let stop_reason = match r.cause {
        BlockCause::GuardHeld(s) => Some(format!("{s:?}")),
        _ => None,
    };
    let options: Vec<Value> = r
        .options
        .iter()
        .filter_map(|o| {
            let choice = choice_name(o.choice)?;
            let re = o.reroute.as_ref();
            Some(json!({
                "choice": choice,
                "feasible": o.feasible,
                "extra_m": re.map(|r| r3(r.extra_m)),
                "extra_s": re.map(|r| r3(r.extra_s)),
                "unknown_m": re.map(|r| r3(r.unknown_m)),
            }))
        })
        .collect();
    json!({
        "blocked": true,
        "seq": r.seq,
        "cause": r.cause.name(),
        "stop_reason": stop_reason,
        "at": pose_json(r.at),
        "blocked_at": r.blocked_at.map(|(x, y)| [r3(x), r3(y)]),
        "since_s": r3(r.since_ns as f64 * 1e-9),
        "options": options,
    })
}

/// A sentence for each planner refusal.
fn plan_why(e: PlanError) -> &'static str {
    match e {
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
    }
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
