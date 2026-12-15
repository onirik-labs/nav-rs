# The MCP server: `nav-mcp`

nav-rs's `mcp` feature (off by default): the module `nav_rs::mcp` and the binary `nav-mcp`, a
Model Context Protocol server, over stdio, that lets an agent drive a simulated mobile base with
the nav-rs stack: load a map, look at it, plan and preview goals, name places, send the base to a
pose, a place or a sequence of them, answer a goal that is blocked, and run the simulation until
it gets there.

No robot is attached: the base lives in nav-rs's kinematic simulator, which runs through the
navigator with `OnBlock::Ask`: a goal the navigator cannot recover comes back to the agent
instead of the base standing against what blocks it. Every motion is a pose goal that the stack
has to accept, and the guard judges every twist on the way. There is no velocity tool, so an
agent cannot command a raw twist.

## Run

```sh
cargo install nav-rs --features mcp     # or: pip install pynav-rs (every wheel carries it)
nav-mcp
```

From a checkout: `cargo run --release -p nav-rs --features mcp --bin nav-mcp`. In Rust,
`nav_rs::mcp::serve_stdio()` runs the same server in the calling process; in Python,
`nav_rs.mcp.serve()`.

The server takes no flags and starts on the `empty` room. An MCP client starts it as a child
process; a generic client configuration:

```json
{
  "mcpServers": {
    "nav": {
      "command": "nav-mcp"
    }
  }
}
```

From a checkout, the command is `cargo` with the arguments `["run", "--release",
"--manifest-path", "/path/to/nav-rs/Cargo.toml", "-p", "nav-rs", "--features", "mcp", "--bin",
"nav-mcp"]`.

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `load_map` | `map`; optional `resolution_m`, `origin`, `start` | the map's extent and the start pose; the base at rest, no goal, no keep-outs, no speed zones, no mission, no slip (named places are kept) |
| `map_view` | optional `radius_m` (1 to 8, default 4) | the map round the base as text, one character per 0.25 m |
| `robot_state` | none | the base's pose, the map's extent, the keep-outs set and the simulated time |
| `plan_path` | `x`, `y`, optional `yaw_deg` | a path's length, its metres over unknown space and its waypoints, or the planner's refusal; nothing moves |
| `preview_goal` | `x`, `y`, optional `yaw_deg` | whether `nav_goto_pose` would take the goal, and by what path; a refusal names its reason and the nearest free spot |
| `is_route_clear` | optional `x`, `y`, `yaw_deg` | whether a route is free for the base's outline: to the given goal, or the path being followed |
| `frontiers` | optional `min_cells` (default 5) | observed free floor beside unseen space, nearest first, each with a reachable goal and its nearest cell |
| `nearest_free` | `x`, `y`, optional `reach_m` (up to 8, default 1.5) | the nearest point observed free with the base's clearance round it, or null |
| `set_keepouts` | `circles` (at most 32), each `x`, `y`, `r` | the number of keep-out discs set; an empty list clears them; a longer list is refused |
| `speed_zones_set` | `zones`, each `polygon` (`[[x, y], ...]`) and `v_max` (m/s) | the number of zones and their revision; the guard holds every command to the limit; an empty list clears them |
| `nav_goto_pose` | `x`, `y`, optional `yaw_deg` | the goal accepted and the state, or a refusal; a new goal preempts the one held and ends a mission, and so does a refused one |
| `nav_goto_place` | `name` | as `nav_goto_pose`, to a named place |
| `nav_status` | none | the state (`Idle`, `Planning`, `Following`, `Blocked`, `Succeeded`, `Canceled`, `Aborted` with its reason), `blocked`, the `cause` being recovered from, the goal, the path left and the pose |
| `nav_cancel` | none | the status after giving the goal (and a mission) up; the base stops on its next tick |
| `nav_blocked` | none | `{"blocked": false}`, or the report of a blocked goal: `seq`, `cause`, `stop_reason`, `at`, `blocked_at`, `since_s` and the `options` (`reroute`, `wait`, `resume`, `abandon`) with whether each is feasible and what a reroute costs |
| `resolve_blocked` | `seq`, `choice` | the status after the answer; an old `seq` or an infeasible choice is refused |
| `places_list` | none | the named places |
| `places_set` | `name`, optional `x`, `y`, `yaw_deg` | the place set (where the base stands without `x` and `y`) and whether it replaced one |
| `places_remove` | `name` | whether there was such a place |
| `places_load` | `path` (a bare file name) | the number of places read from a JSON file, a list of `{name, x_m, y_m, yaw_deg}`; they replace the ones held |
| `places_save` | `path` (a bare file name) | the number of places written, in the same format, beside the file and then renamed over it |
| `mission_start` | `legs` (at most 24, each `place`, or `x`, `y`, `yaw_deg`; optional `dwell_s`), optional `retries`, `leg_timeout_s`, `on_failure` (`stop` or `skip`) | the number of legs and the first; every leg is checked first and a refusal starts nothing |
| `mission_status` | none | the phase, the leg being driven, and how each finished leg ended |
| `mission_cancel` | none | the phase after stopping the mission and the goal it drives |
| `step_sim` | optional `seconds` (above 0, at most 120, default 1) | the time run, how often the guard stopped, slowed or limited the base, replans, contacts, whether the goal became blocked, the mission's phase, and the status after |
| `sim_set_slip` | optional `v_gain`, `w_gain` (each over -1 and at most 1), `localize` (default true) | the slip set; from then on the stack drives on the pose it believes, corrected by scans when `localize` is true. A map with too few walls to match against is refused |
| `localization_status` | none | whether scans correct the odometry, the quality (`tracking`, `uncertain`, `lost`), the correction, the error from the true pose, the last score or refusal, and the counts |

Time stands still between `step_sim` calls, and with no goal held and no mission in progress it
does not run at all. `step_sim` stops early when the goal is done or becomes blocked.

## Refusals

A goal is checked before it is planned (`goals::check_goal`): a pose or a map missing or stale,
the goal off the map or too far, inside a keep-out, an occupied cell or unseen floor within the
outline's reach. Then the planner may refuse it. Either way the tool error reads
`refused, nothing moves: {json}` with

```json
{"reason": "occupied", "why": "the goal is occupied: ...", "nearest_free": [x, y],
 "code": null, "name": null}
```

`reason` is the refusal's name (`occupied`, `unknown`, `off_map`, `in_keepout`, ..., or `plan_`
and the planner's refusal, such as `plan_no_path`); `code` and `name` are the planner's stable
code and variant name, for a planner refusal only. A refused goal is not sent, and a goal held
stops.

## Maps

`load_map` takes one of:

- a synthetic room by name, each an 8 m square at 5 cm cells with the base at (-2, 0) facing +x:
  `empty` (open floor), `wall` (a wall across the room at x = 0, no way round it) or `doorway`
  (the same wall with a 1.4 m gap); or `rooms`, two rooms joined by a doorway with walls all
  round and the base at (-2.5, -2) facing +y, the one map of the four a scan can be localised in;
- the file name of a `.pgm` image in the data directory (see below): dark occupied, light free, grey unknown, the first row at the top;
- the file name of a `.json` occupancy grid in the data directory, with `width`, `height`, `resolution`, `origin` (x and y)
  and `data`, row-major from the lower-left cell, -1 unknown, above 50 occupied.

## Files

The file tools (`places_load`, `places_save`, and a map file in `load_map`) are off unless the
server starts with `NAV_MCP_DATA_DIR` set to a directory. They then take a bare file name in that
directory (`places.json`, `site.pgm`): no directory part, no leading dot, the expected extension,
and no symbolic link. An agent's arguments can come from anything it has read, so no tool takes
a path.

## A session

What `crates/nav-rs/tests/mcp_stdio.rs` drives through the server:

| Session | The replies show |
|---|---|
| the `doorway` map, `plan_path`, `preview_goal`, `nav_goto_pose` to (2, 0), `step_sim` repeated | a plan of at least 4 m with no unknown metres, the goal accepted, `contacts: 0`, then `Succeeded` |
| the `wall` map, `nav_goto_pose` to (2, 0) | a refusal with `reason: "plan_no_path"` and `name: "NoPath"`; nothing moves |
| a goal on the wall | `reason: "occupied"` and a `nearest_free` spot |
| `places_set`, `places_list`, `nav_goto_place` | the place driven to by name; an unknown name lists the places |
| a keep-out dropped over the doorway while the base drives to it | `step_sim` stops with `blocked: true`; `nav_blocked` lists the four choices; an old `seq` is refused; `abandon` ends `Aborted` with `GivenUp` |
| a speed zone over the room | `limited` above 0 and less ground covered in the same time |
| a two-leg `mission_start` | the mission `done`, both legs `reached` |
| `sim_set_slip` on `empty`, then on `rooms` with `w_gain: 0.1` | refused on the empty room; `tracking`, a correction adopted and the error under 0.15 m after a drive with a turn |

A session as a client sees it: each tool's arguments, then the text of its reply (an error reply
marked `isError`).

```text
call  load_map {"map": "doorway"}
reply {"height":160,"origin":[-4.0,-4.0],"resolution_m":0.05,"start":{"x":-2.0,"y":0.0,"yaw_deg":0.0},"width":160}
call  places_set {"name": "desk", "x": 2.0, "y": 0.0}
reply {"name":"desk","replaced":false,"x":2.0,"y":0.0,"yaw_deg":0.0}
call  preview_goal {"x": 0.0, "y": 0.9}
reply {"accepted":false,"nearest_free":[-0.475,0.875],"refusal":{"code":null,"name":null,
       "nearest_free":[-0.475,0.875],"reason":"occupied","why":"the goal is occupied: an obstacle
       at (-0.02, 0.88) is within the base's reach"}}
call  nav_goto_place {"name": "desk"}
reply {"accepted":true,"path_length_m":4.0,"place":"desk","state":"Following"}
call  step_sim {"seconds": 2.0}
reply {"blocked":false,"contacts":0,"guard_slowed":0,"guard_stops":0,"last_stop":null,"limited":0,
       "ran_s":2.0,"replans":0,"status":{...,"state":"Following","time_s":2.0}}
call  set_keepouts {"circles": [{"x": 0.0, "y": 0.0, "r": 0.9}]}
reply {"keepouts":1}
call  step_sim {"seconds": 60.0}
reply {"blocked":true,"contacts":0,...,"ran_s":0.65,"status":{"blocked":true,"cause":"path_blocked",
       ...,"state":"Blocked","time_s":2.65}}
call  nav_blocked {}
reply {"at":{"x":-1.449,"y":0.0,"yaw_deg":0.0},"blocked":true,"blocked_at":[-1.299,0.0],
       "cause":"path_blocked","options":[{"choice":"reroute","feasible":false,...},
       {"choice":"wait","feasible":true,...},{"choice":"resume","feasible":true,...},
       {"choice":"abandon","feasible":true,...}],"seq":1,"since_s":2.6,"stop_reason":null}
call  resolve_blocked {"seq": 1, "choice": "abandon"}
reply {"abort_reason":"GivenUp","blocked":false,...,"state":"Aborted","time_s":2.65}
```

The keep-out shuts the only way through, so no reroute is feasible: `step_sim` stops 0.65
simulated seconds into the 60 asked for, when the goal becomes blocked, and the agent decides.

## Frame

Metres; +x right and +y up when the map is drawn north up; yaw in degrees, counter-clockwise from
+x. The server states this in its own instructions to the client.

## A real base behind the same tools

The tools talk to a `NavBackend` trait, not to the simulator directly. The backend has no
velocity command either: it loads a map, plans and checks goals, checks a path, sets keep-outs
and speed zones, takes a goal, cancels it, reports and resolves a blocked goal, runs a mission and
runs the loop. The simulator is one implementation. A robot's would plan with the same stack, take
its map and pose from the robot, and send the guarded twists to the base, so an agent sees the same
tools whether the base is simulated or real.

## More

- The workspace README at the repository root: the stack, the Python bindings, the other crates.
- `docs/agents.md`: MCP, skills and agent instructions in this repository.
- Licence: Apache-2.0.
