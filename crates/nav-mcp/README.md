# nav-mcp

A Model Context Protocol server, over stdio, that lets an agent drive a simulated mobile base with
the nav-rs stack: load a map, look at it, plan and preview goals, send the base to a pose and run
the simulation until it gets there.

No robot is attached: the base lives in nav-rs's kinematic simulator. Every motion is a pose goal
that the planner has to accept, and the guard judges every twist on the way. There is no velocity
tool, so an agent cannot command a raw twist.

## Run

```sh
cargo run --release -p nav-mcp
```

The server takes no flags and starts on the `empty` room. An MCP client starts it as a child
process; a generic client configuration:

```json
{
  "mcpServers": {
    "nav": {
      "command": "cargo",
      "args": ["run", "--release", "--manifest-path", "/path/to/nav-rs/Cargo.toml", "-p", "nav-mcp"]
    }
  }
}
```

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `load_map` | `map`; optional `resolution_m`, `origin`, `start` | the map's extent and the start pose; the base at rest, no goal, no keep-outs |
| `map_view` | optional `radius_m` (1 to 8, default 4) | the map round the base as text, one character per 0.25 m |
| `robot_state` | none | the base's pose, the map's extent, the keep-outs set and the simulated time |
| `plan_path` | `x`, `y`, optional `yaw_deg` | a path's length, its metres over unknown space and its waypoints, or the planner's refusal; nothing moves |
| `preview_goal` | `x`, `y`, optional `yaw_deg` | whether `nav_goto_pose` would take the goal, and by what path; a refusal names its reason and, when the target is not clear floor, the nearest point that is |
| `is_route_clear` | optional `x`, `y`, `yaw_deg` | whether a route is free for the base's outline: to the given goal, or the path being followed |
| `frontiers` | optional `min_cells` (default 5) | observed free floor beside unseen space, nearest first, each with a reachable goal |
| `nearest_free` | `x`, `y`, optional `reach_m` (up to 8, default 1.5) | the nearest point observed free with the base's clearance round it, or null |
| `set_keepouts` | `circles`, each `x`, `y`, `r` | the number of keep-out discs set; an empty list clears them |
| `nav_goto_pose` | `x`, `y`, optional `yaw_deg` | the goal accepted and the state, or a refusal; a new goal preempts the one held |
| `nav_status` | none | the state (`Idle`, `Following`, `Succeeded`, `Canceled`, `Aborted` with its reason), the goal, the path left and the pose |
| `nav_cancel` | none | the status after giving the goal up; the base stops on its next tick |
| `step_sim` | optional `seconds` (above 0, at most 120, default 1) | the time run, how often the guard stopped or slowed the base, replans, contacts, and the status after |

Time stands still between `step_sim` calls, and with no goal held it does not run at all.

## Maps

`load_map` takes one of:

- a synthetic room by name, each an 8 m square at 5 cm cells with the base at (-2, 0) facing +x:
  `empty` (open floor), `wall` (a wall across the room at x = 0, no way round it) or `doorway`
  (the same wall with a 1.4 m gap);
- the path of a `.pgm` image: dark occupied, light free, grey unknown, the first row at the top;
- the path of a `.json` occupancy grid with `width`, `height`, `resolution`, `origin` (x and y)
  and `data`, row-major from the lower-left cell, -1 unknown, above 50 occupied.

## A session

What `crates/nav-mcp/tests/stdio.rs` drives through the server:

| Call | The reply shows |
|---|---|
| `load_map {"map": "doorway"}` | the map's extent and the start pose, `start.x` of -2.0 |
| `plan_path {"x": 2.0, "y": 0.0, "yaw_deg": 0.0}` | `length_m` of at least 4, and `unknown_m` of 0 |
| `preview_goal` with the same goal | `accepted: true` |
| `nav_goto_pose` with the same goal | `state: "Following"` |
| `step_sim {"seconds": 5.0}`, repeated | `ran_s`, `contacts: 0` and the `status` |
| `nav_status {}` | `state: "Succeeded"` |
| on the `wall` map, `nav_goto_pose {"x": 2.0, "y": 0.0}` | a refusal that names `NoPath` and says nothing moves; `preview_goal` gives `accepted: false` with `refusal.name: "NoPath"` |

A similar session as a client sees it: each tool's arguments, then the text of its reply (an error
reply marked `isError`).

```text
call  load_map {"map": "doorway"}
reply {"height":160,"origin":[-4.0,-4.0],"resolution_m":0.05,"start":{"x":-2.0,"y":0.0,"yaw_deg":0.0},"width":160}
call  preview_goal {"x": 2.0, "y": 0.0, "yaw_deg": 0.0}
reply {"accepted":true,"plan":{"length_m":4.0,"unknown_m":0.0,"waypoints":[[-2.0,0.0],[2.0,0.0]]}}
call  nav_goto_pose {"x": 2.0, "y": 0.0, "yaw_deg": 0.0}
reply {"accepted":true,"path_length_m":4.0,"state":"Following"}
call  step_sim {"seconds": 60.0}
reply {"contacts":0,"guard_slowed":0,"guard_stops":0,"last_stop":null,"ran_s":14.9,"replans":0,
       "status":{"abort_reason":null,"goal":{"x":2.0,"y":0.0,"yaw_deg":0.0},"path_left_m":0.079,
       "pose":{"x":1.921,"y":0.0,"yaw_deg":0.0},"state":"Succeeded","time_s":14.9}}
call  load_map {"map": "wall"}
reply {"height":160,"origin":[-4.0,-4.0],"resolution_m":0.05,"start":{"x":-2.0,"y":0.0,"yaw_deg":0.0},"width":160}
call  nav_goto_pose {"x": 2.0, "y": 0.0}
reply (isError) refused, nothing moves: {"code":5,"name":"NoPath","why":"no route: the goal is walled off from the base"}
```

`step_sim` stops early once the goal is no longer being worked on: 14.9 simulated seconds of the
60 asked for.

## Frame

Metres; +x right and +y up when the map is drawn north up; yaw in degrees, counter-clockwise from
+x. The server states this in its own instructions to the client.

## A real base behind the same tools

The tools talk to a `NavBackend` trait, not to the simulator directly. The backend has no
velocity command either: it loads a map, plans, checks a path, sets keep-outs, takes a goal, cancels
it and runs. The simulator is one implementation. A robot's would plan with the same stack, take
its map and pose from the robot, and send the guarded twists to the base, so an agent sees the same
tools whether the base is simulated or real.

## More

- The workspace README at the repository root: the stack, the Python bindings, the other crates.
- `docs/agents.md`: MCP, skills and agent instructions in this repository.
- Licence: Apache-2.0.
