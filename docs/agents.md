# Working with nav-rs as an agent

Three surfaces: the MCP server (drive a simulated robot), the skills (how to change the repo) and
`AGENTS.md` (the short briefing). `llms.txt` indexes the docs.

## MCP server

`nav-mcp` speaks MCP over stdio and talks to a `NavBackend` trait (map, plan, check a goal, send a
goal, status, cancel, blocked reports, speed zones, missions, slip and localisation). It ships one
backend, the kinematic simulator in `nav_rs::sim`, running through the navigator with
`OnBlock::Ask`, on a synthetic or loaded map. The binary is `nav-mcp`, behind nav-rs's `mcp` feature
(`cargo install nav-rs --features mcp`, or `pip install pynav-rs`; from a checkout
`cargo run --release -p nav-rs --features mcp --bin nav-mcp`; no flags); a session starts on the
`empty` room. `load_map` takes `empty`, `wall` (no way round it),
`doorway` (a 1.4 m gap) or `rooms` (two rooms with walls all round, the map a scan can be
localised in), or the file name, in the directory `NAV_MCP_DATA_DIR` names, of a `.pgm` image (with `resolution_m` and `origin`) or a `.json`
occupancy grid (`width`, `height`, `resolution`, `origin`, `data`, -1 unknown, above 50
occupied), at most 25 million cells. `set_keepouts` paints discs as occupied floor, so the
planner and the guard both honour them; `speed_zones_set` gives polygons a top speed the guard
holds every command to. Time stands still between `step_sim` calls, and with no goal held and no
mission in progress it does not run at all.

Suggested tool order:

1. `load_map`, then `map_view` to see the world.
2. `robot_state` for pose and status.
3. `frontiers`, `nearest_free`, `is_route_clear`, `preview_goal` and `plan_path` to think; none
   moves the robot.
4. `set_keepouts` to forbid regions, `speed_zones_set` to slow the base in others.
5. `places_set` to name poses (`places_save` and `places_load` keep them in a file).
6. `nav_goto_pose` or `nav_goto_place` (or `mission_start` for several in order), then
   `step_sim` and `nav_status` until `Succeeded` or an abort; `nav_cancel` to stop.
7. When `step_sim` comes back with `blocked: true`: `nav_blocked` says why and what can be done,
   and `resolve_blocked` answers with `reroute`, `wait`, `resume` or `abandon`, quoting its `seq`.
8. In the simulator, `sim_set_slip` makes the odometry drift and `localization_status` says how
   well scans keep the pose.

Invariants: every motion goes through `guard`; the navigator proposes, the guard disposes. There
is no raw-twist tool. A goal that cannot be reached is refused before anything moves, with its
reason and the nearest free spot, as a tool error reading `refused, nothing moves: {json}`.

[`crates/nav-rs/MCP.md`](../crates/nav-rs/MCP.md) has each tool's arguments and reply, a
client configuration and a sample session.

## Skills

Under `.claude/skills/`, one directory per skill with a `SKILL.md`:

| Skill | Use it to |
|---|---|
| `nav-arch` | learn the crate map and data flow |
| `nav-gates` | run the checks a change must pass |
| `nav-add-planner` | add a `Planner` |
| `nav-add-controller` | add a `Controller` |
| `nav-python` | build and test the Python module |
| `nav-mcp-use` | run and use the MCP server |
| `nav-safety` | change anything near `guard` |

## AGENTS.md

Layout, build and test commands, invariants and the recipes for adding a planner or controller.
`CLAUDE.md` is a one-line pointer to it. [`llms.txt`](../llms.txt) lists the docs, the crate
READMEs and the examples.
