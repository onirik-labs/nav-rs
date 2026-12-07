# Working with nav-rs as an agent

Three surfaces: the MCP server (drive a simulated robot), the skills (how to change the repo) and
`AGENTS.md` (the short briefing). `llms.txt` indexes the docs.

## MCP server

`nav-mcp` speaks MCP over stdio and talks to a `NavBackend` trait (grid, pose, send goal, status,
cancel). It ships one backend, the kinematic simulator in `nav_rs::sim`, on a synthetic or loaded
map. The binary is `nav-mcp` (`cargo run -p nav-mcp`, no flags); a session starts on the `empty`
room. `load_map` takes `empty`, `wall` (no way round it) or `doorway` (a 1.4 m gap), or the path of a
`.pgm` image (with `resolution_m` and `origin`) or a `.json` occupancy grid (`width`, `height`,
`resolution`, `origin`, `data`, -1 unknown, above 50 occupied), at most 25 million cells. `set_keepouts` paints discs as
occupied floor, so the planner and the guard both honour them. Time stands still between `step_sim`
calls, and with no goal held it does not run at all.

Suggested tool order:

1. `load_map`, then `map_view` to see the world.
2. `robot_state` for pose and status.
3. `frontiers`, `nearest_free`, `is_route_clear`, `preview_goal` and `plan_path` to think; none moves the robot.
4. `set_keepouts` to forbid regions.
5. `nav_goto_pose`, then `step_sim` and `nav_status` until `Succeeded` or an abort; `nav_cancel` to stop.

Invariant: every motion goes through `guard`. There is no raw-twist tool, and a goal behind a wall
is refused at planning time.

[`crates/nav-mcp/README.md`](../crates/nav-mcp/README.md) has each tool's arguments and reply, a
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
