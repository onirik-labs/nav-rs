---
name: nav-mcp-use
description: Use when starting or driving the nav-rs MCP server: how to launch it, the order to call tools, and the invariant that every motion is guarded.
---

# nav-mcp

Start (stdio, no flags): `cargo run -p nav-mcp`. Register it in your MCP client as a stdio command.
The session starts on the `empty` room; `load_map` takes `empty`, `wall`, `doorway`, or a `.pgm` or
`.json` grid path. Time runs only under `step_sim`.

Tools: `load_map`, `map_view`, `robot_state`, `plan_path`, `preview_goal`, `is_route_clear`,
`frontiers`, `nearest_free`, `set_keepouts`, `nav_goto_pose`, `nav_status`, `nav_cancel`, `step_sim`.

Order: `load_map` -> `map_view` -> `robot_state` -> inspect with `frontiers`, `nearest_free`,
`is_route_clear`, `preview_goal`, `plan_path` -> `set_keepouts` if needed -> `nav_goto_pose` ->
`step_sim` and `nav_status` until `Succeeded` -> `nav_cancel` to abandon.

Invariant: there is no raw-twist tool; every motion is guarded. A goal behind a wall is refused. If
you add a tool, it must not move the robot except through the guarded goal path.

Each tool's arguments and reply, a client configuration and a sample session:
`crates/nav-mcp/README.md`.
