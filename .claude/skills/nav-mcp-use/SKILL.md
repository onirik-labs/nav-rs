---
name: nav-mcp-use
description: Use when starting or driving the nav-rs MCP server: how to launch it, the order to call tools, and the invariant that every motion is guarded.
---

# nav-mcp

Start (stdio, no flags): `nav-mcp`, from `cargo install nav-rs --features mcp` or
`pip install pynav-rs`; from a checkout `cargo run --release -p nav-rs --features mcp --bin nav-mcp`.
Register it in your MCP client as a stdio command.
The session starts on the `empty` room; `load_map` takes `empty`, `wall`, `doorway`, `rooms` (the
one a scan can be localised in), or a `.pgm` or `.json` grid file named bare, in the directory `NAV_MCP_DATA_DIR` names. Time runs only under
`step_sim`, and only while a goal or a mission is in progress.

Tools: `load_map`, `map_view`, `robot_state`, `plan_path`, `preview_goal`, `is_route_clear`,
`frontiers`, `nearest_free`, `set_keepouts`, `speed_zones_set`, `nav_goto_pose`,
`nav_goto_place`, `nav_status`, `nav_cancel`, `nav_blocked`, `resolve_blocked`, `places_list`,
`places_set`, `places_remove`, `places_load`, `places_save`, `mission_start`, `mission_status`,
`mission_cancel`, `step_sim`, `sim_set_slip`, `localization_status`.

Order: `load_map` -> `map_view` -> `robot_state` -> inspect with `frontiers`, `nearest_free`,
`is_route_clear`, `preview_goal`, `plan_path` -> `set_keepouts` / `speed_zones_set` if needed ->
`nav_goto_pose`, `nav_goto_place` or `mission_start` -> `step_sim` and `nav_status` until
`Succeeded` -> `nav_cancel` to abandon. When `step_sim` returns `blocked: true`: `nav_blocked`,
then `resolve_blocked` with its `seq` and `reroute`, `wait`, `resume` or `abandon`.

Invariant: there is no raw-twist tool; every motion is guarded. A goal that cannot be reached is
refused before anything moves: `refused, nothing moves: {json}` with `reason`, `why` and
`nearest_free`. If you add a tool, it must not move the robot except through the guarded goal
path, and the test `the_tools_are_the_listed_ones_and_none_takes_a_velocity` lists it.

Each tool's arguments and reply, a client configuration and a sample session:
`crates/nav-rs/MCP.md`. The code is `crates/nav-rs/src/mcp/`; the stdio tests are
`crates/nav-rs/tests/mcp_stdio.rs` (`cargo test -p nav-rs --features mcp --test mcp_stdio`).
