---
name: nav-arch
description: Use when you need the map of the nav-rs workspace: which crate or module owns what, the data flow from grid to base command, feature flags, and how Nav2 concepts map to modules.
---

# nav-rs architecture

Crates: `nav-rs` (the stack; at its root Pose2 and its frame algebra, Twist2, Grid, cell constants)
<- `nav-odometry` (kinematics, dead reckoning); `nav-py` sits on top. The MCP server is
`nav_rs::mcp` and the binary `nav-mcp`, behind nav-rs's `mcp` feature.

Flow: grid (`Grid<i8>` logits) -> `denoise`/`zones` -> `costmap` (`Grid<u8>`) -> crop -> `planner`
-> `controller` (`follow` RPP, `follow_legs`, `follow_curve` or `mppi`) -> `guard` -> `mux` -> base. The `navigator` sits between
the goal state machine and the controller (asks for plans, proposes the twist, reads the guard's
verdict back); `goals` checks a goal before it is planned and sequences missions; `mapping` and
`localize` turn range scans into a grid and a pose correction. `sim` runs the whole loop, plain
or through the navigator.

Where things live in `crates/nav-rs/src`: `planner/` (`mod.rs` the `Planner` trait and
`PlanError`, `astar.rs` A* and its collision checks, `turning.rs`, `spin.rs` (and `spin/`)
over cells and headings, `zones.rs`, `check.rs` path checks), `mppi/` (`params.rs`, `rollout.rs`, `cost.rs`, `pool.rs`, `follower.rs`), `guard.rs`
(tests in `guard/tests.rs` and `guard/speed_tests.rs`), `check.rs` (crate-private: the checks the
parameter `validate` methods share; not `planner/check.rs`), `state.rs` goal lifecycle,
`navigator/` goal supervision and recovery, `goals/` (`check_goal`, `places.rs`, `mission.rs`),
`behaviors.rs` guarded relative move, `blocked/` what blocks a path, `explore/` frontiers,
grid queries and the `Explorer`, `mapping.rs`, `localize.rs`, `zones.rs` keep-out and speed
zones (`zones/`:
`geometry.rs` polygon geometry, `raster.rs` rasterising, painting and clipping, `speed.rs`
`SpeedZones`, `tests.rs`), `sim.rs` the closed loop.

Runnable entry points: `crates/nav-rs/examples/` (`quickstart`, `bring_your_own_loop`,
`custom_controller`, `keepout_zones`, `explore`, `navigator_recovery`, `mission`, `localize_slip`,
`mppi_bench`) and
`crates/nav-odometry/examples/wheel_odometry.rs`. Each crate has a `README.md`.

Features: `parallel` (default, MPPI helper threads), `serde` (additive), `mcp` (the MCP server
in `src/mcp/` and `src/bin/nav-mcp.rs`; the only code with rmcp, tokio, files or the environment).

Read `docs/architecture.md` for the full table and the Nav2 concept mapping. Module paths are
stable; check `CHANGELOG.md` before assuming an old item still exists.
