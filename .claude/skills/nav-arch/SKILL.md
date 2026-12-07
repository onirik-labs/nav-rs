---
name: nav-arch
description: Use when you need the map of the nav-rs workspace: which crate or module owns what, the data flow from grid to base command, feature flags, and how Nav2 concepts map to modules.
---

# nav-rs architecture

Crates: `nav-core` (Pose2, Twist2, Grid, cell constants) <- `nav-rs` (the stack) and
`nav-odometry` (kinematics, dead reckoning); `nav-py` and `nav-mcp` sit on top.

Flow: grid (`Grid<i8>` logits) -> `denoise`/`zones` -> `costmap` (`Grid<u8>`) -> crop -> `planner`
-> `controller` (`follow` RPP or `mppi`) -> `guard` -> `mux` -> base. `sim` runs the whole loop.

Where things live in `crates/nav-rs/src`: `planner/` (`mod.rs` the `Planner` trait and
`PlanError`, `astar.rs` A* and its collision checks, `turning.rs`, `zones.rs`, `check.rs` path
checks), `mppi/` (`params.rs`, `rollout.rs`, `cost.rs`, `pool.rs`, `follower.rs`), `guard.rs`,
`state.rs` goal lifecycle, `behaviors.rs` guarded relative move, `blocked/` what blocks a path,
`explore.rs` frontiers and grid queries, `sim.rs` the closed loop.

Runnable entry points: `crates/nav-rs/examples/` (`quickstart`, `bring_your_own_loop`,
`custom_controller`, `keepout_zones`, `explore`, `mppi_bench`) and
`crates/nav-odometry/examples/wheel_odometry.rs`. Each crate has a `README.md`.

Features: `parallel` (default, MPPI helper threads), `serde` (additive).

Read `docs/architecture.md` for the full table and the Nav2 concept mapping. Module paths are
stable; check `CHANGELOG.md` before assuming an old item still exists.
