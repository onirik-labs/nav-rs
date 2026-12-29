# AGENTS.md

nav-rs: a navigation stack in plain Rust (costmap, A*, RPP, MPPI, guard, state machine,
navigator, goal checks, places and missions, speed zones, mapping, scan localisation, mux,
simulator), with Python bindings and an MCP server. Version 0.x; the API is still moving.

## Layout

- `crates/nav-rs`: lib `nav_rs`, the one crate published to crates.io. At the root: `Pose2` (with
  `compose`, `inverse`, `between`, `apply`), `Twist2` and `wrap_pi` (`pose.rs`), `Grid<T>`
  (`grid.rs`) and the `cells` constants (`cells.rs`). Modules: costmap, denoise, footprint, zones, planner, follow,
  follow_legs, follow_curve, mppi, controller, gap, guard, state, navigator, goals, mux, behaviors, blocked, explore, mapping, localize,
  sim, and `mcp` behind the `mcp` feature. `planner/` (`mod.rs`: `PlanError` and the `Planner`
  trait; `astar.rs`, `turning.rs`, `zones.rs`, `check.rs`, `leg.rs`; `spin.rs` with `spin/`: `cells.rs`, `mask.rs`,
  `way.rs`, `tests.rs`; `curve.rs` with `curve/`: `things.rs`, `field.rs`, `moves.rs`, `site.rs`, `straighten.rs`, `hold.rs`; `through.rs` with `through/tests.rs`), `mppi/` (`mod.rs`, `params.rs`, `rollout.rs`, `cost.rs`, `pool.rs`,
  `follower.rs`), `explore/` (`mod.rs`: frontiers and grid queries; `floor.rs`, `strategy.rs`, `ways.rs`,
  `explorer.rs`), `navigator/` (`mod.rs`, `tests.rs`), `goals/` (`mod.rs`: `check_goal`;
  `places.rs`, `mission.rs`), `gap/` (the tests of `gap.rs`), `follow_curve/` (the tests of `follow_curve.rs`), `guard/` (the tests of `guard.rs`: `tests.rs`, `speed_tests.rs`) and
  `zones/` (submodules of `zones.rs`: `geometry.rs`, `raster.rs`, `speed.rs` with `SpeedZones`,
  `tests.rs`) are directories. `check.rs` (crate-private) holds the checks the parameter
  `validate` methods share; `planner/check.rs` is the path check. `tests/` (scenarios, paths,
  sim_loop, spin_alloc, follow_alloc, curve_alloc, curve_scenes, serde_params, navigator, wire_codes). `examples/`: quickstart, bring_your_own_loop,
  custom_controller, keepout_zones, explore, navigator_recovery, mission, localize_slip, mppi_bench.
- `crates/nav-odometry`: kinematics, tick integrator, gyro yaw; depends on `nav-rs`, not
  published. `tests/paths.rs`, `examples/wheel_odometry.rs`.
- `crates/nav-py`: Python bindings, `examples/` (quickstart, python_controller, plot_plan,
  agentic_loop).
- `crates/nav-rs/src/mcp/` (feature `mcp`): the MCP server (stdio) over `nav_rs::sim`, with
  `src/bin/nav-mcp.rs`, its docs in `MCP.md` and `tests/mcp_stdio.rs`, which drives the binary as
  a child process. The only code with tokio and rmcp.
- Each crate has a `README.md`. `nav-rs` and `nav-odometry` include theirs as the crate docs, so
  their Rust blocks are doctests; `nav_rs::mcp` includes `MCP.md`.
- `tools/media` (`nav-media`, not published): renders `docs/media` from seeded simulator runs.
- `docs/`: architecture, learned navigation, agents, roadmap, `media/`. At the root:
  `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`. `scripts/denylist.sh`.
- `.claude/skills/`: task recipes.

## Commands

```sh
just gates                       # denylist, lint, test, examples, doc, deny, deps, wasm, py (not semver, bench, media)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p nav-rs --all-targets --no-default-features -- -D warnings
cargo clippy -p nav-rs --all-targets --features serde -- -D warnings
cargo clippy -p nav-py --no-default-features -- -D warnings
cargo test --workspace           # the examples' smoke tests and `mcp` (nav-py turns it on)
cargo test -p nav-rs --no-default-features
cargo test -p nav-rs --features serde --test serde_params
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo deny check
cargo semver-checks check-release -p nav-rs --baseline-rev <last tag>
scripts/denylist.sh
just examples                    # the nine Rust examples (not mppi_bench) to the end; each asserts what it prints
just py                          # Python bindings, pytest, Python examples; then `just clean-py`
just bench                       # MPPI decision hash must not change
just media                       # re-render docs/media; `just media-check` fails when it differs
```

## Invariants

1. Every command that can move a base passes through `guard`. Never add a path around it. A
   command the guard cannot sweep (non-finite twist, pose or stop time, an unbounded sweep) is a
   stop, `StopReason::Unsweepable`. The navigator proposes, the guard disposes: one guard pass
   per proposal, the verdict told back with `judged`.
2. Dependencies run one way. Without `mcp`, `nav-rs` depends on `glam` and optional `serde` only:
   no async, no I/O; `cargo tree -p nav-rs -e normal` lists glam alone (`just deps`). Nothing
   outside `src/mcp/` uses rmcp, tokio, files or the environment. Time is passed in
   (`now_ns: u64`), and the one clock read is MPPI's solve `budget` (`Duration::MAX` turns it off).
3. Frozen values: `u8` codes in `state.rs` and `planner/mod.rs`, cost constants in `costmap.rs`, caps in
   `zones.rs` (the MCP `set_keepouts` cap `MAX_KEEPOUTS` = 32 in `mcp/backend.rs`), cell
   constants in `nav_rs::cells`. Append only; do not renumber
   (`tests/wire_codes.rs` pins them). `StopReason`, `Verdict`, `PlanError`, `AbortReason` and every
   new public enum are `#[non_exhaustive]`: a `match` on them outside the crate has a wildcard arm.
4. Seeded MPPI is deterministic; a refactor must keep `mppi_bench`'s decision hash.
5. 0.x semver: a breaking public change bumps MINOR, never PATCH. Record every public change in
   `CHANGELOG.md`, a removed or renamed item under Breaking. Within a minor series a moved item
   keeps a `pub use` at its old path (`tests/paths.rs` imports every public path).
6. `scripts/denylist.sh` exits 0: no addresses, home paths, emails, dated notes, issue numbers,
   changelog or incident wording, or build artifacts. It also reads optional extra patterns kept
   outside the tree (`$NAV_RS_DENYLIST` or `.git/info/denylist`).
7. Safety code (guard, planner collision checks) changes need a test that fails when the change is reverted.

## Add a planner

Implement `planner::Planner<Map>` (`fn plan(&mut self, map, start: Pose2, goal: Pose2) -> Result<Vec<(f64, f64)>, PlanError>`)
in a new file under `crates/nav-rs/src/planner/` (the trait is in `planner/mod.rs`) or a new module.
Honour the unknown policy and the footprint. Test: the result passes `plan_valid` on the same
costmap; a goal inside a wall returns an error from `PlanError`; add a case beside the existing ones
in `tests/scenarios.rs`; if `serde` is on, params derive it. Register it in `Sim` only if it should
be selectable (see `sim.rs`).

## Add a controller

Implement `controller::Controller` (`new_path`, `note_stopped`, `done`, `remaining`, `step`).
`step` returns a `ControlStep` and must never assume its twist ran: the guard may stop it and the
caller then calls `note_stopped`. To make it selectable, add a `ControllerSpec` and `LocalController`
variant only if the RPP and MPPI paths stay a plain `match` with no cost. Test it through
`Sim` in `tests/sim_loop.rs` (reaches the goal, and the guard stops it when the path is blocked).
`crates/nav-rs/examples/custom_controller.rs` is a complete one driven through the guard.
