# AGENTS.md

nav-rs: a navigation stack in plain Rust (costmap, A*, RPP, MPPI, guard, state machine, mux,
simulator), with Python bindings and an MCP server. Pre-release.

## Layout

- `crates/nav-core`: `Pose2`, `Twist2`, `wrap_pi`, `Grid<T>`, `cells` constants.
- `crates/nav-rs`: lib `nav_rs`. Modules: costmap, denoise, footprint, zones, planner, follow, mppi,
  controller, guard, state, mux, behaviors, blocked, explore, sim. `tests/` (scenarios, paths,
  sim_loop, serde_params), `examples/mppi_bench.rs`.
- `crates/nav-odometry`: kinematics, tick integrator, gyro yaw. `tests/paths.rs`.
- `crates/nav-py`: Python bindings. `crates/nav-mcp`: MCP server (stdio) over `nav_rs::sim`; the only
  crate with tokio and rmcp, so `cargo tree -p nav-rs` must stay free of both. `tests/stdio.rs` drives it as a child process.
- `docs/`: architecture, learned navigation, agents, removed-api. `scripts/denylist.sh`.
- `.claude/skills/`: task recipes.

## Commands

```sh
just gates                       # everything below but semver-checks (no release tag yet)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p nav-rs --no-default-features
cargo test -p nav-rs --features serde --test serde_params
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo deny check
cargo semver-checks check-release -p nav-core -p nav-rs -p nav-odometry
scripts/denylist.sh
just bench                       # MPPI decision hash must not change
```

## Invariants

1. Every command that can move a base passes through `guard`. Never add a path around it.
2. Dependencies run one way. `nav-rs` depends on `nav-core` and optional `serde` only: no async, no I/O.
3. Frozen values: `u8` codes in `state.rs` and `planner.rs`, cost constants in `costmap.rs`, caps in
   `zones.rs`, cell constants in `nav_core::cells`. Do not renumber.
4. Seeded MPPI is deterministic; a refactor must keep `mppi_bench`'s decision hash.
5. 0.x semver: a breaking public change bumps MINOR, never PATCH. Record removals in `docs/removed-api.md`.
6. `scripts/denylist.sh` exits 0: no addresses, home paths, emails, dated notes, issue numbers,
   changelog or incident wording, or build artifacts. It also reads optional extra patterns kept
   outside the tree (`$NAV_RS_DENYLIST` or `.git/info/denylist`).
7. Safety code (guard, planner collision checks) changes need a test that fails when the change is reverted.

## Add a planner

Implement `planner::Planner<Map>` (`fn plan(&mut self, map, start: Pose2, goal: Pose2) -> Result<Vec<(f64, f64)>, PlanError>`)
in `planner.rs` or a new module. Honour the unknown policy and the footprint. Test: the result passes
`plan_valid` on the same costmap; a goal inside a wall returns an error from `PlanError`; add a case
beside the existing ones in `tests/scenarios.rs`; if `serde` is on, params derive it. Register it in
`Sim` only if it should be selectable (see `sim.rs`).

## Add a controller

Implement `controller::Controller` (`new_path`, `note_stopped`, `done`, `remaining`, `step`).
`step` returns a `ControlStep` and must never assume its twist ran: the guard may stop it and the
caller then calls `note_stopped`. To make it selectable, add a `ControllerSpec` and `LocalController`
variant only if the RPP and MPPI paths stay a plain `match` with no cost. Test it through
`Sim` in `tests/sim_loop.rs` (reaches the goal, and the guard stops it when the path is blocked).
