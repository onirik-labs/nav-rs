# nav-rs

A navigation stack for mobile robots in plain Rust: costmap, A*, regulated pure pursuit, MPPI, a
safety guard, a goal state machine, a command mux, behaviors, frontier queries, wheel odometry and a
kinematic simulator. No middleware, no I/O, no async runtime. You own the clock and the transport;
the library decides where the robot goes and whether a command is safe to send.

Status: **pre-release** (0.1.0, `publish = false`). APIs can change before the first release; the
removed or moved public items are recorded in [docs/removed-api.md](docs/removed-api.md).

## Crates

| Crate | What it is | Depends on |
|---|---|---|
| `nav-core` | `Pose2`, `Twist2`, exact exponential step, `wrap_pi`, `Grid<T>`, grid cell encoding | `glam` |
| `nav-rs` (lib `nav_rs`) | the stack: `costmap`, `denoise`, `footprint`, `zones`, `planner`, `follow`, `mppi`, `controller`, `guard`, `state`, `mux`, `behaviors`, `blocked`, `explore`, `sim` | `nav-core` |
| `nav-odometry` | tick integrator, gyro-aided yaw, differential and Kiwi-3 kinematics | `nav-core`, `glam`, `thiserror` |
| `nav-py` | Python bindings (pyo3, abi3, maturin), module `nav_rs` | the three above |
| `nav-mcp` | MCP server over stdio, backed by the simulator | `nav-rs`, rmcp, tokio |

Features of `nav-rs`: `parallel` (default; MPPI scores rollouts on helper threads, same decisions
without it) and `serde` (additive; parameter types load from TOML, JSON or RON).

## Quick start: Rust

```toml
[dependencies]
nav-rs = { path = "../nav-rs/crates/nav-rs" }   # not on crates.io yet: a path or git dependency
```

The simulator runs the whole loop, grid to costmap to plan to controller to guard to mux to a base
model, one control tick per `step`:

```rust
use nav_rs::sim::{Sim, SimParams, room};
use nav_rs::state::NavState;
use nav_rs::Pose2;

// An 8 m room at 5 cm cells with a block in it: (x0, y0, x1, y1) in metres.
let world = room(8.0, 0.05, &[(0.6, -1.5, 3.0, 0.8)]);
let start = Pose2 { x_m: 0.0, y_m: 0.0, theta_rad: 1.57 };
let mut sim = Sim::new(world, start, SimParams::default()).expect("valid parameters");
sim.set_goal(Pose2 { x_m: 2.0, y_m: 1.6, theta_rad: 0.0 }).expect("a plan exists");
let end = sim.run(120.0, |tick| { /* tick.pose, tick.verdict, tick.cmd ... */ });
assert_eq!(end, NavState::Succeeded);
```

`crates/nav-rs/tests/sim_loop.rs` is the maintained version of this loop, for RPP and MPPI. For your
own robot, call the pieces yourself each tick: `costmap` and `crop_costmap`, `planner::plan_turning`,
a `controller::Controller`, then `guard::guard` on whatever you are about to send.

## Quick start: Python

```sh
python3 -m venv .venv && .venv/bin/pip install maturin numpy pytest
just py      # maturin develop into .venv, pytest crates/nav-py/tests, then the example
```

```python
import nav_rs

world = nav_rs.room(6.0, 0.05, [(-0.1, -3.0, 0.1, 1.5)])   # int8 log-odds grid, numpy inside
cost = nav_rs.costmap(world, {"footprint": nav_rs.reference_footprint()})
path = nav_rs.plan(cost, (-2.0, 0.0, 0.0), (2.0, 0.0, 0.0))  # (N, 2) array, raises PlanError
sim = nav_rs.Sim(world, (-2.0, 0.0, 0.0))
tick = sim.step_with((0.2, 0.0))   # your own twist (v, w): guarded, muxed, integrated
print(tick.verdict, tick.pose)
```

The module exports grids (`LogitGrid`, `CostGrid`), `costmap`, `crop_costmap`, `plan`,
`first_blocked`, `path_length`, the controllers `Follower` and `Mppi`, `guard`, `ZoneLayer`, the
grid queries (`frontiers`, `known_free`, `nearest_free`, `occupied_within`, `unknown_m`), wheel
odometry (`Integrator`), the `Sim` and `default_params`; `_nav_rs.pyi` has every signature.
`crates/nav-py/examples/python_controller.py` drives the sim with a plain Python callable.

## Quick start: MCP

```sh
cargo run -p nav-mcp           # stdio server, no flags; starts on the `empty` room
```

An agent drives a simulated robot through tools: `load_map`, `map_view`, `robot_state`, `plan_path`,
`preview_goal`, `is_route_clear`, `frontiers`, `nearest_free`, `set_keepouts`, `nav_goto_pose`,
`nav_status`, `nav_cancel`, `step_sim`. Every motion goes through the guard; there is no raw-twist
tool. See [docs/agents.md](docs/agents.md).

## Develop

```sh
just gates      # fmt, clippy -D warnings, tests in each feature set, rustdoc, cargo-deny, wasm check
just bench      # MPPI control tick timings and decision hash
scripts/denylist.sh   # disclosure gate; private names come from a list outside the tree
```

## Docs

- [docs/architecture.md](docs/architecture.md): data flow, feature flags, coming from Nav2
- [docs/learned-navigation.md](docs/learned-navigation.md): where learned components plug in
- [docs/agents.md](docs/agents.md): MCP, skills and AGENTS.md for coding agents
- [docs/removed-api.md](docs/removed-api.md): removed and moved public items
- [AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md), [llms.txt](llms.txt)

License: Apache-2.0.
