# nav-rs

[![crates.io](https://img.shields.io/crates/v/nav-rs.svg)](https://crates.io/crates/nav-rs)
[![PyPI](https://img.shields.io/pypi/v/pynav-rs.svg)](https://pypi.org/project/pynav-rs/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**A navigation stack for mobile robots in plain Rust.** Costmap, A*, pure pursuit, MPPI, a safety
guard, a navigator that recovers from blocks, mapping, localisation and a simulator, with Python
bindings and an MCP server. No middleware, no I/O, no async runtime: you own the clock and the
transport.

![An outline crossing a cluttered room: the planned path, MPPI's sampled rollouts fanning out ahead of it, and the one it picks](docs/media/hero.gif)

*MPPI crossing a cluttered room: the plan (blue), sampled rollouts, the chosen one (green).*

## An agent driving the stack

[![A wheeled quadruped exploring a scanned office, with the agent's narrated line below and the live map inset](https://github.com/user-attachments/assets/512aa822-e04f-4218-b01c-28a8c3ba212f)](https://github.com/user-attachments/assets/495b3e0f-ba2a-4d89-8d06-533c2d243b92)

*One unedited take: a Claude agent drives a simulated Go2-W over MCP in a room it has never seen.
[Full video](https://github.com/user-attachments/assets/495b3e0f-ba2a-4d89-8d06-533c2d243b92),
[transcript](docs/media/agentic-go2w.transcript.jsonl), [how it was made](demos/agentic-sim/README.md).*

## Why

- **A library, not a framework.** Plain functions over a grid and a pose, called from your loop.
- **The guard is the last word.** Every command is swept to its stop against the costmap first.
- **Deterministic.** Same inputs, same commands; MPPI is seeded.
- **Small.** Depends on `glam`; builds for `wasm32-unknown-unknown` without `parallel`.
- **Built for agents.** Unreachable goals are refused with a reason; stuck goals ask and wait.

## How it fits together

```mermaid
flowchart LR
    G["occupancy grid"] --> Z["zones"]
    Z --> C["costmap"]
    C --> P["planner<br/>A*"]
    P -- path --> F["controller<br/>RPP or MPPI"]
    C --> F
    F -- twist --> S{"guard"}
    C --> S
    S --> M["mux"]
    M --> B(["your base"])
    N["navigator"] -.-> P
    N -.-> F
    S -. verdict .-> N
```

Every stage is a module of the `nav-rs` crate and works alone; `sim::Sim` wires them all to a
base model.

## See it

| | |
|---|---|
| ![Two panels, RPP above and MPPI below, the same goal, a box landing on the path](docs/media/rpp-vs-mppi.gif) | **Two controllers, one interface.** A box lands on the path; RPP and MPPI both replan round it. |
| ![An outline driving at a wall and turning red short of it](docs/media/guard.gif) | **The guard.** A policy drives at a wall; the guard stops it short. |
| ![The same plan twice: straight through a door, and round by a second door once the first is a keep-out zone](docs/media/keepout.png) | **Keep-out zones.** Polygons the planner treats as walls. |
| ![A base uncovering a two-room map, heading for one frontier after another](docs/media/frontiers.gif) | **Frontiers.** Where to look next, nearest first. |

## Quick start: Rust

```toml
[dependencies]
nav-rs = "0.2"
```

The simulator runs the whole loop:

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

```sh
cargo run --release -p nav-rs --example quickstart
```

On your own robot you call the pieces once per control tick:
[`examples/bring_your_own_loop.rs`](crates/nav-rs/examples/bring_your_own_loop.rs).

## Quick start: Python

```sh
python3 -m venv .venv && .venv/bin/pip install maturin numpy pytest
just py      # maturin develop into .venv, the pytest suite, then the examples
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

Grids are numpy arrays and a controller can be any Python callable; the guard still checks it.
See [crates/nav-py](crates/nav-py/README.md).

## Quick start: MCP

```sh
cargo run --release -p nav-mcp      # a stdio server on a simulated base, starts on the `empty` room
```

An agent plans, previews and drives through 27 tools. There is no raw-velocity tool: every motion
is a pose goal the guard checks. See [crates/nav-mcp](crates/nav-mcp/README.md) and
[docs/agents.md](docs/agents.md).

## Examples

| Run | Shows |
|---|---|
| `cargo run --release -p nav-rs --example quickstart` | the simulator reaching a goal round a block |
| `cargo run --release -p nav-rs --example bring_your_own_loop` | the control tick written out: crop, plan check, controller, guard, mux |
| `cargo run --release -p nav-rs --example custom_controller` | your own `Controller`, guarded like the built-in ones |
| `cargo run --release -p nav-rs --example keepout_zones` | zones, the detour, and the errors that name a zone |
| `cargo run --release -p nav-rs --example explore` | frontier exploration of a map revealed as the base moves |
| `cargo run --release -p nav-rs --example navigator_recovery` | the navigator going round a box, then a wall it cannot pass: abort, or ask and be answered |
| `cargo run --release -p nav-rs --example mission` | named places, a refused goal and its nearest free spot, a mission, a speed zone |
| `cargo run --release -p nav-rs --example localize_slip` | slipping odometry corrected by scans matched against the map |
| `cargo run --release -p nav-odometry --example wheel_odometry` | encoder ticks to a pose, and a gyro correcting wheel slip |
| `cargo run --release -p nav-rs --example mppi_bench` | MPPI tick timings and the decision hashes |
| `python crates/nav-py/examples/quickstart.py` | plan and drive from Python |
| `python crates/nav-py/examples/python_controller.py` | a controller written in Python |
| `python crates/nav-py/examples/plot_plan.py` | the costmap and a plan as numpy arrays |
| `python crates/nav-py/examples/agentic_loop.py` | a blocked goal reported and abandoned, then a goal refused with the nearest free spot |

The Python examples need `just py` first.

## Crates

| Crate | What it is | Depends on |
|---|---|---|
| [`nav-rs`](crates/nav-rs/README.md) | the stack, plus `Pose2`, `Twist2` and `Grid<T>` at the root | `glam` |
| [`nav-odometry`](crates/nav-odometry/README.md) | tick integrator, gyro-aided yaw, differential and Kiwi-3 kinematics | `nav-rs`, `glam`, `thiserror` |
| [`nav-py`](crates/nav-py/README.md) | Python bindings (pyo3, abi3, maturin), module `nav_rs` | the three above, `pyo3`, `numpy`, `serde`, `serde_json` |
| [`nav-mcp`](crates/nav-mcp/README.md) | MCP server over stdio, backed by the simulator | `nav-rs` (with `serde`), `rmcp`, `tokio`, `serde`, `serde_json` |

Only `nav-rs` is on crates.io and `pynav-rs` on PyPI. Use `nav-odometry` and `nav-mcp` from git,
with `nav-rs` from the same git source. Features of `nav-rs`: `parallel` (default) and `serde`.

## Safety

The guard is a software check, only as good as its map and pose, and not a certified safety
function: keep a hardware stop on anything that can hurt someone. See [SECURITY.md](SECURITY.md).

## Develop

```sh
just gates      # every check CI runs
just bench      # MPPI control tick timings and decision hashes
just media      # re-render docs/media from the simulator
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the rules a change follows.

## Docs

- [docs/architecture.md](docs/architecture.md): data flow, feature flags, concepts
- [docs/learned-navigation.md](docs/learned-navigation.md): where learned components plug in
- [docs/agents.md](docs/agents.md): MCP, skills and AGENTS.md for coding agents
- [docs/roadmap.md](docs/roadmap.md): what is next
- [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md),
  [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [AGENTS.md](AGENTS.md), [llms.txt](llms.txt)

## Status

Version 0.2: the API is still moving; breaking changes bump the minor version.
License: [Apache-2.0](LICENSE). Inspired by Nav2, with none of its code ([NOTICE](NOTICE)).
