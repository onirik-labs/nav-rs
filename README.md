# nav-rs

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**A navigation stack for mobile robots in plain Rust.** Costmap, A*, regulated pure pursuit, MPPI,
a safety guard, a goal state machine and a navigator that recovers from blocks or asks, goal
checks, named places and missions, keep-out and speed zones, frontier queries, mapping and scan
localisation, wheel odometry and a kinematic simulator, with Python bindings and an MCP server.

No middleware, no I/O, no async runtime in the library. You own the clock and the transport;
nav-rs decides where the robot goes and whether a command is safe to send.

![An outline crossing a cluttered room: the planned path, MPPI's sampled rollouts fanning out ahead of it, and the one it picks](docs/media/hero.gif)

*MPPI crossing a cluttered room in the simulator: the plan (blue), a fifth of each solve's sampled
rollouts (light blue, pink where they would hit), the chosen one (green), and the outline in the
guard's verdict colour. Every picture on this page except the agent demo is rendered from a
seeded simulator run by `just media`.*

## Why

- **A library, not a framework.** Plain functions and structs over a grid and a pose. Call them
  from your own loop, at your own rate, on your own threads.
- **The guard is the last word.** Every command is swept along its own stopping distance against
  the latest costmap before it reaches the base. A command that is not finite is stopped too.
- **Deterministic.** The same inputs give the same commands. MPPI is seeded and, with its time
  budget off, repeats bit for bit; a decision hash in the benchmark pins it across changes.
- **Small.** The stack depends on `nav-core` and `glam`, and on `serde` only when you ask for it.
  Without the `parallel` feature it uses no threads (`just wasm` checks it for
  `wasm32-unknown-unknown`).
- **Testable without a robot.** A kinematic simulator runs the whole loop in a unit test, from
  Rust, from Python, or from an agent over MCP.
- **Built for agents.** A goal that cannot be reached is refused before anything moves, with the
  reason and the nearest free spot; a goal that gets stuck says why and what can be done, and
  waits for an answer. Nothing an agent sends reaches the base without the guard.

## What is in it

- **Navigator** (`navigator`): supervises a goal as a pure state machine. It confirms a block
  over several crops, takes small detours at once, reroutes a base the guard keeps holding, plans
  again once when no progress is made, then aborts with the cause or parks with a report of the
  choices (reroute, wait, resume, abandon) for a person or an agent to answer.
- **Goals** (`goals`): `check_goal` names why a goal is refused (occupied, unseen, off the map,
  in a keep-out, too far, stale pose or map) with the nearest free spot; named places; missions
  that visit goals in order with dwell, timeout and retries.
- **Speed zones** (`zones::SpeedZones`): polygons with a top speed the guard holds every command
  to along its sweep.
- **Localisation** (`localize`): a correlative scan matcher that refines a pose against a known
  map, adopts a correction only when several scans agree across motion, and reports its quality
  and why each scan was refused.
- **Mapping** (`mapping`): a log-odds occupancy grid built from range scans.
- **A sensing simulator** (`sim`): a range sensor with seeded noise, odometry that slips, the pose
  the stack believes beside the true one, and a true world apart from the mapped one.

## How it fits together

```mermaid
flowchart LR
    G["occupancy grid<br/>log-odds, i8"] --> D["denoise"]
    D --> Z["zones<br/>keep-out polygons"]
    Z --> C["costmap<br/>inflation, u8"]
    C --> P["planner<br/>A*, turn-aware"]
    C --> W["crop<br/>local window"]
    P -- path --> F["controller<br/>RPP or MPPI"]
    W --> F
    F -- twist --> S{"guard"}
    W --> S
    S -- "admit, slow or stop" --> M["mux<br/>e-stop, operator, autonomy"]
    M --> B(["your base"])
    B -. pose .-> F
    N["navigator<br/>goal supervision, recovery"] -.-> P
    N -.-> F
    S -. verdict .-> N
```

Every stage between the grid and the base is a module or a function of the `nav-rs` crate and can
be used alone; the grid and the base are yours. The navigator sits between the goal state machine
and the controller: it asks for plans, proposes the controller's twist and reads the guard's
verdict back; the guard is still the last stage before the mux. `sim::Sim` wires all of them to
a base model, one control tick per `step`.

## See it

| | |
|---|---|
| ![Two panels, RPP above and MPPI below, the same goal, a box landing on the path](docs/media/rpp-vs-mppi.gif) | **Two controllers, one interface.** A box lands on the path; both replan and go round. Regulated pure pursuit tracks the plan; MPPI samples rollouts and scores them against the costmap. |
| ![An outline driving at a wall and turning red short of it](docs/media/guard.gif) | **The guard.** A policy that drives straight at its goal, through a wall. The guard sweeps each command to its stop and refuses the first one that would touch. |
| ![The same plan twice: straight through a door, and round by a second door once the first is a keep-out zone](docs/media/keepout.png) | **Keep-out zones.** Polygons the planner treats as walls, with an error that says when a zone, not an obstacle, is what blocks the route. |
| ![A base uncovering a two-room map, heading for one frontier after another](docs/media/frontiers.gif) | **Frontiers.** Where to look next: free floor beside space nobody has seen, nearest first. |

### An agent driving the stack

[![A wheeled quadruped exploring a scanned office, with the agent's narrated line below and the live map inset](https://github.com/user-attachments/assets/512aa822-e04f-4218-b01c-28a8c3ba212f)](https://github.com/user-attachments/assets/495b3e0f-ba2a-4d89-8d06-533c2d243b92)

*One unedited live take: a Claude agent drives a simulated Go2-W through nav-rs over MCP, in a
room it has never seen. It explores, names places from the camera, answers a blocked report
when a barrier drops, rides out a wheel slip, repairs a refused goal and goes home. Captions are
the agent's own words. [Full video](https://github.com/user-attachments/assets/495b3e0f-ba2a-4d89-8d06-533c2d243b92),
[transcript](docs/media/agentic-go2w.transcript.jsonl),
[how it was made](demos/agentic-sim/README.md).*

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

```sh
cargo run --release -p nav-rs --example quickstart
```

On your own robot you call the pieces yourself, once per control tick:

```rust,ignore
let crop = crop_costmap(&grid, pose.x_m, pose.y_m, 80, &cost_params);   // your grid, your pose
let input = ControlInput { pose, path: &path, goal_yaw, crop: Some(&crop), movers: &[], dt, footprint };
controller.prepare(&base, &input);
let step = controller.step(&base, &input);
let aimed = Aimed { cmd: step.cmd, turn_to: controller.turning_to() };
let (cmd, verdict) = guard_aimed(aimed, pose, Some(&crop), crop_age_ms, &[], &base, &guard_params);
if matches!(verdict, Verdict::Stopped(_)) {
    controller.note_stopped();
}
let out = mux.tick(now_ns, operator_twist, Some(cmd), estop, autonomy_enabled);
// send `out` to your motors
```

[`examples/bring_your_own_loop.rs`](crates/nav-rs/examples/bring_your_own_loop.rs) is that loop,
complete and runnable, with the lines a real robot replaces marked.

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

Grids are numpy arrays, a controller can be any Python callable, and every twist it returns goes
through the guard. `just clean-py` removes the build artifacts `just py` leaves in the tree. See
[crates/nav-py](crates/nav-py/README.md).

## Quick start: MCP

```sh
cargo run --release -p nav-mcp      # a stdio server on a simulated base, starts on the `empty` room
```

An agent plans, previews and drives through twenty-seven tools:

| Group | Tools |
|---|---|
| Map and state | `load_map`, `map_view`, `robot_state`, `frontiers`, `nearest_free`, `set_keepouts`, `speed_zones_set` |
| Plans and goals | `plan_path`, `preview_goal`, `is_route_clear`, `nav_goto_pose`, `nav_goto_place`, `nav_status`, `nav_cancel` |
| Blocked goals | `nav_blocked`, `resolve_blocked` |
| Places and missions | `places_list`, `places_set`, `places_remove`, `places_load`, `places_save`, `mission_start`, `mission_status`, `mission_cancel` |
| Simulation | `step_sim`, `sim_set_slip`, `localization_status` |

There is no raw-velocity tool: every motion is a pose goal the stack accepts and the guard checks.
A refused goal comes back with its reason and the nearest free spot, and a goal that gets stuck
stops `step_sim` and waits for `resolve_blocked`. See [crates/nav-mcp](crates/nav-mcp/README.md)
and [docs/agents.md](docs/agents.md).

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

Every Rust example but `mppi_bench` asserts the outcome it prints and carries a `smoke` test that
`cargo test` runs. The Python ones need the module built (`just py`), and the pytest suite runs
them too.

## Crates

| Crate | What it is | Depends on |
|---|---|---|
| [`nav-core`](crates/nav-core/README.md) | `Pose2` and its frame algebra (`compose`, `inverse`, `between`), `Twist2`, the exact exponential step, `wrap_pi`, `Grid<T>`, the cell encoding | `glam` |
| [`nav-rs`](crates/nav-rs/README.md) | the stack: `costmap`, `denoise`, `footprint`, `zones`, `planner`, `follow`, `mppi`, `controller`, `guard`, `state`, `navigator`, `goals`, `mux`, `behaviors`, `blocked`, `explore`, `mapping`, `localize`, `sim` | `nav-core` |
| [`nav-odometry`](crates/nav-odometry/README.md) | tick integrator, gyro-aided yaw, differential and Kiwi-3 kinematics | `nav-core`, `glam`, `thiserror` |
| [`nav-py`](crates/nav-py/README.md) | Python bindings (pyo3, abi3, maturin), module `nav_rs` | the three above, `pyo3`, `numpy`, `serde`, `serde_json` |
| [`nav-mcp`](crates/nav-mcp/README.md) | MCP server over stdio, backed by the simulator | `nav-rs` (with `serde`), `nav-core`, `rmcp`, `tokio`, `serde`, `serde_json` |

[`tools/media`](tools/media/README.md) (`nav-media`, not published) renders the pictures above.

Features of `nav-rs`: `parallel` (default; MPPI scores rollouts on helper threads, with the same
decisions without it) and `serde` (additive; parameter types load from TOML, JSON or RON).

## Safety

The guard is a software check on a costmap. It is as good as the map and the pose it is given, and
it is not a certified safety function: keep a hardware stop on anything that can hurt someone.
What it does promise is in [`guard`](crates/nav-rs/src/guard.rs)'s documentation and tests; how to
report a way round it is in [SECURITY.md](SECURITY.md).

## Develop

```sh
just gates      # denylist, fmt, clippy, tests in each feature set, examples, rustdoc, cargo-deny, wasm, Python
just bench      # MPPI control tick timings and decision hashes
just media      # re-render docs/media from the simulator
scripts/denylist.sh   # disclosure gate; extra patterns come from a list outside the tree
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the rules a change follows.

## Docs

- [docs/architecture.md](docs/architecture.md): data flow, feature flags, coming from Nav2
- [docs/learned-navigation.md](docs/learned-navigation.md): where learned components plug in
- [docs/agents.md](docs/agents.md): MCP, skills and AGENTS.md for coding agents
- [docs/roadmap.md](docs/roadmap.md): what is next
- [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md),
  [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [AGENTS.md](AGENTS.md), [llms.txt](llms.txt)

## Status

Version 0.2: the API is still moving. A breaking change bumps the minor version and is listed in
the changelog. Not on crates.io or PyPI yet.

License: [Apache-2.0](LICENSE).
