# nav-rs

A navigation stack for mobile robots as plain functions and small state machines: costmap, A*,
regulated pure pursuit, MPPI, a safety guard, a goal state machine, a command mux, behaviors,
frontier queries and a kinematic simulator.

There is no middleware, no I/O and no async runtime inside. The caller owns the clock and the
transport; the library decides where the robot goes and whether a command is safe to send. It
does not build maps: it reads the occupancy grid you give it.

## Install

Not on crates.io yet: use a path or git dependency.

```toml
[dependencies]
nav-rs = { path = "../nav-rs/crates/nav-rs" }
```

## Start here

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

On your own robot there is no `Sim`: you call the pieces each tick. `examples/bring_your_own_loop.rs`
writes that loop out (crop the costmap, run the controller, guard the twist, mux it) and marks the
three lines a robot replaces: where the pose comes from, where the grid comes from, and where the
twist goes.

| Example | Shows |
|---|---|
| `quickstart` | the simulator reaching a goal round a block |
| `bring_your_own_loop` | the control tick written out: crop, controller, guard, mux |
| `custom_controller` | your own `Controller`, guarded like the built-in ones |
| `keepout_zones` | zones, the detour, and the errors that name a zone |
| `explore` | frontier exploration of a map revealed as the base moves |
| `mppi_bench` | MPPI tick timings and the decision hashes |

Run one with `cargo run --release -p nav-rs --example <name>`.

## Modules, in data-flow order

| Module | What it does |
|---|---|
| `denoise`, `zones` | remove speckle, paint keep-out polygons as occupied: they edit the grid before it is costed |
| `costmap` | `i8` log-odds to `u8` costs, inflated by the footprint; `UnknownPolicy` is `Traverse` or `Forbid` |
| `footprint` | the base's outline and the checks against it |
| `planner` | A* on the costmap (`plan`, `plan_turning`, `plan_with_zones`), the `Planner` trait, path checks |
| `follow`, `mppi`, `controller` | regulated pure pursuit, MPPI, and the `Controller` trait the loop holds |
| `guard` | sweeps the outline along a command to a stop: admit, slow or stop |
| `mux` | one owner of the base: estop, then a fresh operator stick, then autonomy |
| `state` | the goal lifecycle and its transition function |
| `behaviors`, `blocked` | one guarded relative move; reasoning about what blocks a path |
| `explore` | frontiers and grid queries |
| `sim` | the whole loop over a world grid and a no-slip differential base |

## Choosing a controller

- **RPP** (`follow::Follower`) tracks the plan. It is cheap and predictable, and it stops where
  the plan is blocked by something the plan did not know about.
- **MPPI** (`mppi::MppiFollower`) samples control sequences round the plan and scores them by the
  guard's own rules, so it can go round an obstacle the plan did not see. When no sample is
  drivable it falls back to RPP.

Both sit behind the guard: neither can send a twist the guard has not judged. In `Sim`, choose with
`SimParams::controller` (`ControllerSpec::Rpp` or `ControllerSpec::Mppi`).

## What the guard checks

`guard::guard` and `guard::guard_aimed` judge one twist from one pose against a costmap crop:

- the crop's age: missing is `StopReason::NoCostmap`, too old is `StopReason::StaleCostmap`;
- the outline swept along the command until the base can stop, plus a margin: an obstacle on it
  is `StopReason::Collision`, high cost on it slows the base;
- a turn in place whose corners would swing into an occupied cell: `StopReason::TurnBlocked`;
- keep-out discs round people: `StopReason::Keepout`;
- input it cannot sweep (a NaN or infinite twist or pose, a sweep too long to sample): stopped as
  `StopReason::Collision`.

It returns the twist to send and a `Verdict`: `Admit`, `Slowed`, or `Stopped(reason)` with a zero
twist.

## Determinism

MPPI is seeded (`MppiParams::seed`): the same inputs give the same commands. Its `budget` caps a
solve's wall-clock time, which makes a cut solve machine dependent; set `budget: Duration::MAX` for
runs that must repeat exactly. `examples/mppi_bench.rs` prints a decision hash per scenario that a
refactor must not change.

## Features

| Feature | Default | Effect |
|---|---|---|
| `parallel` | on | MPPI scores rollouts on helper threads when `MppiParams::threads` is above 1; without it every solve runs on the caller's thread and decides the same |
| `serde` | off | `Serialize` and `Deserialize` on the parameter types. Additive |

With `--no-default-features` the crate checks for `wasm32-unknown-unknown`.

## More

- The workspace README at the repository root: Python bindings, the MCP server, the other crates.
- `docs/architecture.md`: the data flow, the invariants, and the mapping from Nav2 concepts.
- `docs/learned-navigation.md`: where learned components plug in.
- Licence: Apache-2.0.
