# nav-rs

A navigation stack for mobile robots as plain functions and small state machines: costmap, A*,
regulated pure pursuit, MPPI, a safety guard with keep-out and speed zones, a goal state machine,
a navigator that supervises a goal and recovers when it is blocked, goal checks, named places and
missions, a command mux, behaviors, frontier queries, an occupancy mapper and a scan localizer
for range sensors, and a kinematic simulator.

Without the `mcp` feature there is no middleware, no I/O and no async runtime inside. The caller
owns the clock and the transport; the library decides where the robot goes and whether a command
is safe to send. Time is passed in (MPPI's solve budget aside, see Determinism). It maps from
range scans when you hand them in (`mapping`), and otherwise reads the occupancy grid you give it.

## Install

```toml
[dependencies]
nav-rs = "0.3"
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
| `navigator_recovery` | the navigator going round a box, then a wall it cannot pass: abort, or ask and be answered |
| `mission` | named places, a goal refused with the nearest free spot, a mission with a dwell at each place, a speed zone |
| `localize_slip` | odometry that slips, and scans matched against the map correcting it |
| `mppi_bench` | MPPI tick timings and the decision hashes |

Run one with `cargo run --release -p nav-rs --example <name>`.

## Shared types

At the crate root, the vocabulary every module, `nav-odometry` and the bindings share:

| Item | What it is |
|---|---|
| `Pose2` | `x_m`, `y_m` in metres and `theta_rad` wrapped to `(-pi, pi]`. `compose`, `inverse`, `between` and `apply` are its frame algebra; `stepped` is one exact SE(2) step of a constant twist, not an Euler one |
| `Twist2` | `vx` forward and `vy` left in m/s, `wz` in rad/s counter-clockwise, in the body frame |
| `wrap_pi` | wraps an angle to `(-pi, pi]`; `wrap` is the same function |
| `Grid` | a row-major grid of any `Copy` cell type: cell `(ix, iy)` is `data[iy * width + ix]`, `(0, 0)` the lower-left cell at `origin_x`, `origin_y`, `res` metres per cell |
| `cells` | the signed log-odds bytes a grid carries: `GRID_UNKNOWN`, `GRID_LOGIT_CLAMP`, `CLEARED_LOGIT`, `is_occupied` |

`cells::GRID_UNKNOWN` (-128, never observed) is distinct from logit 0 (observed, could not tell).
A cell is occupied when its logit is above 0. Stored logits stay within plus or minus
`GRID_LOGIT_CLAMP` (126), so -127 is a dead value between the most-free logit and the unknown
sentinel. These numbers are frozen: map writers encode cells with them.

## Modules, in data-flow order

| Module | What it does |
|---|---|
| `denoise`, `zones` | remove speckle, paint keep-out polygons as occupied: they edit the grid before it is costed |
| `costmap` | `i8` log-odds to `u8` costs, inflated by the footprint; `UnknownPolicy` is `Traverse` or `Forbid` |
| `footprint` | the base's outline and the checks against it |
| `planner` | A* on the costmap (`plan`, `plan_turning`, `plan_with_zones`), over cells and headings (`SpinAStar`), on arcs and in reverse (`CurveAStar`), through a tight gap (`Through`), the `Planner` trait, path checks |
| `follow`, `follow_legs`, `follow_curve`, `mppi`, `controller` | regulated pure pursuit, straight legs with turns on the spot, legs on arcs and in reverse, MPPI, and the `Controller` trait the loop holds |
| `gap` | steering by the points seen now through a gap with centimetres to spare, and the turn rate the base adds by itself |
| `guard` | sweeps the outline along a command to a stop: admit, slow, limit to a speed zone, or stop |
| `mux` | one owner of the base: estop, then a fresh operator stick, then autonomy |
| `state` | the goal lifecycle and its transition function |
| `navigator` | a goal's supervision as a pure state machine: confirms blocks, reroutes, replans, then aborts or asks with a `BlockedReport` |
| `goals` | `check_goal` (why a goal is refused before it is planned), named `places`, and the `mission` sequencer |
| `behaviors`, `blocked` | one guarded relative move; reasoning about what blocks a path |
| `explore` | frontiers, the next goal to look from, a whole exploration with a budget (`Explorer`) and a `Strategy` trait for where to look, and grid queries |
| `mapping` | a log-odds occupancy grid built from range scans |
| `localize` | a correlative scan matcher that refines a pose against a map, with agreement before a correction is adopted |
| `sim` | the whole loop over a world grid and a differential base, plain or through the navigator, with a range sensor, odometry slip and a believed pose |

## Choosing a planner

- **`TurningAStar`** searches cells alone. It wants room for the whole turn at the start, or for a
  straight lead-out to where there is. It is the default in `Sim`.
- **`SpinAStar`** searches cells at sixteen headings, for a box on a differential drive. It finds
  the way out of a tight spot made of short legs and part turns, and drives with
  `ControllerSpec::Legs`. Keep the planner from one plan to the next: it keeps its working memory.
  `SpinAStar::plan_or_nearest` says, when the goal is out of reach, how near the base can get and
  the way there; whether to go is the caller's choice.
- **`Through`** is a `SpinAStar` for doors that leave the base a few centimetres. Where that has no
  path it fits one straight leg to the points the sensors see. Give the guard the same points
  (`guard::Areas::points`), or it stops the base at the cells. On the leg, `gap::steer` holds the
  middle of the gap where the map or the pose is off by more than the room there is.
- **`CurveAStar`** searches x, y and heading, straight and on arcs, ahead and, over the floor you
  give it for that, back. It finds the way out of a spot with no room for a whole turn and into a
  door beside a wall. The outline is kept clear exactly, all along every leg; any room to spare is
  yours to add. It returns legs (`planner::Leg`), not points, so it is no `Planner` and `Sim` does
  not offer it: `follow_curve::CurveFollower` drives them. Keep the planner from one plan to the
  next, and search in slices with `begin` and `go_on` where a call may not take long.

## Choosing a controller

- **RPP** (`follow::Follower`) tracks the plan. It is cheap and predictable, and it stops where
  the plan is blocked by something the plan did not know about.
- **MPPI** (`mppi::MppiFollower`) samples control sequences round the plan and scores them by the
  guard's own rules, so it can go round an obstacle the plan did not see. When no sample is
  drivable it falls back to RPP.
- **Legs** (`follow_legs::LegFollower`) drives each leg of the path straight and turns on the spot
  at its corners, where the path was checked for it: for `SpinAStar`'s paths. It goes round a
  corner without a stop only with nothing near it.
- **Curves** (`follow_curve::CurveFollower`) drives a way given as legs (`planner::Leg`): straight
  or on an arc, forwards or back, with a stop only where the base turns on the spot or changes
  gear. It goes as fast as the room round the outline allows. `planner::legs_of` and
  `planner::round_corners` make such legs of a `SpinAStar` path; `CurveAStar` returns them.

All sit behind the guard: none can send a twist the guard has not judged. In `Sim`, choose with
`SimParams::controller` (`ControllerSpec::Rpp`, `Mppi`, `Legs` or `Curves`).

## What the guard checks

`guard::guard`, `guard::guard_aimed` and `guard::guard_zoned` judge one twist from one pose
against a costmap crop:

- the crop's age: missing is `StopReason::NoCostmap`, too old is `StopReason::StaleCostmap`;
- the outline swept along the command until the base can stop, plus a margin: an obstacle on it
  is `StopReason::Collision`, high cost on it slows the base. A box is also judged between
  samples wherever an occupied cell is in reach, so no point of its outline moves more than a
  quarter cell between two judged poses. Where that takes more than 32 poses a sample, a box in
  contact with a cell is slowed on the same arc until 32 do (`Verdict::Slowed`); any other box
  is judged at 32 poses with its outline grown by the rest of the step;
- a turn in place whose corners would swing into an occupied cell: `StopReason::TurnBlocked`;
- keep-out discs round people: `StopReason::Keepout`;
- speed zones (`guard_zoned`): a command whose sweep enters a zone has its forward speed held
  to the zone's top speed, `w` scaled with it so the arc keeps its curvature, before the sweep
  is judged; a turn in place is not limited;
- input it cannot sweep (a NaN or infinite twist or pose, a sweep too long to sample, a
  negative or NaN stop time from acceleration limits that are not positive, a keep-out that is
  not finite or has no positive radius, a `GuardParams` set `validate` refuses):
  `StopReason::Unsweepable`.

It returns the twist to send and a `Verdict`: `Admit`, `Slowed`, `Limited` (held to a zone's
speed), or `Stopped(reason)` with a zero twist. `StopReason` and `Verdict` are
`#[non_exhaustive]`: a `match` on them has a wildcard arm.

## The navigator

`navigator::Navigator` holds one goal, its kept path and the controller. It never plans, never
reads a clock and never drives: each tick the host serves its `plan_request` with `plan_result`,
guards what `tick` proposes, and tells the verdict back with `judged`. The navigator proposes,
the guard disposes. When the path is blocked it confirms the block over several crops, takes a
small detour at once, reroutes a base the guard keeps holding, and plans again once for a base
that makes no progress. When that runs out the goal aborts with its cause (`OnBlock::Recover`),
or the navigator parks in `NavState::Blocked` with a `BlockedReport` of the choices it can carry
out (`reroute`, `wait`, `resume`, `abandon`) and waits for `resolve` (`OnBlock::Ask`). In `Sim`,
set `SimParams::navigator`; unset, the loop is the plain one.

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
| `mcp` | off | The MCP server on stdio over the simulator: the module `mcp` and the binary `nav-mcp` (see `MCP.md`, the module docs). Turns on `serde`; adds `rmcp`, `tokio` and `serde_json`, and the only file and environment reads |

With `--no-default-features` the crate checks for `wasm32-unknown-unknown`.

## More

- The workspace README at the repository root: Python bindings, the MCP server, the other crates.
- `docs/architecture.md`: the data flow, the invariants, and the mapping from Nav2 concepts.
- `docs/learned-navigation.md`: where learned components plug in.
- Licence: Apache-2.0.
