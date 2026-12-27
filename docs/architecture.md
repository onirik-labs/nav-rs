# Architecture

nav-rs is a set of functions and small state machines. There are no nodes, no executor and no
clock inside; a caller (a robot process, the simulator, a Python script, the MCP server) supplies
time and transport. Time is passed in as `now_ns`, never read.

## Data flow

```text
 scans --> mapping --> grid (i8 logits) --> denoise / zones --> costmap (u8) --> crop round the robot
   \                                                                              |
    +--> localize (correction to the odometry pose)                               |
                                                                                  |
 goal --> check_goal --> navigator <--> planner (A*) --> path --------------------+
            (mission,       |  (state machine, recovery)                          v
             places)        +------------> controller (RPP or MPPI) --> twist proposed
                            ^                                                     |
                            |        guard (sweep the outline, speed zones) ------+--> admit, slow, limit or stop
                            +--------------- verdict -----------------------------+
                                                                                  v
                                            mux (estop > operator > autonomy) --> base
```

The navigator sits between the goal state machine and the controller: it holds the goal and the
kept path, asks the host for plans, steps the controller and reads back what the guard made of
the twist. It proposes; the guard disposes, and stays the last stage before the mux.

| Stage | Module | Contract |
|---|---|---|
| Grid | `nav_rs::Grid<T>` | Row-major, cell (0, 0) lower-left corner at `origin`, the OccupancyGrid convention. `i8` log-odds, with `cells::GRID_UNKNOWN` for never observed. |
| Clean | `denoise`, `zones` | Remove speckle; paint keep-out polygons as occupied. They edit the grid before it is costed. |
| Cost | `costmap` | `i8` logits to `u8` costs: `FREE` 0 up to `LETHAL` 254, `NO_INFORMATION` 255, inflation by the footprint. `UnknownPolicy` is `Traverse` or `Forbid`. |
| Plan | `planner` | `plan`, `plan_turning`, `plan_with_zones`; `SpinAStar`, a search over cells and headings for a box that turns on the spot; `CurveAStar`, a search that also drives on arcs and in reverse and returns legs, so it is no `Planner`; `Through`, a straight leg through a gap that leaves nothing to spare; the `Planner` trait. `plan_valid` and `first_blocked` check a path against a newer costmap. A `Leg` says how the base faces on the way too: `round_corners` puts arcs in place of turns, `legs_clear` checks them. |
| Control | `follow` (regulated pure pursuit), `follow_legs` (straight legs, turns on the spot), `follow_curve` (legs on arcs and in reverse, as fast as the room allows), `mppi`, `controller` | The `Controller` trait; `LocalController` is the enum the loop holds. MPPI falls back to RPP when no rollout is drivable. |
| Narrow gap | `gap` | `steer` bends a straight leg away from the points seen now; `Drift` learns the turn rate the base adds by itself. The caller sends the result through the guard. |
| Guard | `guard` | Sweeps the outline along the command over a stopping horizon; returns `Verdict::{Admit, Slowed, Limited, Stopped(reason)}`. `guard_zoned` first holds the command to the top speed of any speed zone on its sweep. A box is also judged between samples near an occupied cell, a quarter cell of outline travel apart; past 32 poses a sample, a box in contact is slowed on the same arc until it fits (`Slowed`), any other is judged at 32 with a grown outline. A command it cannot sweep (a non-finite twist or pose, a sweep too long to sample, a negative or NaN stop time, a keep-out that is not finite or has no positive radius, a `GuardParams` set `validate` refuses) is stopped as `Unsweepable`. |
| Mux | `mux` | One owner rule: estop, then a fresh operator stick, then autonomy, then nobody. |
| State | `state` | Goal lifecycle (`Idle`, `Planning`, `Following`, `Succeeded`, `Aborted`, `Canceled`, `PausedTeleop`, `Blocked`, `Acting`) and its transition function. |
| Navigator | `navigator` | One goal's supervision as a pure state machine over `state::next`: confirms a block over several crops, takes small detours, reroutes out of guard holds, replans once on no progress, then aborts with the cause or parks with a `BlockedReport` for `resolve`. The host contract: serve `plan_request`, `tick`, one guard pass, `judged`. |
| Goals | `goals` | `check_goal`: why a goal is refused before it is planned, with the nearest free spot. `places`: named poses. `mission`: a sequencer over the navigation state with dwell, timeout and retries. |
| Mapping | `mapping` | `RangeScan`; `Mapper` builds a log-odds grid from scans, once per cell per scan, a hit over a miss. |
| Localize | `localize` | A correlative scan matcher near a prior: gates (too few points, one direction of wall, no overlap, window edge, ambiguous, plateau), agreement over several scans across motion before a correction is adopted, and a quality. |
| Behaviors | `behaviors` | `MoveRun`: one guarded relative move with contact accounting. |
| Blocked | `blocked` | Reasoning about what blocks a path: blocker, options, person. |
| Explore | `explore` | Frontiers, `next_goals` (a spot beside the frontier when its own goal is where the base stands), and grid queries: `known_free`, `nearest_free`, `occupied_within`, `unknown_m`. `Known` is the floor a base may drive on, a `Strategy` (`Frontiers`, `Views`) says where to look next (`Toward` places, if any are given), and the `Explorer` runs it within a budget; it proposes goals only, and the guard stays in the path. |
| Sim | `sim` | The whole loop above over a world grid and a diff-drive base, plain or through the navigator (`SimParams::navigator`). A range sensor, odometry with slip, a believed pose (`set_correction`) and a true world apart from the mapped one (`set_truth`). Deterministic: every noise source is seeded. Shared by tests, the examples, the MCP server and the pictures in `docs/media`. `Sim::controller` and `Mppi::rollouts` expose what the controller decided, for inspection. |

`nav-odometry` sits beside this: wheel rates to a body twist (`Kinematics`), a tick integrator
(`TickIntegrator`), and `gyro_yaw` to fuse a gyro into the heading. Its output is a `Pose2`
(`crates/nav-odometry/examples/wheel_odometry.rs`).

Dependencies run one way: `nav-rs` <- `nav-odometry`; `nav-py` depends on those and nothing
depends on it. Without its `mcp` feature, `nav-rs` pulls no async runtime, no I/O and nothing but
`glam` (and `serde` when enabled). The MCP server is `nav_rs::mcp` behind that feature.

## Boundary with a SLAM backend

nav-rs decides where the base goes and how it gets there safely. A SLAM backend (today
kornia-slam, later slam-rs) decides where the base is and in which frame. The two meet at one
contract:

- **In from the SLAM backend:** the pose in the map frame (`Pose2`), at the control rate or
  faster, with its age. A jump in the map frame (a loop closure, a relocalisation) arrives as a
  new pose, not as an edit of past ones.
- **In from the host:** range scans (`RangeScan`) for `mapping::Mapper`, which builds the
  occupancy grid (`Grid<i8>`) at the pose the backend gives. The costmap, planner, controllers
  and guard read only that grid and that pose.
- **Out:** twists (through the guard) and navigation state. nav-rs never writes back to the
  backend.

The SLAM backend owns, and nav-rs does not implement:

- the global pose graph, loop closure and its consistency checks;
- visual or visual-inertial odometry and IMU fusion;
- relocalisation without a prior pose, and the transform between the map and the world frame.

nav-rs keeps its own estimation for bases that have only wheels and a 2D range sensor, and for
`sim`:

- `nav-odometry` integrates wheel ticks and a gyro;
- `localize` corrects that odometry by matching scans against the map near a prior pose;
- `mapping::Mapper` builds the grid.

On a base that runs a SLAM backend, `localize` is turned off: the backend's pose is the only
estimate, and nothing in nav-rs corrects it a second time. `Mapper` stays, fed with the
backend's pose. A grid published by the backend itself is an option for later; it can be passed
in as the costmap's input like any other grid.

## Feature flags (`nav-rs`)

| Feature | Default | Effect |
|---|---|---|
| `parallel` | on | MPPI scores rollouts on helper threads when `MppiParams::threads > 1`. Off: the caller's thread; commands are identical. |
| `serde` | off | `Serialize` and `Deserialize` on parameter types, `Pose2`, `Twist2` and `Grid`. Additive. |
| `mcp` | off | The MCP server on stdio (`nav_rs::mcp`, the binary `nav-mcp`), with `rmcp` and `tokio`. Turns on `serde`. Nothing outside `src/mcp/` uses either. |

`cargo check --target wasm32-unknown-unknown -p nav-rs --no-default-features` keeps a browser
build possible (`just wasm`).

## Invariants

- Every command that reaches a base passes through `guard`. This includes operator and caller
  commands in the simulator. The navigator proposes, the guard disposes: nothing it decides
  skips the guard.
- Time is passed in (`now_ns`, or `now_s` in Python). The one clock read is MPPI's solve
  `budget`; with it set to `Duration::MAX` the same events give the same decisions on any
  machine.
- Frozen values: the `u8` codes in `state` and `planner`, the cost constants in `costmap`, the
  limits in `zones`. They are a wire format; do not renumber.
- Seeded MPPI results are part of the contract: `just bench` prints a decision hash that must not
  change under a refactor.

## Coming from Nav2

| Nav2 | nav-rs | Notes |
|---|---|---|
| Costmap2D, static layer | `costmap::costmap` over a `Grid<i8>` | Logits in, `u8` costs out; one pass, no plugin list. |
| Obstacle / voxel layer | the grid you pass in, or `mapping::Mapper` | A planar log-odds mapper from range scans; anything richer is yours. |
| Inflation layer | `CostParams` (inscribed radius, inflation, `inflation_cost`) | Same cost scale: 253 inscribed, 254 lethal, 255 no information. |
| Keepout filter | `zones::ZoneLayer`, `costmap::paint_keepouts` | Polygons and circles, with margins and caps. |
| Planner server (NavFn, Smac) | `planner` (`plan`, `plan_turning`) and the `Planner` trait | A* on the costmap; `TurningAStar` models in-place turns; `SpinAStar` searches headings too; `CurveAStar` is a hybrid A* with arcs and reverse. |
| Controller server (RPP) | `follow::Follower` | Regulated pure pursuit. |
| Controller server (Rotation Shim) | `follow_legs::LegFollower` | Turns on the spot at every corner that has something near it. |
| Controller server (MPPI) | `mppi::Mppi`, `MppiFollower` | Seeded, deterministic; scores rollouts by the guard's rules. |
| Controller plugin interface | `controller::Controller` | Closed enum `LocalController` on the hot path. |
| Collision monitor | `guard::guard` | A stop or a slow-down on the command, never a replan. |
| Behavior server | `behaviors::MoveRun`, `blocked` | One guarded relative move; reasoning about what blocks a path. |
| Velocity smoother | `follow::Limits`, `Base::step` | Acceleration limits live in the base model. |
| Twist mux | `mux::select`, `Mux` | One explicit zero when the owner changes. |
| BT navigator, recoveries | `navigator::Navigator` over `state::next` | A fixed recovery ladder (confirm, detour, reroute, replan, then abort or ask) as a pure state machine; no behavior tree. |
| Speed filter | `zones::SpeedZones`, `guard::guard_zoned` | Polygons with a top speed, applied by the guard to every command. |
| AMCL | `localize::Localizer` | Refines a prior pose against a known map from scans; no global localisation. |
| lifecycle, params | none | Plain structs with `validate()`, optionally serde. |
| Waypoint follower | `goals::Mission`, `goals::Places` | Goals in sequence with dwell, timeout and retries; named poses. |
| Route server | not provided | |
| Gazebo | `sim` | Kinematic: a planar range sensor and odometry slip, no dynamics, no lag. |
