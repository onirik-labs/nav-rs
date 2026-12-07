# Architecture

nav-rs is a set of functions and small state machines. There are no nodes, no executor and no
clock inside; a caller (a robot process, the simulator, a Python script, the MCP server) supplies
time and transport.

## Data flow

```text
 grid (i8 logits) --> denoise / zones --> costmap (u8) --> crop round the robot
                                                              |
 goal --> state machine --> planner (A*) --> path ------------+
                                                              v
                                   controller (RPP or MPPI) --> twist
                                                              |
                                   guard (sweep the outline) --+--> admit, slow or stop
                                                              v
                       mux (estop > operator > autonomy) --> base
```

| Stage | Module | Contract |
|---|---|---|
| Grid | `nav_core::Grid<T>` | Row-major, cell (0, 0) lower-left corner at `origin`, the OccupancyGrid convention. `i8` log-odds, with `cells::GRID_UNKNOWN` for never observed. |
| Clean | `denoise`, `zones` | Remove speckle; paint keep-out polygons as occupied. They edit the grid before it is costed. |
| Cost | `costmap` | `i8` logits to `u8` costs: `FREE` 0 up to `LETHAL` 254, `NO_INFORMATION` 255, inflation by the footprint. `UnknownPolicy` is `Traverse` or `Forbid`. |
| Plan | `planner` | `plan`, `plan_turning`, `plan_with_zones`; the `Planner` trait. `plan_valid` and `first_blocked` check a path against a newer costmap. |
| Control | `follow` (regulated pure pursuit), `mppi`, `controller` | The `Controller` trait; `LocalController` is the enum the loop holds. MPPI falls back to RPP when no rollout is drivable. |
| Guard | `guard` | Sweeps the outline along the command over a stopping horizon; returns `Verdict::{Admit, Slowed, Stopped(reason)}`. A command it cannot sweep (a non-finite twist or pose, a sweep too long to sample) is stopped. |
| Mux | `mux` | One owner rule: estop, then a fresh operator stick, then autonomy, then nobody. |
| State | `state` | Goal lifecycle (`Idle`, `Planning`, `Following`, `Succeeded`, `Aborted`, `Canceled`, `PausedTeleop`, `Blocked`, `Acting`) and its transition function. |
| Behaviors | `behaviors` | `MoveRun`: one guarded relative move with contact accounting. |
| Blocked | `blocked` | Reasoning about what blocks a path: blocker, options, person. |
| Explore | `explore` | Frontiers and grid queries: `known_free`, `nearest_free`, `occupied_within`, `unknown_m`. |
| Sim | `sim` | The whole loop above over a world grid and a no-slip diff-drive base. Deterministic. Shared by tests, the examples, the MCP server and the pictures in `docs/media`. `Sim::controller` and `Mppi::rollouts` expose what the controller decided, for inspection. |

`nav-odometry` sits beside this: wheel rates to a body twist (`Kinematics`), a tick integrator
(`TickIntegrator`), and `gyro_yaw` to fuse a gyro into the heading. Its output is a `Pose2`
(`crates/nav-odometry/examples/wheel_odometry.rs`).

Dependencies run one way: `nav-core` <- `nav-rs`, `nav-odometry`; `nav-py` and `nav-mcp` depend on
those and nothing depends on them. `nav-rs` pulls no async runtime, no I/O and nothing but
`nav-core` (and `serde` when enabled).

## Feature flags (`nav-rs`)

| Feature | Default | Effect |
|---|---|---|
| `parallel` | on | MPPI scores rollouts on helper threads when `MppiParams::threads > 1`. Off: the caller's thread; commands are identical. |
| `serde` | off | `Serialize` and `Deserialize` on parameter types. Additive. Also enables `nav-core/serde`. |

`cargo check --target wasm32-unknown-unknown -p nav-rs --no-default-features` keeps a browser
build possible (`just wasm`).

## Invariants

- Every command that reaches a base passes through `guard`. This includes operator and caller
  commands in the simulator.
- Frozen values: the `u8` codes in `state` and `planner`, the cost constants in `costmap`, the
  limits in `zones`. They are a wire format; do not renumber.
- Seeded MPPI results are part of the contract: `just bench` prints a decision hash that must not
  change under a refactor.

## Coming from Nav2

| Nav2 | nav-rs | Notes |
|---|---|---|
| Costmap2D, static layer | `costmap::costmap` over a `Grid<i8>` | Logits in, `u8` costs out; one pass, no plugin list. |
| Obstacle / voxel layer | the grid you pass in | Mapping is yours; nav-rs consumes the grid. |
| Inflation layer | `CostParams` (inscribed radius, inflation, `inflation_cost`) | Same cost scale: 253 inscribed, 254 lethal, 255 no information. |
| Keepout filter | `zones::ZoneLayer`, `costmap::paint_keepouts` | Polygons and circles, with margins and caps. |
| Planner server (NavFn, Smac) | `planner` (`plan`, `plan_turning`) and the `Planner` trait | A* on the costmap; `TurningAStar` models in-place turns. |
| Controller server (RPP) | `follow::Follower` | Regulated pure pursuit. |
| Controller server (MPPI) | `mppi::Mppi`, `MppiFollower` | Seeded, deterministic; scores rollouts by the guard's rules. |
| Controller plugin interface | `controller::Controller` | Closed enum `LocalController` on the hot path. |
| Collision monitor | `guard::guard` | A stop or a slow-down on the command, never a replan. |
| Behavior server | `behaviors::MoveRun`, `state`, `blocked` | Recovery policy (when to back up, reroute) is the caller's. |
| Velocity smoother | `follow::Limits`, `Base::step` | Acceleration limits live in the base model. |
| Twist mux | `mux::select`, `Mux` | One explicit zero when the owner changes. |
| BT navigator | `state::next` | A pure transition function; no behavior tree. |
| lifecycle, params | none | Plain structs with `validate()`, optionally serde. |
| Waypoint follower, route server | not provided | Sequence goals in your own code. |
| Gazebo | `sim` | Kinematic only: no slip, no lag, no sensors. |
