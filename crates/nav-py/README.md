# nav-rs for Python

Python bindings for the nav-rs navigation stack: costmap, A* planning, regulated pure pursuit,
MPPI, the safety guard, keep-out and speed zones, the navigator, goal checks, named places and
missions, frontier queries, mapping and localisation from range scans, wheel odometry and a
kinematic simulator, with numpy arrays in and out. The module is `nav_rs`.

The bindings are thin on purpose. Every behaviour is the Rust library's; this package only moves
numpy arrays and parameter dicts across, and releases the GIL while the stack works on data it
owns. It does not talk to a robot: you give it grids, scans and poses, it gives you paths,
twists, verdicts, maps and corrections.

## Install

```sh
pip install pynav-rs
```

The package is `pynav-rs`; the module is `import nav_rs`. Wheels cover Linux (x86_64, aarch64),
macOS and Windows.

## Install from source

From a checkout of the nav-rs repository:

```sh
python3 -m venv .venv
.venv/bin/pip install maturin numpy
.venv/bin/maturin develop -m crates/nav-py/Cargo.toml
```

It needs a Rust toolchain, and Python 3.9 or newer (one abi3 build serves every version).

## A first plan and a guarded step

```python
import nav_rs

world = nav_rs.room(6.0, 0.05, [(-0.1, -3.0, 0.1, 1.5)])   # int8 log-odds grid, numpy inside
cost = nav_rs.costmap(world, {"footprint": nav_rs.reference_footprint()})
path = nav_rs.plan(cost, (-2.0, 0.0, 0.0), (2.0, 0.0, 0.0))  # (N, 2) array, raises PlanError
sim = nav_rs.Sim(world, (-2.0, 0.0, 0.0))
tick = sim.step_with((0.2, 0.0))   # your own twist (v, w): guarded, muxed, integrated
print(tick.verdict, tick.pose)
```

To let the stack drive instead, give the simulator a goal and run it:
`sim.set_goal((2.0, 0.0, 0.0))`, then `sim.run(120.0)` returns the final state, `"succeeded"` when
the base arrives.

## What is exported

| Group | Names |
|---|---|
| Grids | `LogitGrid` (int8 log-odds, `from_occupancy` for an occupancy message's values), `CostGrid` (uint8 costs), `room`, `GRID_UNKNOWN`, the `COST_*` constants |
| Costmap and planning | `costmap`, `crop_costmap`, `plan`, `first_blocked`, `path_length`, `PlanError`, `reference_footprint` |
| Control | `Follower` (regulated pure pursuit), `Mppi`, `guard`, `ZoneLayer` |
| Speed zones | `SpeedZones` (polygons with a top speed), applied through `guard(..., speed_zones=...)` and `Sim.set_speed_zones` |
| Navigator | `Navigator` (a goal's supervision: `plan_request`, `plan_result`, `tick`, `judged`, `resolve`); `clear_around` |
| Goals | `check_goal` and `GoalRefusal` (the reason, the nearest free spot and a detail dict), `Places`, `Mission` |
| Sensing | `RangeScan`, `Mapper` (an occupancy grid from scans), `Localizer` (scans matched against a map) |
| Pose algebra | `compose`, `inverse`, `between` |
| Queries | `frontiers`, `next_goals`, `approach_goal`, `known_free`, `nearest_free`, `occupied_within`, `unknown_m` |
| Odometry | `Integrator` (`diff_drive` or `kiwi3`), which returns `Odometry` readings |
| Simulator | `Sim`, which returns a `Tick` per step; with `params["navigator"]` set it runs through the navigator and, while blocked, offers `report` and `resolve`. `scan`, `odom`, `believed`, `set_slip`, `set_correction` and `set_truth` model a range sensor, slipping odometry and the pose the stack believes |
| Parameters | `default_params(name)`: the defaults of a parameter set, as a dict to edit |

## Conventions

- A pose is a tuple `(x, y, yaw)` in metres and radians; a twist is `(v, w)` in m/s and rad/s.
- Frame: x forward at the start, y left, yaw counter-clockwise.
- Grids are numpy arrays of shape `(height, width)`, indexed `data[iy, ix]`, row 0 the lowest y,
  with a resolution in metres per cell and the origin of cell `(0, 0)`'s lower-left corner.
- A path is an array of shape (N, 2).
- `ValueError` is raised for non-finite input (a NaN or infinite pose, twist, resolution or
  keep-out); limits, follower, planner or odometry parameters their `validate` refuses; a `room`
  or a `Mapper` past 25,000,000 cells; a grid or `Mapper` origin more than 1e5 m from zero on
  either axis; a `Localizer.update` window with no extent (`xy` or `yaw` not above zero); and
  `plan(turning=False)` on a `LogitGrid`.
- Parameters are plain dicts. A missing key keeps its default; an unknown key raises
  `ValueError`, so a misspelt key cannot be silently ignored. A `controller` block takes only
  `kind`, `follow` and `mppi`, and an `mppi` block under `kind="rpp"` raises `ValueError`.
- A goal the planner refuses raises `PlanError`: `str(e)` is the reason (`no_path`, for one),
  and the error carries its `code` and whether it is `recoverable` or caused by a `keepout`.
- `check_goal` raises `GoalRefusal`: `str(e)` is the sentence, `e.reason` the name (`occupied`,
  `unknown`, `off_map`, ...), `e.nearest_free` a free spot near the goal or `None`, and
  `e.detail` the reason's own fields (`{"at": (x, y)}` for `occupied`).
- Times given to the `Navigator` and the `Mission` are float seconds (`now_s`), on any clock
  that does not go backwards. They read no clock of their own.
- States, reasons and choices are snake_case strings: `"following"`, `"blocked"`,
  `"given_up"`, and the four choices of a blocked report, `"reroute"`, `"wait"`, `"resume"`
  and `"abandon"`.

## Examples

Four scripts live in the repository's `crates/nav-py/examples` directory:

| Script | Shows |
|---|---|
| `quickstart.py` | the snippet above, then a goal driven to the end |
| `python_controller.py` | a plain Python callable as the controller inside the simulator, with the guard on its output |
| `plot_plan.py` | the costmap and a plan as numpy arrays, drawn with matplotlib when it is installed |
| `agentic_loop.py` | a goal blocked by a wall, its report printed and answered with `"abandon"`, then a goal refused by `check_goal` with the nearest free spot |

## MCP server

The wheel carries the same MCP server (stdio) as the Rust `nav-mcp` binary: tools for an agent to
load a map, plan, preview and drive a base in the simulator, every motion through the guard.

```sh
pip install pynav-rs
nav-mcp                      # or: python -m nav_rs.mcp
```

stdout is the transport. The file tools are on only when `NAV_MCP_DATA_DIR` names a directory.
From Python, `nav_rs.mcp.serve()` runs it in the calling process until the client closes stdin.
The tools are described in the repository's `crates/nav-rs/MCP.md`.

## Typing

The package ships type stubs (`_nav_rs.pyi`) with every signature, and a `py.typed` marker, so
type checkers and editors see the full API.

## More

The repository's top-level README covers the Rust crates, and its `docs` directory explains the
architecture and where learned components plug in. Licence: Apache-2.0.
