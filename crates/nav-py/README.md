# nav-rs for Python

Python bindings for the nav-rs navigation stack: costmap, A* planning, regulated pure pursuit,
MPPI, the safety guard, keep-out zones, frontier queries, wheel odometry and a kinematic
simulator, with numpy arrays in and out. The module is `nav_rs`.

The bindings are thin on purpose. Every behaviour is the Rust library's; this package only moves
numpy arrays and parameter dicts across, and releases the GIL while the stack works on data it
owns. It does not talk to a robot or build maps: you give it a grid and poses, it gives you paths,
twists and verdicts.

## Install from source

The package is not on PyPI yet. From a checkout of the nav-rs repository:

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
| Queries | `frontiers`, `known_free`, `nearest_free`, `occupied_within`, `unknown_m` |
| Odometry | `Integrator` (`diff_drive` or `kiwi3`), which returns `Odometry` readings |
| Simulator | `Sim`, which returns a `Tick` per step |
| Parameters | `default_params(name)`: the defaults of a parameter set, as a dict to edit |

## Conventions

- A pose is a tuple `(x, y, yaw)` in metres and radians; a twist is `(v, w)` in m/s and rad/s.
- Frame: x forward at the start, y left, yaw counter-clockwise.
- Grids are numpy arrays of shape `(height, width)`, indexed `data[iy, ix]`, row 0 the lowest y,
  with a resolution in metres per cell and the origin of cell `(0, 0)`'s lower-left corner.
- A path is an array of shape (N, 2).
- Non-finite input (a NaN or infinite pose, twist, resolution or keep-out) raises `ValueError`.
- Parameters are plain dicts. A missing key keeps its default; an unknown key raises
  `ValueError`, so a misspelt key cannot be silently ignored.
- A goal the planner refuses raises `PlanError`: `str(e)` is the reason (`no_path`, for one),
  and the error carries its `code` and whether it is `recoverable` or caused by a `keepout`.

## Examples

Three scripts live in the repository's `crates/nav-py/examples` directory:

| Script | Shows |
|---|---|
| `quickstart.py` | the snippet above, then a goal driven to the end |
| `python_controller.py` | a plain Python callable as the controller inside the simulator, with the guard on its output |
| `plot_plan.py` | the costmap and a plan as numpy arrays, drawn with matplotlib when it is installed |

## Typing

The package ships type stubs (`_nav_rs.pyi`) with every signature, and a `py.typed` marker, so
type checkers and editors see the full API.

## More

The repository's top-level README covers the Rust crates, and its `docs` directory explains the
architecture and where learned components plug in. Licence: Apache-2.0.
