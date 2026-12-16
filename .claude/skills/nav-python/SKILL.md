---
name: nav-python
description: Use to build, test or extend the nav-rs Python bindings (module nav_rs): maturin build, numpy grid conventions, GIL behavior and input checks.
---

# nav-py

The crate is `crates/nav-py` (cdylib `_nav_rs`, installed as `nav_rs._nav_rs` and re-exported by
`python/nav_rs/__init__.py`). Signatures live in `python/nav_rs/_nav_rs.pyi`; `tests/test_stubs.py`
fails when the stub and the module's exports differ.

Build and test into a repo-local venv (the `just py` recipe):

```sh
python3 -m venv .venv && .venv/bin/pip install maturin numpy pytest
VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH" maturin develop -m crates/nav-py/Cargo.toml
.venv/bin/pytest crates/nav-py/tests
.venv/bin/python crates/nav-py/examples/python_controller.py
.venv/bin/python crates/nav-py/examples/quickstart.py
.venv/bin/python crates/nav-py/examples/plot_plan.py
.venv/bin/python crates/nav-py/examples/agentic_loop.py
maturin build --release -m crates/nav-py/Cargo.toml     # abi3 wheel
```

Conventions:
- Grids are `LogitGrid` (int8; unknown is `GRID_UNKNOWN`, -128) and `CostGrid` (uint8), built from a
  2-D numpy array of exactly that dtype, shape `(height, width)`, `data[iy, ix]`, row 0 the lowest y,
  plus `res` and `origin`. A wrong dtype or ndim raises `TypeError`.
- Poses are `(x, y, theta)` in metres and radians; twists are `(v, w)`, m/s forward and rad/s
  counter-clockwise; paths are `(N, 2)` arrays.
- Parameters are dicts through the Rust serde derives: an unknown key raises, a missing key keeps
  its default (`default_params(name)` shows them). The `controller` block's reshape refuses a key
  other than `kind`, `follow` and `mppi`, and an `mppi` block under `kind="rpp"`.
- Non-finite poses, twists, paths, movers and keep-outs raise `ValueError` before reaching the
  stack. Grid query radii are clamped to the grid's diagonal so no scan is unbounded. Path
  points, pose and query `(x, y)`, crop centres, grid origins and `Mapper` origins farther than
  1e5 m from the origin (a georeferenced frame must be shifted to a local origin first), crop
  sides over 4096 cells (`crop_costmap`, a `Sim`'s `crop_cells`), a `room` or `Mapper` over 25
  million cells, `plan(turning=False)` on a `LogitGrid` and footprints that fail `validate()`
  raise `ValueError`.
- The MCP server: `nav_rs/mcp.py` (`serve()`, `main()`, the `nav-mcp` console script) calls the
  private `_mcp_serve`, built with nav-py's default `mcp` feature; it releases the GIL for the
  whole session. `tests/test_mcp.py` drives it over stdio.
- `costmap`, `crop_costmap`, `plan`, `first_blocked`, `Controller.step`, `nearest_free`, `frontiers`,
  the `Sim` steps and `Sim.set_goal`, `Sim.resume` and `Sim.resolve` release the GIL; do not hold
  Python locks across them.
- A Python policy drives the sim through `Sim.step_with((v, w))`, which guards it like any other
  twist. There is no unguarded path to the base model.
- Times for `Navigator` and `Mission` are float seconds (`now_s`), converted to nanoseconds
  inside. States, reasons and choices are snake_case strings; the four answers to a blocked
  report are `reroute`, `wait`, `resume` and `abandon`.
- `check_goal` raises `GoalRefusal` with `reason`, `nearest_free` and `detail` set on the
  instance; `tests/test_stubs.py` exempts the exceptions from its attribute check.
- Keep the layer thin: behaviour stays in Rust.

The build leaves `*.so`, `__pycache__` and `.pytest_cache` in the tree; `just clean-py` removes
them, and the denylist refuses them. `crates/nav-py/README.md` is the package's user-facing page.

Rust-side gates still apply (nav-gates skill).
