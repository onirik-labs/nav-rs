# Learned navigation

Interfaces only. nav-rs ships no model, dataset or training code. This page says where learned
components plug in and what they may not skip.

Rule: any policy proposes, `guard` disposes. Whatever produces a twist, the twist goes
`-> guard -> mux -> base`.

## Learned local controller

The seam is the `Controller` trait in `crates/nav-rs/src/controller.rs`: `new_path`,
`note_stopped`, `done`, `remaining`, `step(base, input) -> ControlStep`, and the optional
`turning_to` and `prepare`. `ControlInput` carries the pose, the path, the crop costmap, movers, `dt`
and the footprint. A learned controller implements the trait and returns a `ControlStep` with its twist.

`LocalController` is a closed enum (`Rpp`, `Mppi`) so the built-in tick stays a `match`. A custom
variant is added only if it costs nothing on those two; otherwise it is the first planned API change.
Until then, run a custom controller by calling `Controller::step` yourself, or through the simulator's
`Sim::step_with`, which guards the twist you pass. `crates/nav-rs/examples/custom_controller.rs`
does both: its own `Controller`, stepped by hand, each twist through `Sim::step_with`.

## Learned planner or cost

Two shapes, both without touching the stack:

1. **Extra cost layer.** A model produces a `Grid<u8>` (or `Grid<i8>` logits). Merge it with the
   geometric costmap, keeping the cost scale (`LETHAL` 254, `NO_INFORMATION` 255) so the guard still
   sees obstacles.
2. **A path from a model.** Implement `planner::Planner` (or just produce `Vec<(f64, f64)>`) and
   validate with `plan_valid` / `first_blocked` against the current costmap before following it.

## End-to-end policies

Image or VLA to twist policies skip the planner and the controller. They do not skip the envelope:
the policy's twist is passed to `guard::guard_aimed` with the current crop and keep-outs, and the
result goes to the mux. A policy that is stopped should be told (`note_stopped`-style) so it does not
integrate a command that never ran. There is no API that sends a policy twist to a base unguarded.
The guard stops a twist that is not finite; a policy should still check its own output, because
a stop every tick is a policy that does nothing.

## Python bridge

`nav-py` exposes the guard and the simulator. A Python policy is any callable that returns a twist
`(v, w)` (m/s forward, rad/s counter-clockwise); `nav_rs.Sim.step_with((v, w))` runs it through the
same guard, mux and base model as the built-in controllers and returns a `Tick` with the verdict.
Outside the sim, `nav_rs.guard(cmd, pose, crop, ...)` is the same check on its own. A non-finite
twist or pose raises `ValueError` before it reaches the guard.
`crates/nav-py/examples/python_controller.py` is the worked example.

## Data logging format

Proposed, not implemented: no writer ships yet, and no dataset. One record per control tick, for
imitation learning or evaluation, as JSON Lines:

| Field | Meaning |
|---|---|
| `t_s` | seconds since start |
| `pose` | `[x_m, y_m, theta_rad]` after the tick |
| `observation` | what the policy saw: the crop costmap window (row-major `u8`, with origin and resolution) and the goal in the robot frame |
| `asked` | the twist the policy proposed `[v, w]` |
| `verdict` | `Admit`, `Slowed` or `Stopped:<reason>` from the guard |
| `cmd` | the twist the base held `[v, w]` |

`Tick` in `sim.rs` already carries `t_s`, `pose`, `asked`, `verdict` and `cmd`; the observation is
the caller's to record (`Sim::crop` and `Sim::goal` give it).
