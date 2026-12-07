# Roadmap

Directions, not promises: nothing here has a date. A change that lands moves from this page to
`CHANGELOG.md`.

## Next breaking release (0.2)

- A `StopReason` of its own for a command that cannot be swept (a non-finite twist or pose, a
  sweep too long to sample). Today it is reported as `StopReason::Collision`.
- `#[non_exhaustive]` on `StopReason`, `Verdict`, `PlanError` and `AbortReason`, decided together
  with the variant above.
- `GuardParams::validate`, like the other parameter types have (a zero or negative `sample_s`).
- One name for each of `explore::FREE` (an `i8` logit) and `costmap::FREE` (a `u8` cost), and for
  the two `occupied_within` (`explore` reads logits, `footprint` reads costs).
- One sampling step for unknown length along a path: `explore::unknown_m` samples every half cell
  and `blocked::options::unknown_length_m` every quarter cell.

## Controllers and planners

- Holonomic bases in the controllers (the odometry crate already has Kiwi-3 kinematics).
- Moving obstacles in MPPI's cost.
- An any-angle or lattice planner behind the `Planner` trait.
- A scenario test for cluttered rooms in which RPP is held by the guard and MPPI goes round.

## Learned and agentic navigation

See `docs/learned-navigation.md` for where these plug in.

- A learned local policy behind `Controller`, with the guard unchanged after it.
- Learned cost layers painted into the costmap.
- Dataset export from `Sim` (grids, poses, commands, verdicts) for imitation learning.
- An evaluation harness over `sim::room` worlds with fixed seeds.
- The MCP server on a real base, through `NavBackend`.
- Richer agent tools: semantic goals, an explanation of why a goal was refused.

## Simulator

- Range sensors with noise, so a map is built rather than given.
- Several bases in one world.
- Slip and latency models.

## Packaging

- Releases on crates.io and PyPI, wheels, docs.rs.
- An MSRV job, `cargo semver-checks` and `just media-check` in CI.
