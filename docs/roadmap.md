# Roadmap

Directions, not promises: nothing here has a date. A change that lands moves from this page to
`CHANGELOG.md`.

## Controllers and planners

- Holonomic bases in the controllers (the odometry crate already has Kiwi-3 kinematics).
- Obstacles that move on their own in MPPI's cost, past the constant-velocity movers it takes
  today.
- An any-angle or lattice planner behind the `Planner` trait.
- Speed zones known to the planner and the controllers; today the guard alone applies them.

## Learned and agentic navigation

See `docs/learned-navigation.md` for where these plug in.

- A learned local policy behind `Controller`, with the guard unchanged after it.
- Learned cost layers painted into the costmap.
- Dataset export from `Sim` (grids, poses, commands, verdicts) for imitation learning.
- An evaluation harness over `sim::room` worlds with fixed seeds.
- The MCP server on a real base, through `NavBackend`.
- Goals named by what is seen, past named places.
- The blocked choices the navigator does not carry out: push, pick and place, ask a person.

## Simulator

- Several bases in one world.
- Latency models.
- Localisation without a prior pose.

## Packaging

- Releases on crates.io and PyPI, wheels, docs.rs.
- An MSRV job, `cargo semver-checks` and `just media-check` in CI.
