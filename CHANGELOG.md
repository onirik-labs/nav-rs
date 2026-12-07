# Changelog

All notable changes to the nav-rs crates. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the crates follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): while the version is 0.x, a breaking
change bumps the minor number and a patch release never removes or changes a public item.
The five crates share one version.

## [0.1.1]

### Fixed

- `guard::guard` and `guard::guard_aimed` stop a command they cannot sweep. A twist or a pose
  with a NaN or infinite field, and a sweep longer than 10 000 samples (an infinite stop time, a
  zero sample period, an absurd speed), return `Verdict::Stopped(StopReason::Collision)` with a
  zero twist. A turn target that is not finite counts as no target. A zero twist is admitted as
  it always is. Every finite command with a shorter sweep keeps its verdict.

### Added

- `mppi::Mppi::rollouts()`: the sampled control sequences of the last solve with their costs.
- `sim::Sim::controller()`: the simulator's controller, for inspection.
- Examples: `quickstart`, `bring_your_own_loop`, `custom_controller`, `keepout_zones`, `explore`
  (`nav-rs`), `wheel_odometry` (`nav-odometry`), `quickstart.py` and `plot_plan.py` (`nav-py`).
- `tools/media`: renders the README's animations and figures from seeded simulator runs
  (`just media`).
- A README per crate, `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue and pull request templates,
  `docs/roadmap.md`, and this file.
- Crate metadata: `rust-version` (1.93), `keywords`, `categories`, `readme`.

### Changed

- `planner` and `mppi` are directories of smaller files. Every public path is the same, and
  `crates/nav-rs/tests/paths.rs` imports each of them.
- `docs/removed-api.md` is folded into this file.

## [0.1.0]

The first tagged version: `nav-core`, `nav-rs`, `nav-odometry`, `nav-py` and `nav-mcp`.

For code written against an untagged revision, these are the public changes that led to it.

### Removed

- `nav_rs::mppi::cost_to_go(crop, x, y) -> Grid<f32>`. Nothing in the workspace called it. A
  caller that needs the field can build it from `costmap::INSCRIBED` with its own search.

### Changed

- `behaviors::ActParams::refusal` names the struct's own fields in its messages:
  `"dx_m and dy_m are at most max_m each"`, `"dyaw_rad is at most pi"`,
  `"a contact move is straight: dy_m = dyaw_rad = 0"`. Which requests are refused is unchanged.
- The grid queries in `nav_rs::explore` read cell classes, so they work on any log-odds grid and
  not only on one decoded from an occupancy message: `known_free`, `nearest_free` and `frontiers`
  take a cell as free when `explore::is_free` says so (observed, logit at most 0), and
  `occupied_within` takes it as occupied when `nav_core::cells::is_occupied` does (logit above 0).
  On a grid from `explore::decode` the answers are the same.
- `explore::Frontier::goal` is a `Pose2` with its heading in radians.
