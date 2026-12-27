---
name: nav-add-controller
description: Use when adding a local controller (path follower, learned or classical) to nav-rs: the Controller trait, the guard contract and the tests.
---

# Add a controller

Trait (`crates/nav-rs/src/controller.rs`): `new_path`, `note_stopped`, `done`, `remaining(pose, path)`,
`step(base, &ControlInput) -> ControlStep`, optional `turning_to`, `prepare`, `follows_legs` and `legs_ahead`. `ControlInput`
has the pose, path (as legs too, for one whose `follows_legs` says so), crop costmap, movers, `dt` and footprint. Reference implementations: `Follower` (RPP), `MppiFollower`, `LegFollower` and `CurveFollower`; `crates/nav-rs/examples/custom_controller.rs` is a minimal one of your own, guarded on every tick.

Rules:
- The twist you return is a proposal. The guard may stop it; the caller then calls `note_stopped`, so do not integrate state on the assumption it ran.
- Set `fell_back` and the rollout counts honestly in `ControlStep`.
- `LocalController` is a closed enum so the hot path is a `match`. Add a variant (and a `ControllerSpec` arm) only if RPP and MPPI do not slow down; otherwise use your type directly through `Sim::step_with` and record the API gap in `docs/learned-navigation.md`.

Tests: reaches the goal in `tests/sim_loop.rs`; the guard stops it when the path is blocked; `done()`
becomes true at the goal; `note_stopped` does not wind up state. Then the nav-gates checks.
