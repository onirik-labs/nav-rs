---
name: nav-add-planner
description: Use when adding a path planner to nav-rs: the Planner trait, what a planner must honour, and the tests it must pass.
---

# Add a planner

Trait (`crates/nav-rs/src/planner/mod.rs`, with `PlanError`; the existing planners are in
`astar.rs`, `turning.rs`, `spin.rs` and `zones.rs` beside it, the path checks in `check.rs`):

```rust
pub trait Planner<Map: ?Sized = Grid<u8>> {
    fn plan(&mut self, map: &Map, start: Pose2, goal: Pose2) -> Result<Vec<(f64, f64)>, PlanError>;
}
```

Existing: `AStar`, `TurningAStar`, `SpinAStar`, `Through`, `ZonedAStar` (map is `Grid<i8>` logits).

Steps:
1. Implement the trait on a params struct (derive `serde` under `cfg_attr(feature = "serde")`, add `validate()` if it has knobs).
2. Respect the unknown-space policy, the footprint and `LETHAL`/`INSCRIBED` costs. Return a `PlanError` variant, never panic, for a goal in a wall or off the map.
3. The path is in the map frame, start to goal (or the goal moved within tolerance).
4. Tests: output passes `plan_valid` on the same costmap; no step crosses a lethal cell; unreachable and blocked goals give the right error; a case in `tests/scenarios.rs`; drive it through `sim` if selectable.
5. Run the nav-gates checks. A new public item is additive (fine in a MINOR or PATCH on 0.x only if nothing existing changes).

Do not change the frozen `PlanError` codes (`from_code`).
