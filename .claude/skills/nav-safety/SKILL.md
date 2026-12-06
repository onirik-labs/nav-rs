---
name: nav-safety
description: Use when touching guard, collision checks in the planner, the mux, or any code that produces a base command in nav-rs: what the guard guarantees, what may never bypass it, and how to check a change with a mutation.
---

# Safety

`guard::guard` / `guard_aimed` take a proposed twist, the pose, the crop costmap, its age, keep-out
circles, the base model and `GuardParams`. They return the twist to send and a `Verdict`
(`Admit`, `Slowed`, `Stopped(reason)`). Reasons: `NoCostmap`, `StaleCostmap`, `Collision`,
`TurnBlocked`, `Keepout`. A stop is `DiffTwist::ZERO`.

Guarantees: no costmap or an old one stops the base; the outline is swept over the stopping horizon
and an occupied cell on it stops or slows; a keep-out is checked before cost; a turn in place with an
occupied cell in the swept area is blocked.

Precondition: the inputs are finite. The guard does not screen them. A NaN twist or pose is
admitted unchanged: the sweep runs one sample and finds no cell under a NaN position. An infinite
twist makes the sweep's sample count `usize::MAX`, so the call never returns. `nav-py` raises
`ValueError` first, and the MCP server takes only goals. A Rust caller feeding `guard`,
`Sim::step_with` or `Sim::teleop` from a policy, a network or a parser must check
`is_finite()` itself.

Never:
- send a twist to a base, the mux or the sim without the guard (including operator, learned and caller twists);
- widen a threshold or skip a check to make a test pass;
- renumber frozen codes (`state`, `planner`, `costmap`, `zones`).

Check a change with a mutation: alter the stop distance or the lethal check in `planner.rs` / `guard.rs`
(for example, make the sweep one step shorter), run `cargo test --workspace`, and require a failure.
If every test stays green, add the missing test before you keep the change. Restore the mutation.
Then run the nav-gates checks and `just bench` (decision hash unchanged).
