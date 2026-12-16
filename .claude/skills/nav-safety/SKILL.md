---
name: nav-safety
description: Use when touching guard, collision checks in the planner, the mux, or any code that produces a base command in nav-rs: what the guard guarantees, what may never bypass it, and how to check a change with a mutation.
---

# Safety

`guard::guard` / `guard_aimed` / `guard_zoned` take a proposed twist, the pose, the crop costmap,
its age, keep-out circles (and, zoned, speed zones), the base model and `GuardParams`. They return
the twist to send and a `Verdict` (`Admit`, `Slowed`, `Limited`, `Stopped(reason)`). Reasons:
`NoCostmap`, `StaleCostmap`, `Collision`, `TurnBlocked`, `Keepout`, `Unsweepable`. A stop is
`DiffTwist::ZERO`. Both enums are `#[non_exhaustive]`.

Guarantees: no costmap or an old one stops the base; the outline is swept over the stopping horizon
and an occupied cell on it stops or slows; a keep-out is checked before cost; a turn in place with an
occupied cell in the swept area is blocked; a command whose sweep enters a speed zone has its forward
speed held to the zone's top speed (`w` scaled with it, same curvature) before the sweep is
judged; a turn in place is not limited.

Between samples a box is judged wherever an occupied cell is in reach, so no point of its outline
moves more than a quarter cell between two judged poses. Where that takes more than 32 poses a
sample, a box in contact with a cell (one under it, or within the rest of the step of it) is slowed
on the same arc until 32 do, and the verdict is `Slowed`. Any other box is judged at 32 poses with
the outline grown by the rest of the step. A cell already under the box may be left, never pressed
deeper. A circle is judged at the samples alone.

Non-finite input: a twist, a pose or a turn target (`Aimed::turn_to`) that is not finite, and a
sweep too long to sample (an absurd twist, an infinite or NaN stop time, a zero or NaN
`sample_s`), a negative stop time (an acceleration limit that is not positive) and a keep-out
that is not finite or has no positive radius are stopped as `StopReason::Unsweepable`; a
non-finite turn target is no target, so the turn is judged on the corner circle. A zero twist is
admitted whatever the pose: it moves nothing. `GuardParams::validate` refuses a set the guard
cannot use; the guard calls it on every non-zero twist and stops a refused set as
`StopReason::Unsweepable`, and `SimParams::validate` calls it too.
`nav-py` raises `ValueError` before the stack sees a non-finite number, and the MCP server takes
only goals.

The navigator proposes, the guard disposes: a host runs exactly one guard pass on each
`Navigator::tick` proposal and tells the verdict back with `judged`.

Never:
- send a twist to a base, the mux or the sim without the guard (including operator, learned, navigator and caller twists);
- widen a threshold or skip a check to make a test pass;
- renumber frozen codes (`state`, `planner`, `costmap`, `zones`).

Check a change with a mutation: alter the stop distance or the lethal check in `guard.rs`,
`planner/astar.rs` or `planner/check.rs` (for example, make the sweep one step shorter), run
`cargo test --workspace`, and require a failure. The between-sample judging lives in
`sweep_parts`, `in_contact`, `fit_contact`, `near_reach` and `crosses_between` in `guard.rs`; the
guard's tests are in `guard/tests.rs` and `guard/speed_tests.rs`.
If every test stays green, add the missing test before you keep the change. Restore the mutation.
Then run the nav-gates checks and `just bench` (decision hash unchanged).
