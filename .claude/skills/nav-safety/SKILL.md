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

Non-finite input: a twist, a pose or a turn target (`Aimed::turn_to`) that is not finite, and a
sweep longer than 10 000 samples (an absurd twist, an infinite or NaN stop time, a zero or NaN
`sample_s`), are stopped as `StopReason::Collision`; a non-finite turn target is no target, so the
turn is judged on the corner circle. A zero twist is admitted whatever the pose: it moves nothing.
The parameters themselves are not validated: a negative `sample_s` is the caller's error.
`nav-py` raises `ValueError` before the stack sees a non-finite number, and the MCP server takes
only goals.

Never:
- send a twist to a base, the mux or the sim without the guard (including operator, learned and caller twists);
- widen a threshold or skip a check to make a test pass;
- renumber frozen codes (`state`, `planner`, `costmap`, `zones`).

Check a change with a mutation: alter the stop distance or the lethal check in `guard.rs`,
`planner/astar.rs` or `planner/check.rs` (for example, make the sweep one step shorter), run
`cargo test --workspace`, and require a failure.
If every test stays green, add the missing test before you keep the change. Restore the mutation.
Then run the nav-gates checks and `just bench` (decision hash unchanged).
