# Security policy

## Supported versions

| Version | Supported |
|---|---|
| latest 0.2.x | yes |
| older | no |

Fixes land on `main` and ship in the next patch version.

## Reporting a problem

Use the repository's private vulnerability reporting: the "Security" tab, then "Report a
vulnerability". Please do not open a public issue for a problem that is not fixed yet.

Send:

- the version or commit;
- the input: the grid, the pose, the twist and the parameters (a `sim::room` world is ideal, and a
  failing test is better still);
- what happened, and what should have happened.

What to expect: an acknowledgement within a week, then a fix or a plan once the report is triaged.
Reporters are credited in `CHANGELOG.md` unless they ask not to be.

## What counts

1. **A way round the guard.** An input for which `guard::guard` or `guard::guard_aimed` admits a
   command whose swept outline reaches a lethal cell of the crop it was given, or for which a call
   does not return.
2. **A panic, a hang or an unbounded allocation reachable from data a caller does not control:**
   an MCP tool argument or a JSON map (nav-rs's `mcp` feature), a Python argument (`nav-py`), a
   deserialised parameter file (the `serde` feature).
3. **Memory unsafety.** The one `unsafe` area is the NEON kernel in the MPPI cost of `nav-rs`.

## What does not

- A collision caused by a wrong map, a wrong pose, or a stale crop the caller marked fresh.
- Parameters the caller set to unsafe values.
- Anything that needs local code execution to begin with.

## What nav-rs is not

nav-rs is not a certified safety function. The guard checks a command against the map and the pose
it is given, and nothing else: it cannot see an obstacle the map does not hold, and it cannot stop a
base whose drivers ignore a zero twist. Keep a hardware emergency stop, and a safety layer of your
own, on any base that can hurt someone.
