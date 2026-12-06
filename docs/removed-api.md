# Removed and moved public API

Every public item removed from the nav-rs crates or moved to a new path, with the reason. Read
this before you move a dependent crate onto a new nav-rs revision. Paths are nav-rs paths:
`nav_core::…`, `nav_rs::…`, `nav_odometry::…`.

## Simplify pass (dead code, duplicates)

### Removed

| Path | Why |
|---|---|
| `nav_rs::mppi::cost_to_go(crop, x, y) -> Grid<f32>` | Nothing in nav-rs called it: no code, test or example. It was a thin public wrapper. MPPI's detour field calls the private `cost_to_go_through` with its own blocked-cell predicate, and that is unchanged. A consumer that needs the field can rebuild it from `costmap::INSCRIBED` with its own search. |

Every other `pub` item in `nav-core`, `nav-rs` and `nav-odometry` still resolves at its
current path, and so does every path in `crates/*/tests/paths.rs`.

Enum variants and struct fields were not removed: variants carry wire codes, and fields are
configuration keys under `deny_unknown_fields`.

### Changed return values

| Item | Before | Now | Why |
|---|---|---|---|
| `behaviors::ActParams::refusal` | three messages named keys and units that are not part of this API (a yaw in degrees) | `"dx_m and dy_m are at most max_m each"`, `"dyaw_rad is at most pi"`, `"a contact move is straight: dy_m = dyaw_rad = 0"` | The messages name the struct's own fields and the function's own argument. The other messages and every `None`/`Some` decision are unchanged. A dependent crate that matches these strings (in a test, or to rephrase them for its users) must match the new text or map the refusal itself. |

### Internal changes (no public path is affected)

| What | Change |
|---|---|
| `nav_rs::explore::unknown_m` and `nav_rs::blocked::options::unknown_length_m` | Both now call one crate-private kernel, `explore::unknown_along(grid, path, step)`. Signatures, sampling steps (half a cell and a quarter cell) and results are unchanged, bit for bit. |
| Unit-test fixtures | A test-only module `nav_rs::test_support` (`cfg(test)`, not part of the API) now holds the copies that were the same in every file: `base()`, `floor()`, `OCC`, `SEEN_FREE`. The integration tests share `tests/common/mod.rs` (`pose`, `LIMITS`). |
| `wrap` tests | The wrap tests in `nav_rs` tested `nav_core::wrap_pi` through its re-export. They now live in `nav-core`, beside the function. The re-export `nav_rs::wrap` stays. |

### Ported onto `Grid<i8>` (`nav_rs::explore`)

The grid queries were written for a grid decoded from an occupancy message, whose cells hold only
three values. Ported onto log-odds grids, they read the cell classes instead:

| Query | On a decoded grid | On any log-odds grid |
|---|---|---|
| `known_free`, `nearest_free`, `frontiers` (free cells) | a cell equal to `FREE` | `explore::is_free`: observed and not occupied (logit `<= 0`) |
| `occupied_within` | a cell equal to `OCCUPIED` | `nav_core::cells::is_occupied` (logit `> 0`) |
| `Frontier::goal` | heading in degrees | a `Pose2`, heading in radians |

On a grid from `explore::decode` every answer is the same as before, bit for bit.
