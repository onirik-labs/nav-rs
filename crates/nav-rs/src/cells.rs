//! Grid cell encoding: the signed log-odds bytes a grid carries and the three predicates on them
//! the navigation code reads. Values are frozen: map writers encode cells with the same numbers.

#![deny(missing_docs)]

/// A cell nothing has ever observed. **Distinct from a cell observed to be 50/50**, which is
/// logit `0`: "I have looked and cannot tell" is not "I have never looked", and a nav stack
/// that confuses them drives into the second one.
///
/// `i8::MIN`, with [`GRID_LOGIT_CLAMP`] one short of `-127` so there is a dead value between
/// the most-free logit and this sentinel.
pub const GRID_UNKNOWN: i8 = i8::MIN;

/// Largest magnitude a stored logit may reach: +/-2.0 log-odds at 63 stored units per
/// log-odd, p ~ 0.88 / 0.12.
pub const GRID_LOGIT_CLAMP: i8 = 126;

/// The least-free known value a cleared cell is written with (the base's own footprint, or a
/// cell a map writer freed without a ray). A threshold stricter than it makes cleared cells
/// unknown.
pub const CLEARED_LOGIT: i8 = -1;

/// Whether a stored logit says occupied: above 50/50.
pub fn is_occupied(c: i8) -> bool {
    // The sentinel is negative, so `> 0` already excludes it.
    c > 0
}
