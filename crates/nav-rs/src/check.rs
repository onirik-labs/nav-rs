//! The checks the parameter `validate` methods share, in one message form each.

/// Refuse the first `(name, value)` in `rows` that is not finite and > 0.
pub(crate) fn positive(rows: &[(&str, f64)]) -> Result<(), String> {
    for &(name, v) in rows {
        if !(v.is_finite() && v > 0.0) {
            return Err(format!("{name} {v} must be finite and > 0"));
        }
    }
    Ok(())
}

/// Refuse the first `(name, value)` in `rows` that is not finite and >= 0.
pub(crate) fn non_negative(rows: &[(&str, f64)]) -> Result<(), String> {
    for &(name, v) in rows {
        if !(v.is_finite() && v >= 0.0) {
            return Err(format!("{name} {v} must be finite and >= 0"));
        }
    }
    Ok(())
}
