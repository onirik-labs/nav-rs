//! What crosses the boundary: parameter dicts, poses, paths and the one exception.
//!
//! Parameters are plain dicts. They go through `json` and the library's own serde derives, so a
//! key the library does not know is an error and a key left out keeps its default; there is no
//! second copy of any parameter struct here. Three shapes are friendlier than serde's own and are
//! reshaped in both directions: `footprint`, `budget` and `controller`.

use nav_rs::Pose2;
use nav_rs::controller::Mover;
use nav_rs::costmap::Circle;
use numpy::{AllowTypeChange, PyArray2, PyArrayLike2};
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

pyo3::create_exception!(
    nav_rs,
    PlanError,
    PyException,
    "No plan: the exception `plan` and `Sim.set_goal` raise."
);

pyo3::create_exception!(
    nav_rs,
    GoalRefusal,
    PyException,
    "A goal refused before or by the planner: the exception `check_goal` raises."
);

/// `PlanError` carrying the library's stable wire code and variant name.
pub fn plan_error(py: Python<'_>, e: nav_rs::planner::PlanError) -> PyErr {
    let err = PlanError::new_err(e.name());
    let value = err.value(py);
    // Setting an attribute on a fresh exception instance cannot fail.
    let _ = value.setattr("code", e as u8);
    let _ = value.setattr("recoverable", e.is_recoverable());
    let _ = value.setattr("keepout", e.is_keepout());
    let _ = value.setattr("from_start", e.depends_on_start());
    err
}

/// The `PlanError` a Python value names: a `PlanError` the bindings raised (its `code`), or the
/// error's snake_case name.
pub fn plan_error_of(obj: &Bound<'_, PyAny>) -> PyResult<nav_rs::planner::PlanError> {
    use nav_rs::planner::PlanError as E;
    if let Ok(code) = obj.getattr("code").and_then(|c| c.extract::<u8>()) {
        return E::from_code(code)
            .ok_or_else(|| value_error(format!("no plan error has code {code}")));
    }
    if let Ok(name) = obj.extract::<String>() {
        return (1..=u8::MAX)
            .filter_map(E::from_code)
            .find(|e| e.name() == name)
            .ok_or_else(|| value_error(format!("no plan error is named {name:?}")));
    }
    Err(value_error(
        "error must be a PlanError the bindings raised, or a plan error's name",
    ))
}

/// The largest time a call takes, seconds: about 290 years, far inside a `u64` of nanoseconds.
pub const MAX_TIME_S: f64 = 9.0e9;

/// `now_s` seconds as the nanoseconds the stack counts in: finite, not negative.
pub fn now_ns(now_s: f64) -> PyResult<u64> {
    if !(now_s.is_finite() && (0.0..=MAX_TIME_S).contains(&now_s)) {
        return Err(value_error(format!(
            "now_s must be finite, 0 to {MAX_TIME_S}, got {now_s}"
        )));
    }
    Ok((now_s * 1e9).round() as u64)
}

/// `(state, abort reason)`: `idle`, `planning`, `following`, `succeeded`, `aborted`, `canceled`,
/// `paused_teleop`, `blocked` or `acting`; the reason only for `aborted`.
pub fn state_name(s: nav_rs::state::NavState) -> (String, Option<String>) {
    match s {
        nav_rs::state::NavState::Aborted(r) => ("aborted".into(), Some(snake(&format!("{r:?}")))),
        s => (snake(&format!("{s:?}")), None),
    }
}

pub fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// `values` when every one is finite, a `ValueError` naming `what` otherwise: nothing non-finite
/// crosses into the stack from here, and the caller is told why. (The guard would stop a
/// non-finite twist, silently.)
pub fn finite<const N: usize>(what: &str, values: [f64; N]) -> PyResult<[f64; N]> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(values)
    } else {
        Err(value_error(format!(
            "{what} must be finite, got {values:?}"
        )))
    }
}

/// A point's `(x, y)`, metres: finite and within [`MAX_COORD_M`] of the origin. Cell arithmetic
/// on a point far past that saturates, and a debug build panics on the overflow.
pub fn point(what: &str, xy: [f64; 2]) -> PyResult<[f64; 2]> {
    if xy.iter().all(|v| v.is_finite() && v.abs() <= MAX_COORD_M) {
        Ok(xy)
    } else {
        Err(value_error(format!(
            "{what} must be finite, within {MAX_COORD_M} m of the origin, got {xy:?}"
        )))
    }
}

/// A radius or reach for the grid queries: finite and not negative. The queries scan a square
/// of that half-side under the GIL, so it is clamped to the grid's diagonal, which already
/// covers every cell from any point on the grid: the answer is the same, the scan is bounded.
pub fn query_radius(g: &nav_rs::Grid<i8>, what: &str, r: f64) -> PyResult<f64> {
    if !(r.is_finite() && r >= 0.0) {
        return Err(value_error(format!(
            "{what} must be finite and >= 0, got {r}"
        )));
    }
    Ok(r.min((g.width as f64).hypot(g.height as f64) * g.res))
}

/// The largest crop side a call takes, cells: a crop is allocated whole, padded by the inflation
/// margin, so an unbounded side is an allocation that aborts the interpreter.
pub const MAX_CROP_CELLS: usize = 4096;

/// A crop side in cells: at least one, at most [`MAX_CROP_CELLS`].
pub fn crop_side(what: &str, side: usize) -> PyResult<usize> {
    if (1..=MAX_CROP_CELLS).contains(&side) {
        Ok(side)
    } else {
        Err(value_error(format!(
            "{what} {side} must be 1 to {MAX_CROP_CELLS} cells"
        )))
    }
}

/// `NoPath` -> `no_path`: the spelling every name takes in Python.
pub fn snake(camel: &str) -> String {
    let mut out = String::new();
    for (i, c) in camel.chars().enumerate() {
        if c.is_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

/// Python spelling -> serde's, in place, everywhere in `v`.
fn reshape_in(v: &mut Value) -> Result<(), String> {
    match v {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                match key.as_str() {
                    "footprint" => footprint_in(child),
                    "budget" => {
                        // A negative or non-finite one is left a number: serde refuses it.
                        if let Some(s) = child.as_f64().filter(|s| s.is_finite() && *s >= 0.0) {
                            *child = json!({"secs": s.trunc() as u64, "nanos": (s.fract() * 1e9).round() as u32});
                        }
                    }
                    "controller" => controller_in(child)?,
                    _ => {}
                }
                reshape_in(child)?;
            }
        }
        Value::Array(a) => a.iter_mut().try_for_each(reshape_in)?,
        _ => {}
    }
    Ok(())
}

fn footprint_in(v: &mut Value) {
    let Some(map) = v.as_object_mut() else { return };
    let tag = if map.contains_key("left_m") {
        "Hull"
    } else if map.contains_key("radius_m") {
        "Circle"
    } else if map.contains_key("x_min_m") {
        "Rect"
    } else {
        return;
    };
    *v = json!({ tag: v.take() });
}

/// `{"kind": "rpp" | "mppi", "follow": {...}, "mppi": {...}}` -> `ControllerSpec`. Any other
/// key, or an `mppi` block under `"rpp"`, is refused: the reshaped value has no place for it,
/// so it would be dropped unread.
fn controller_in(v: &mut Value) -> Result<(), String> {
    let Some(map) = v.as_object_mut() else {
        return Ok(());
    };
    const KEYS: [&str; 3] = ["kind", "follow", "mppi"];
    let is_rpp = match map.get("kind").and_then(Value::as_str) {
        Some(k @ ("rpp" | "mppi")) => k == "rpp",
        // Left as it is: the deserialiser names what is wrong.
        _ => return Ok(()),
    };
    if let Some(extra) = map.keys().find(|k| !KEYS.contains(&k.as_str())) {
        return Err(format!(
            "unknown controller key {extra:?}: expected one of {KEYS:?}"
        ));
    }
    if is_rpp && map.contains_key("mppi") {
        return Err("an `mppi` block needs `kind` \"mppi\", not \"rpp\"".into());
    }
    let follow = map.remove("follow").unwrap_or_else(|| json!({}));
    let mppi = map.remove("mppi").unwrap_or_else(|| json!({}));
    *v = if is_rpp {
        json!({"Rpp": follow})
    } else {
        json!({"Mppi": {"follow": follow, "mppi": mppi}})
    };
    Ok(())
}

/// serde's spelling -> Python's, in place, everywhere in `v`.
fn reshape_out(v: &mut Value) {
    match v {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                match key.as_str() {
                    "footprint" => {
                        let tags = ["Circle", "Rect", "Hull"];
                        if let Some(inner) = child
                            .as_object_mut()
                            .and_then(|m| tags.iter().find_map(|tag| m.remove(*tag)))
                        {
                            *child = inner;
                        }
                    }
                    "budget" => {
                        if let (Some(s), Some(n)) =
                            (child["secs"].as_f64(), child["nanos"].as_f64())
                        {
                            *child = json!(s + n * 1e-9);
                        }
                    }
                    "controller" => controller_out(child),
                    _ => {}
                }
                reshape_out(child);
            }
        }
        Value::Array(a) => a.iter_mut().for_each(reshape_out),
        _ => {}
    }
}

fn controller_out(v: &mut Value) {
    let Some(map) = v.as_object_mut() else { return };
    *v = if let Some(follow) = map.remove("Rpp") {
        json!({"kind": "rpp", "follow": follow})
    } else if let Some(mut both) = map.remove("Mppi") {
        json!({"kind": "mppi", "follow": both["follow"].take(), "mppi": both["mppi"].take()})
    } else {
        return;
    };
}

/// A parameter set from a dict (or `None` for the defaults). `key` names a set that lives under
/// one key of the shapes above, such as `"footprint"`, for a bare value.
pub fn params<T: DeserializeOwned + Default>(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
    key: Option<&str>,
) -> PyResult<T> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(T::default());
    };
    let text: String = py
        .import("json")?
        .call_method1("dumps", (obj,))?
        .extract()?;
    let mut v: Value = serde_json::from_str(&text).map_err(value_error)?;
    if let Some(key) = key {
        v = json!({ key: v });
    }
    reshape_in(&mut v).map_err(value_error)?;
    if let Some(key) = key {
        v = v[key].take();
    }
    serde_json::from_value(v).map_err(value_error)
}

/// A parameter set as a dict.
pub fn to_dict<'py, T: Serialize>(
    py: Python<'py>,
    t: &T,
    key: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut v = serde_json::to_value(t).map_err(value_error)?;
    if let Some(key) = key {
        v = json!({ key: v });
    }
    reshape_out(&mut v);
    if let Some(key) = key {
        v = v[key].take();
    }
    py.import("json")?.call_method1("loads", (v.to_string(),))
}

/// The largest `|x|` or `|y|` of a path point, metres: far past any map. The path checks walk a
/// segment cell by cell, so a point at 1e300 m would hold the call for good.
pub const MAX_COORD_M: f64 = 1e5;

/// A path as `(x, y)` pairs: an `(N, 2)` array or a list of pairs, at least `min` of them.
pub fn path(a: &PyArrayLike2<'_, f64, AllowTypeChange>, min: usize) -> PyResult<Vec<(f64, f64)>> {
    let view = a.as_array();
    if view.ncols() != 2 || view.nrows() < min {
        return Err(value_error(format!(
            "a path is an (N, 2) array with N >= {min}, got shape {:?}",
            view.shape()
        )));
    }
    if !view.iter().all(|v| v.is_finite() && v.abs() <= MAX_COORD_M) {
        return Err(value_error(format!(
            "a path's points must be finite, within {MAX_COORD_M} m of the origin"
        )));
    }
    Ok(view.rows().into_iter().map(|r| (r[0], r[1])).collect())
}

/// Points as an `(N, 2)` array: a path's `(x, y)` pairs or a scan's `[x, y]` returns.
pub fn points_out<'py, P: Copy + Into<[f64; 2]>>(
    py: Python<'py>,
    pts: &[P],
) -> Bound<'py, PyArray2<f64>> {
    let flat: Vec<f64> = pts.iter().flat_map(|&p| p.into()).collect();
    let arr =
        numpy::ndarray::Array2::from_shape_vec((pts.len(), 2), flat).expect("two values per point");
    PyArray2::from_owned_array(py, arr)
}

/// A pose as Python's `(x, y, theta)`.
pub fn pose_out(p: Pose2) -> (f64, f64, f64) {
    (p.x_m, p.y_m, p.theta_rad)
}

/// Moving obstacles from `(x, y, vx, vy, r)` rows, `None` for none; each row finite.
pub fn movers(rows: Option<Vec<[f64; 5]>>) -> PyResult<Vec<Mover>> {
    rows.unwrap_or_default()
        .into_iter()
        .map(|m| {
            let [x, y, vx, vy, r] = finite("a mover", m)?;
            Ok(Mover { x, y, vx, vy, r })
        })
        .collect()
}

/// Keep-out discs from `(x, y, r)` rows, `None` for none; each row finite.
pub fn keepouts(rows: Option<Vec<[f64; 3]>>) -> PyResult<Vec<Circle>> {
    rows.unwrap_or_default()
        .into_iter()
        .map(|c| {
            let [x, y, r] = finite("a keep-out", c)?;
            Ok(Circle { x, y, r })
        })
        .collect()
}
