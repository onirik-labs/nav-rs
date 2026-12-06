//! Python bindings for the nav-rs navigation stack: the module `nav_rs`.
//!
//! Thin on purpose: every behaviour is the library's. This crate only moves numpy arrays and
//! parameter dicts across, and releases the GIL while the stack works on data it owns.

mod control;
mod convert;
mod grid;
mod odometry;
mod planning;
mod sim;

use pyo3::prelude::*;

use nav_core::cells::GRID_UNKNOWN;
use nav_rs::costmap::{CostParams, FREE, INSCRIBED, LETHAL, NO_INFORMATION};
use nav_rs::follow::{FollowParams, Limits};
use nav_rs::guard::GuardParams;
use nav_rs::mppi::MppiParams;
use nav_rs::planner::PlanOpts;
use nav_rs::sim::SimParams;

/// The defaults of one parameter set, as the dict it is passed as: `cost`, `plan`, `follow`,
/// `limits`, `guard`, `mppi` or `sim`.
#[pyfunction]
fn default_params<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    match name {
        "cost" => convert::to_dict(py, &CostParams::default(), None),
        "plan" => convert::to_dict(py, &PlanOpts::default(), None),
        "follow" => convert::to_dict(py, &FollowParams::default(), None),
        "limits" => convert::to_dict(py, &Limits::default(), None),
        "guard" => convert::to_dict(py, &GuardParams::default(), None),
        "mppi" => convert::to_dict(py, &MppiParams::default(), None),
        "sim" => convert::to_dict(py, &SimParams::default(), None),
        other => Err(convert::value_error(format!(
            "no parameter set {other:?}; one of cost, plan, follow, limits, guard, mppi, sim"
        ))),
    }
}

/// A reference two-wheel base's padded outline, as a footprint dict.
#[pyfunction]
fn reference_footprint(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    convert::to_dict(py, &nav_rs::footprint::REFERENCE_BOX, Some("footprint"))
}

#[pymodule]
fn _nav_rs(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<grid::LogitGrid>()?;
    m.add_class::<grid::CostGrid>()?;
    m.add_class::<control::Controller>()?;
    m.add_class::<control::Follower>()?;
    m.add_class::<control::Mppi>()?;
    m.add_class::<control::Step>()?;
    m.add_class::<control::Guarded>()?;
    m.add_class::<planning::ZoneLayer>()?;
    m.add_class::<planning::Frontier>()?;
    m.add_class::<sim::Sim>()?;
    m.add_class::<sim::Tick>()?;
    m.add_class::<odometry::Integrator>()?;
    m.add_class::<odometry::Odometry>()?;
    m.add("PlanError", py.get_type::<convert::PlanError>())?;
    m.add_function(wrap_pyfunction!(control::guard, m)?)?;
    m.add_function(wrap_pyfunction!(planning::costmap, m)?)?;
    m.add_function(wrap_pyfunction!(planning::crop_costmap, m)?)?;
    m.add_function(wrap_pyfunction!(planning::plan, m)?)?;
    m.add_function(wrap_pyfunction!(planning::first_blocked, m)?)?;
    m.add_function(wrap_pyfunction!(planning::path_length, m)?)?;
    m.add_function(wrap_pyfunction!(planning::frontiers, m)?)?;
    m.add_function(wrap_pyfunction!(planning::known_free, m)?)?;
    m.add_function(wrap_pyfunction!(planning::nearest_free, m)?)?;
    m.add_function(wrap_pyfunction!(planning::occupied_within, m)?)?;
    m.add_function(wrap_pyfunction!(planning::unknown_m, m)?)?;
    m.add_function(wrap_pyfunction!(sim::room, m)?)?;
    m.add_function(wrap_pyfunction!(default_params, m)?)?;
    m.add_function(wrap_pyfunction!(reference_footprint, m)?)?;
    // The cell encodings a caller writing its own grids needs.
    m.add("GRID_UNKNOWN", GRID_UNKNOWN)?;
    m.add("COST_FREE", FREE)?;
    m.add("COST_INSCRIBED", INSCRIBED)?;
    m.add("COST_LETHAL", LETHAL)?;
    m.add("COST_NO_INFORMATION", NO_INFORMATION)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
