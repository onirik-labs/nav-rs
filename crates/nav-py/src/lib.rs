//! Python bindings for the nav-rs navigation stack: the module `nav_rs`.
//!
//! Thin on purpose: every behaviour is the library's. This crate only moves numpy arrays and
//! parameter dicts across, and releases the GIL while the stack works on data it owns.

mod control;
mod convert;
mod grid;
#[cfg(feature = "mcp")]
mod mcp;
mod navigation;
mod odometry;
mod planning;
mod sensing;
mod sim;

use pyo3::prelude::*;

use nav_rs::cells::GRID_UNKNOWN;
use nav_rs::costmap::{CostParams, FREE, INSCRIBED, LETHAL, NO_INFORMATION};
use nav_rs::follow::{FollowParams, Limits};
use nav_rs::goals::{GoalCheck, MissionParams};
use nav_rs::guard::GuardParams;
use nav_rs::localize::LocalizeParams;
use nav_rs::mapping::MapperParams;
use nav_rs::mppi::MppiParams;
use nav_rs::navigator::NavigatorParams;
use nav_rs::planner::PlanOpts;
use nav_rs::sim::{RangeSensor, SimParams, Slip};

use crate::control::pose2;

/// The parameter sets `default_params` knows.
const PARAM_SETS: &str = "cost, plan, follow, limits, guard, mppi, sim, navigator, goal_check, \
                          mission, localize, mapper, sensor, slip";

/// The defaults of one parameter set, as the dict it is passed as: `cost`, `plan`, `follow`,
/// `limits`, `guard`, `mppi`, `sim`, `navigator`, `goal_check`, `mission`, `localize`,
/// `mapper`, `sensor` or `slip`.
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
        "navigator" => convert::to_dict(py, &NavigatorParams::default(), None),
        "goal_check" => convert::to_dict(py, &GoalCheck::default(), None),
        "mission" => convert::to_dict(py, &MissionParams::default(), None),
        "localize" => convert::to_dict(py, &LocalizeParams::default(), None),
        "mapper" => convert::to_dict(py, &MapperParams::default(), None),
        "sensor" => convert::to_dict(py, &RangeSensor::default(), None),
        "slip" => convert::to_dict(py, &Slip::default(), None),
        other => Err(convert::value_error(format!(
            "no parameter set {other:?}; one of {PARAM_SETS}"
        ))),
    }
}

/// `a` then `b`: the pose `b`, given in `a`'s frame, in the frame `a` is given in.
#[pyfunction]
fn compose(a: [f64; 3], b: [f64; 3]) -> PyResult<(f64, f64, f64)> {
    let p = pose2("a", a)?.compose(pose2("b", b)?);
    Ok((p.x_m, p.y_m, p.theta_rad))
}

/// The pose that undoes `a`: `compose(a, inverse(a))` is the identity.
#[pyfunction]
fn inverse(a: [f64; 3]) -> PyResult<(f64, f64, f64)> {
    let p = pose2("a", a)?.inverse();
    Ok((p.x_m, p.y_m, p.theta_rad))
}

/// `b` seen from `a`: `compose(a, between(a, b))` is `b`.
#[pyfunction]
fn between(a: [f64; 3], b: [f64; 3]) -> PyResult<(f64, f64, f64)> {
    let p = pose2("a", a)?.between(pose2("b", b)?);
    Ok((p.x_m, p.y_m, p.theta_rad))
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
    m.add_class::<planning::SpeedZones>()?;
    m.add_class::<navigation::Navigator>()?;
    m.add_class::<navigation::Mission>()?;
    m.add_class::<navigation::Places>()?;
    m.add_class::<sensing::RangeScan>()?;
    m.add_class::<sensing::Mapper>()?;
    m.add_class::<sensing::Localizer>()?;
    m.add("PlanError", py.get_type::<convert::PlanError>())?;
    m.add("GoalRefusal", py.get_type::<convert::GoalRefusal>())?;
    m.add_function(wrap_pyfunction!(compose, m)?)?;
    m.add_function(wrap_pyfunction!(inverse, m)?)?;
    m.add_function(wrap_pyfunction!(between, m)?)?;
    m.add_function(wrap_pyfunction!(navigation::check_goal, m)?)?;
    m.add_function(wrap_pyfunction!(planning::approach_goal, m)?)?;
    m.add_function(wrap_pyfunction!(planning::next_goals, m)?)?;
    m.add_function(wrap_pyfunction!(planning::clear_around, m)?)?;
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
    #[cfg(feature = "mcp")]
    m.add_function(wrap_pyfunction!(mcp::mcp_serve, m)?)?;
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
