//! The map side of the stack: costmap, planner, keep-out zones, frontiers and grid queries.

use nav_rs::costmap::{CostParams, costmap as rs_costmap, crop_costmap as rs_crop_costmap};
use nav_rs::explore;
use nav_rs::follow::FollowParams;
use nav_rs::footprint::Footprint;
use nav_rs::planner::{
    AStar, PlanOpts, Planner, TurningAStar, ZonedAStar, first_blocked as rs_first_blocked,
    path_length as rs_path_length,
};
use nav_rs::zones::{SpeedZone, SpeedZones as RsSpeedZones, ZoneLayer as RsZoneLayer};
use numpy::{AllowTypeChange, PyArray2, PyArrayLike2};
use pyo3::prelude::*;

use crate::control::pose2;
use crate::convert::{self, path_out, plan_error, query_radius, value_error};
use crate::grid::{CostGrid, LogitGrid};

/// The costmap of `logits`: occupied cells lethal, an inflation gradient round them, unknown
/// space traversable at a penalty or forbidden. `params` is `CostParams` as a dict.
#[pyfunction]
#[pyo3(signature = (logits, params=None))]
pub fn costmap(
    py: Python<'_>,
    logits: PyRef<'_, LogitGrid>,
    params: Option<&Bound<'_, PyAny>>,
) -> PyResult<CostGrid> {
    let params: CostParams = convert::params(py, params, None)?;
    params.validate().map_err(value_error)?;
    let g = &logits.g;
    Ok(CostGrid::wrap(py.detach(|| rs_costmap(g, &params))))
}

/// A `side` x `side` cost crop of `logits` round `(x, y)`, aligned to its cells.
#[pyfunction]
#[pyo3(signature = (logits, x, y, side, params=None))]
pub fn crop_costmap(
    py: Python<'_>,
    logits: PyRef<'_, LogitGrid>,
    x: f64,
    y: f64,
    side: usize,
    params: Option<&Bound<'_, PyAny>>,
) -> PyResult<CostGrid> {
    let params: CostParams = convert::params(py, params, None)?;
    params.validate().map_err(value_error)?;
    let side = convert::crop_side("side", side)?;
    let [x, y] = convert::point("(x, y)", [x, y])?;
    let g = &logits.g;
    Ok(CostGrid::wrap(
        py.detach(|| rs_crop_costmap(g, x, y, side, &params)),
    ))
}

/// A path from `start` to `goal`, poses `(x, y, theta)`, as an `(N, 2)` array of metres.
///
/// On a `CostGrid` it is A* ([`TurningAStar`] unless `turning=False`: plain A*, headings
/// ignored). On a `LogitGrid` the costmap is built from `cost` with `zones` (a `ZoneLayer`)
/// painted in first, and a keep-out's refusals are told from an obstacle's; `turning=False` on a
/// `LogitGrid` raises `ValueError`. `plan`, `follow` and `cost` are parameter dicts; `v_max` is
/// the base's top speed. Raises `PlanError`.
#[pyfunction]
#[pyo3(signature = (grid, start, goal, plan=None, follow=None, v_max=0.3, turning=true, cost=None, zones=None))]
#[allow(clippy::too_many_arguments)]
pub fn plan<'py>(
    py: Python<'py>,
    grid: &Bound<'py, PyAny>,
    start: [f64; 3],
    goal: [f64; 3],
    plan: Option<&Bound<'py, PyAny>>,
    follow: Option<&Bound<'py, PyAny>>,
    v_max: f64,
    turning: bool,
    cost: Option<&Bound<'py, PyAny>>,
    zones: Option<PyRef<'py, ZoneLayer>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let opts: PlanOpts = convert::params(py, plan, None)?;
    opts.validate().map_err(value_error)?;
    let follow: FollowParams = convert::params(py, follow, None)?;
    follow.validate().map_err(value_error)?;
    let [v_max] = convert::finite("v_max", [v_max])?;
    let turning_planner = TurningAStar {
        opts,
        follow,
        v_max,
    };
    let (start, goal) = (pose2("start", start)?, pose2("goal", goal)?);
    let planned = if let Ok(logits) = grid.extract::<PyRef<'_, LogitGrid>>() {
        if !turning {
            return Err(value_error(
                "`turning=False` applies to a CostGrid; a LogitGrid is planned with turns",
            ));
        }
        let mut planner = ZonedAStar {
            turning: turning_planner,
            cost: convert::params(py, cost, None)?,
            zones: zones.map(|z| z.layer.clone()),
        };
        planner.cost.validate().map_err(value_error)?;
        let g = &logits.g;
        py.detach(|| planner.plan(g, start, goal))
    } else if let Ok(costs) = grid.extract::<PyRef<'_, CostGrid>>() {
        if cost.is_some() || zones.is_some() {
            return Err(value_error(
                "`cost` and `zones` apply to a LogitGrid; a CostGrid is costed already",
            ));
        }
        let g = &costs.g;
        if turning {
            let mut planner = turning_planner;
            py.detach(|| planner.plan(g, start, goal))
        } else {
            let mut planner = AStar { opts };
            py.detach(|| planner.plan(g, start, goal))
        }
    } else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "grid must be a LogitGrid or a CostGrid",
        ));
    };
    planned
        .map(|p| path_out(py, &p))
        .map_err(|e| plan_error(py, e))
}

/// The first point of `path` (`(N, 2)`) where `footprint` meets an obstacle in `cost`, or `None`.
#[pyfunction]
pub fn first_blocked(
    py: Python<'_>,
    path: PyArrayLike2<'_, f64, AllowTypeChange>,
    cost: PyRef<'_, CostGrid>,
    footprint: &Bound<'_, PyAny>,
) -> PyResult<Option<(f64, f64)>> {
    let fp: Footprint = convert::params(py, Some(footprint), Some("footprint"))?;
    fp.validate().map_err(value_error)?;
    let (path, g) = (convert::path(&path, 0)?, &cost.g);
    Ok(py.detach(|| rs_first_blocked(&path, g, &fp)))
}

/// Metres along `path`.
#[pyfunction]
pub fn path_length(path: PyArrayLike2<'_, f64, AllowTypeChange>) -> PyResult<f64> {
    Ok(rs_path_length(&convert::path(&path, 0)?))
}

/// Keep-out polygons: no plan goes through one, and the guard stops a base that would.
#[pyclass(frozen, module = "nav_rs")]
pub struct ZoneLayer {
    pub(crate) layer: RsZoneLayer,
}

#[pymethods]
impl ZoneLayer {
    /// `polygons`: lists of `(x, y)` vertices (3 to 32, simple, either winding, the first not
    /// repeated), at most 32 of them; `margin_m` inflates each; `revision` is echoed. Raises
    /// `ValueError` for a layer the stack could not enforce.
    #[new]
    #[pyo3(signature = (polygons, margin_m=0.10, revision=0))]
    fn new(polygons: Vec<Vec<[f64; 2]>>, margin_m: f64, revision: u64) -> PyResult<Self> {
        RsZoneLayer::new(polygons, margin_m, revision)
            .map(|layer| Self { layer })
            .map_err(value_error)
    }

    #[getter]
    fn polygons(&self) -> Vec<Vec<[f64; 2]>> {
        self.layer.polygons().to_vec()
    }

    #[getter]
    fn margin_m(&self) -> f64 {
        self.layer.margin_m()
    }

    #[getter]
    fn revision(&self) -> u64 {
        self.layer.revision()
    }

    fn __len__(&self) -> usize {
        self.layer.polygons().len()
    }

    /// `logits` with every cell the zones touch written occupied, and the `(height, width)` bool
    /// mask of those cells.
    fn paint<'py>(
        &self,
        py: Python<'py>,
        logits: PyRef<'_, LogitGrid>,
    ) -> (LogitGrid, Bound<'py, PyArray2<bool>>) {
        let mut painted = logits.g.clone();
        let mask = self.layer.paint(&mut painted);
        let arr = numpy::ndarray::Array2::from_shape_vec((mask.height, mask.width), mask.data)
            .expect("height * width cells");
        (
            LogitGrid::wrap(painted),
            PyArray2::from_owned_array(py, arr),
        )
    }

    /// Metres from the outline `footprint` at `(x, y, theta)` to the nearest polygon; 0 when they
    /// touch, infinite with no polygons.
    fn distance_m(
        &self,
        py: Python<'_>,
        footprint: &Bound<'_, PyAny>,
        x: f64,
        y: f64,
        theta: f64,
    ) -> PyResult<f64> {
        let fp: Footprint = convert::params(py, Some(footprint), Some("footprint"))?;
        fp.validate().map_err(value_error)?;
        Ok(self.layer.distance_m(&fp, x, y, theta))
    }

    fn __repr__(&self) -> String {
        format!(
            "ZoneLayer({} zones, margin_m={}, revision={})",
            self.layer.polygons().len(),
            self.layer.margin_m(),
            self.layer.revision()
        )
    }
}

/// Polygons with a top speed inside: the guard holds every command whose sweep enters one to
/// its `v_max`.
#[pyclass(frozen, module = "nav_rs")]
pub struct SpeedZones {
    pub(crate) zones: RsSpeedZones,
}

#[pymethods]
impl SpeedZones {
    /// `zones`: `(polygon, v_max)` pairs, a polygon as for `ZoneLayer`, `v_max` in m/s;
    /// `revision` is echoed. Raises `ValueError` for a zone the guard could not apply.
    #[new]
    #[pyo3(signature = (zones, revision=0))]
    fn new(zones: Vec<(Vec<[f64; 2]>, f64)>, revision: u64) -> PyResult<Self> {
        let zones = zones
            .into_iter()
            .map(|(polygon, v_max)| SpeedZone { polygon, v_max })
            .collect();
        RsSpeedZones::new(zones, revision)
            .map(|zones| Self { zones })
            .map_err(value_error)
    }

    /// `(polygon, v_max)` pairs, as given.
    #[getter]
    fn zones(&self) -> Vec<(Vec<[f64; 2]>, f64)> {
        self.zones
            .zones()
            .iter()
            .map(|z| (z.polygon.clone(), z.v_max))
            .collect()
    }

    #[getter]
    fn revision(&self) -> u64 {
        self.zones.revision()
    }

    fn __len__(&self) -> usize {
        self.zones.zones().len()
    }

    /// The lowest top speed among the zones holding `(x, y)`, the edge counted inside; `None`
    /// outside all of them.
    fn limit_at(&self, x: f64, y: f64) -> Option<f64> {
        self.zones.limit_at(x, y)
    }

    fn __repr__(&self) -> String {
        format!(
            "SpeedZones({} zones, revision={})",
            self.zones.zones().len(),
            self.zones.revision()
        )
    }
}

/// Where seen free floor meets space nobody has seen, and a goal to look past it from.
#[pyclass(frozen, get_all, module = "nav_rs")]
pub struct Frontier {
    /// Centroid of the frontier cells, metres.
    pub x: f64,
    pub y: f64,
    /// Frontier cells in the cluster.
    pub cells: usize,
    /// `(x, y, theta)`: a known-free pose with clearance near the centroid, facing it.
    pub goal: (f64, f64, f64),
    /// Straight line from the base to the goal.
    pub distance_m: f64,
    /// `(x, y)` of the frontier cell nearest the base.
    pub nearest: (f64, f64),
}

impl From<explore::Frontier> for Frontier {
    fn from(f: explore::Frontier) -> Self {
        Self {
            x: f.x,
            y: f.y,
            cells: f.cells,
            goal: (f.goal.x_m, f.goal.y_m, f.goal.theta_rad),
            distance_m: f.distance_m,
            nearest: f.nearest,
        }
    }
}

impl Frontier {
    fn rs(&self) -> explore::Frontier {
        explore::Frontier {
            x: self.x,
            y: self.y,
            cells: self.cells,
            goal: nav_rs::Pose2 {
                x_m: self.goal.0,
                y_m: self.goal.1,
                theta_rad: self.goal.2,
            },
            distance_m: self.distance_m,
            nearest: self.nearest,
        }
    }
}

#[pymethods]
impl Frontier {
    fn __repr__(&self) -> String {
        format!(
            "Frontier(x={:.2}, y={:.2}, cells={}, distance_m={:.2})",
            self.x, self.y, self.cells, self.distance_m
        )
    }
}

/// Frontiers seen from `pose`, nearest goal first: groups under `min_cells` are speckle and
/// dropped, and a goal keeps `clearance` metres from anything occupied or unseen.
#[pyfunction]
#[pyo3(signature = (grid, pose, clearance=0.3, min_cells=4))]
pub fn frontiers(
    py: Python<'_>,
    grid: PyRef<'_, LogitGrid>,
    pose: [f64; 3],
    clearance: f64,
    min_cells: usize,
) -> PyResult<Vec<Frontier>> {
    let g = &grid.g;
    let (pose, clearance) = (
        pose2("pose", pose)?,
        query_radius(g, "clearance", clearance)?,
    );
    Ok(py
        .detach(|| explore::frontiers(g, pose, clearance, min_cells))
        .into_iter()
        .map(Frontier::from)
        .collect())
}

/// A goal beside `frontier`'s nearest cell rather than its centroid: the nearest spot with
/// `clearance` metres seen free within reach of that cell, facing it; `None` with none.
#[pyfunction]
#[pyo3(signature = (grid, frontier, clearance=0.3))]
pub fn approach_goal(
    grid: PyRef<'_, LogitGrid>,
    frontier: PyRef<'_, Frontier>,
    clearance: f64,
) -> PyResult<Option<(f64, f64, f64)>> {
    let g = &grid.g;
    let clearance = query_radius(g, "clearance", clearance)?;
    convert::point("frontier.nearest", [frontier.nearest.0, frontier.nearest.1])?;
    Ok(explore::approach_goal(g, &frontier.rs(), clearance).map(|p| (p.x_m, p.y_m, p.theta_rad)))
}

/// Goals worth setting from `pose`, nearest frontier first: each frontier's own goal, or the
/// spot beside its nearest cell when the own goal is within `reached_m` of the base or of a
/// point of `skip` (where earlier goals ended without opening anything).
#[pyfunction]
#[pyo3(signature = (grid, pose, clearance=0.3, min_cells=4, reached_m=0.25, skip=None))]
pub fn next_goals(
    py: Python<'_>,
    grid: PyRef<'_, LogitGrid>,
    pose: [f64; 3],
    clearance: f64,
    min_cells: usize,
    reached_m: f64,
    skip: Option<Vec<[f64; 2]>>,
) -> PyResult<Vec<(f64, f64, f64)>> {
    let g = &grid.g;
    let (pose, clearance) = (
        pose2("pose", pose)?,
        query_radius(g, "clearance", clearance)?,
    );
    let [reached_m] = convert::finite("reached_m", [reached_m])?;
    let skip = skip
        .unwrap_or_default()
        .into_iter()
        .map(|p| convert::point("a skip point", p).map(|[x, y]| (x, y)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(py
        .detach(|| explore::next_goals(g, pose, clearance, min_cells, reached_m, &skip))
        .into_iter()
        .map(|p| (p.x_m, p.y_m, p.theta_rad))
        .collect())
}

/// `grid` with every occupied cell within `radius_m` of `(x, y)` written free: what a planner
/// is given to clear a speck from round the base. Unknown cells stay unknown.
#[pyfunction]
pub fn clear_around(
    grid: PyRef<'_, LogitGrid>,
    x: f64,
    y: f64,
    radius_m: f64,
) -> PyResult<LogitGrid> {
    let [x, y] = convert::point("(x, y)", [x, y])?;
    let r = query_radius(&grid.g, "radius_m", radius_m)?;
    Ok(LogitGrid::wrap(nav_rs::navigator::clear_around(
        &grid.g, x, y, r,
    )))
}

/// Whether every cell within `radius` of `(x, y)` is seen free.
#[pyfunction]
pub fn known_free(grid: PyRef<'_, LogitGrid>, x: f64, y: f64, radius: f64) -> PyResult<bool> {
    let [x, y] = convert::point("(x, y)", [x, y])?;
    Ok(explore::known_free(
        &grid.g,
        x,
        y,
        query_radius(&grid.g, "radius", radius)?,
    ))
}

/// The nearest seen-free point with `radius` of clearance within `reach` of `(x, y)`, or `None`.
#[pyfunction]
pub fn nearest_free(
    py: Python<'_>,
    grid: PyRef<'_, LogitGrid>,
    x: f64,
    y: f64,
    radius: f64,
    reach: f64,
) -> PyResult<Option<(f64, f64)>> {
    let g = &grid.g;
    let [x, y] = convert::point("(x, y)", [x, y])?;
    let (radius, reach) = (
        query_radius(g, "radius", radius)?,
        query_radius(g, "reach", reach)?,
    );
    Ok(py.detach(|| explore::nearest_free(g, x, y, radius, reach)))
}

/// The nearest occupied cell's centre within `radius` of `(x, y)`, or `None`.
#[pyfunction]
pub fn occupied_within(
    grid: PyRef<'_, LogitGrid>,
    x: f64,
    y: f64,
    radius: f64,
) -> PyResult<Option<(f64, f64)>> {
    let [x, y] = convert::point("(x, y)", [x, y])?;
    Ok(explore::occupied_within(
        &grid.g,
        x,
        y,
        query_radius(&grid.g, "radius", radius)?,
    ))
}

/// Metres of `path` (`(N, 2)`) that run over space nobody has seen.
#[pyfunction]
pub fn unknown_m(
    grid: PyRef<'_, LogitGrid>,
    path: PyArrayLike2<'_, f64, AllowTypeChange>,
) -> PyResult<f64> {
    Ok(explore::unknown_m(&grid.g, &convert::path(&path, 0)?))
}
