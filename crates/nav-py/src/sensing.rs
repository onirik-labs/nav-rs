//! What a range sensor sees and what is made of it: `RangeScan`, the `Mapper` that builds an
//! occupancy grid from scans, and the `Localizer` that matches scans against a map.

use nav_rs::localize::{
    LocalizeParams, LocalizeStatus, Localizer as RsLocalizer, MatchRefused, Reference, SearchWindow,
};
use nav_rs::mapping::{Mapper as RsMapper, MapperParams, RangeScan as RsRangeScan};
use numpy::{AllowTypeChange, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::control::pose2;
use crate::convert::{self, finite, value_error};
use crate::grid::LogitGrid;

/// The most cells a `Mapper` grid may have: a 250 m square at 5 cm cells. The grid and its
/// per-cell scratch are allocated whole.
pub const MAX_MAP_CELLS: usize = 25_000_000;

/// Refuses a `width` x `height` grid past [`MAX_MAP_CELLS`]: a grid is allocated whole, and past
/// the cap the allocation aborts the interpreter.
pub(crate) fn check_cells(width: usize, height: usize) -> PyResult<()> {
    if width.checked_mul(height).is_none_or(|n| n > MAX_MAP_CELLS) {
        return Err(value_error(format!(
            "{width}x{height} cells: a map has at most {MAX_MAP_CELLS}"
        )));
    }
    Ok(())
}

/// The most rays a `RangeScan` may hold.
pub const MAX_RAYS: usize = 100_000;

/// The most poses one `Localizer.update` may score: room for a window of 6 m and pi each way at
/// the default steps. The coarse candidates are held whole while the search runs.
pub const MAX_SEARCH_POSES: f64 = 4e6;

fn points_out<'py>(py: Python<'py>, pts: &[[f64; 2]]) -> Bound<'py, PyArray2<f64>> {
    let flat: Vec<f64> = pts.iter().flat_map(|p| *p).collect();
    let arr =
        numpy::ndarray::Array2::from_shape_vec((pts.len(), 2), flat).expect("two values per point");
    PyArray2::from_owned_array(py, arr)
}

/// Ranges from one point, counter-clockwise from `angle_min`, one every `angle_step` radians. A
/// range of `inf`, or at or past `max_range`, is a ray that hit nothing; NaN or a negative range
/// is an invalid reading, which a `Mapper` neither marks nor clears (REP 117).
#[pyclass(frozen, module = "nav_rs")]
pub struct RangeScan {
    pub(crate) scan: RsRangeScan,
}

#[pymethods]
impl RangeScan {
    #[new]
    fn new(
        ranges: PyArrayLike1<'_, f64, AllowTypeChange>,
        angle_min: f64,
        angle_step: f64,
        max_range: f64,
    ) -> PyResult<Self> {
        let [angle_min, angle_step, max_range] = finite(
            "angle_min, angle_step and max_range",
            [angle_min, angle_step, max_range],
        )?;
        // A range at or under zero has no return, and its no-return rays would clear backwards.
        if max_range <= 0.0 {
            return Err(value_error(format!("max_range {max_range} must be > 0")));
        }
        let ranges_m: Vec<f64> = ranges.as_array().iter().copied().collect();
        if ranges_m.len() > MAX_RAYS {
            return Err(value_error(format!(
                "{} rays: a scan has at most {MAX_RAYS}",
                ranges_m.len()
            )));
        }
        Ok(Self {
            scan: RsRangeScan {
                angle_min_rad: angle_min,
                angle_step_rad: angle_step,
                ranges_m,
                max_range_m: max_range,
            },
        })
    }

    #[getter]
    fn ranges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.scan.ranges_m)
    }

    #[getter]
    fn angle_min(&self) -> f64 {
        self.scan.angle_min_rad
    }

    #[getter]
    fn angle_step(&self) -> f64 {
        self.scan.angle_step_rad
    }

    #[getter]
    fn max_range(&self) -> f64 {
        self.scan.max_range_m
    }

    /// The returns as `(N, 2)` points in the sensor's frame.
    fn points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        points_out(py, &self.scan.points())
    }

    /// The returns through `frame`, the sensor's pose `(x, y, theta)` in the frame wanted.
    fn points_in<'py>(
        &self,
        py: Python<'py>,
        frame: [f64; 3],
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(points_out(py, &self.scan.points_in(pose2("frame", frame)?)))
    }

    fn __len__(&self) -> usize {
        self.scan.ranges_m.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "RangeScan({} rays, angle_min={:.3}, angle_step={:.4}, max_range={})",
            self.scan.ranges_m.len(),
            self.scan.angle_min_rad,
            self.scan.angle_step_rad,
            self.scan.max_range_m
        )
    }
}

/// An occupancy grid built from range scans: each ray clears the cells it crosses and marks the
/// cell it ends in. `params`: see `default_params("mapper")`.
#[pyclass(module = "nav_rs")]
pub struct Mapper {
    inner: RsMapper,
}

#[pymethods]
impl Mapper {
    /// An all-unknown grid of `width` x `height` cells of `res` metres, cell `(0, 0)`'s
    /// lower-left corner at `origin`.
    #[new]
    #[pyo3(signature = (res, width, height, origin=(0.0, 0.0), params=None))]
    fn new(
        py: Python<'_>,
        res: f64,
        width: usize,
        height: usize,
        origin: (f64, f64),
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        check_cells(width, height)?;
        let [ox, oy] = convert::point("origin", [origin.0, origin.1])?;
        let params: MapperParams = convert::params(py, params, None)?;
        RsMapper::new(ox, oy, res, width, height, params)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// Carry on building `grid`.
    #[staticmethod]
    #[pyo3(signature = (grid, params=None))]
    fn from_grid(
        py: Python<'_>,
        grid: PyRef<'_, LogitGrid>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let params: MapperParams = convert::params(py, params, None)?;
        RsMapper::from_grid(grid.g.clone(), params)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// The grid so far, a copy.
    #[getter]
    fn map(&self) -> LogitGrid {
        LogitGrid::wrap(self.inner.map().clone())
    }

    /// Add one scan taken from `sensor` `(x, y, theta)`: the cells that went from unknown to
    /// seen. A ray walks every cell it crosses, so the scan's `max_range` is at most the grid's
    /// diagonal and the sensor within a diagonal of the grid: the work per scan stays bounded.
    fn integrate(
        &mut self,
        py: Python<'_>,
        sensor: [f64; 3],
        scan: PyRef<'_, RangeScan>,
    ) -> PyResult<usize> {
        let sensor = pose2("sensor", sensor)?;
        let g = self.inner.map();
        let diag = (g.width as f64).hypot(g.height as f64) * g.res;
        if scan.scan.max_range_m.is_nan() || scan.scan.max_range_m > diag {
            return Err(value_error(format!(
                "max_range {} m is past the grid's diagonal, {diag:.2} m",
                scan.scan.max_range_m
            )));
        }
        let (x0, y0) = (g.origin_x - diag, g.origin_y - diag);
        let (x1, y1) = (
            g.origin_x + g.width as f64 * g.res + diag,
            g.origin_y + g.height as f64 * g.res + diag,
        );
        if !((x0..=x1).contains(&sensor.x_m) && (y0..=y1).contains(&sensor.y_m)) {
            return Err(value_error(
                "the sensor is farther than the grid's diagonal from the grid",
            ));
        }
        let (inner, scan) = (&mut self.inner, &scan.scan);
        Ok(py.detach(|| inner.integrate(sensor, scan)))
    }

    /// Move a rolling window so `(x, y)` is at its centre.
    fn recentre(&mut self, x: f64, y: f64) -> PyResult<()> {
        let [x, y] = convert::point("(x, y)", [x, y])?;
        self.inner.recentre(x, y);
        Ok(())
    }
}

fn status_dict<'py>(py: Python<'py>, s: &LocalizeStatus) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("quality", s.quality.name())?;
    let c = s.correction;
    d.set_item("correction", (c.x_m, c.y_m, c.theta_rad))?;
    let (score, refusal) = match s.last {
        Some(Ok(score)) => (Some(score), None),
        Some(Err(why)) => (None, Some(why.name())),
        None => (None, None),
    };
    d.set_item("last_score", score)?;
    d.set_item("last_refusal", refusal)?;
    d.set_item("agreeing", s.agreeing)?;
    d.set_item("updates", s.updates)?;
    d.set_item("adopted", s.adopted)?;
    d.set_item("since_confirmed", s.since_confirmed)?;
    let refused = PyDict::new(py);
    for (why, n) in MatchRefused::ALL.iter().zip(s.refused) {
        refused.set_item(why.name(), n)?;
    }
    d.set_item("refused", refused)?;
    Ok(d)
}

/// Refines a pose against a map from range scans: a correlative match near the correction in
/// force, adopted only once several scans agree across motion. `correction` is `map <- odom`:
/// the base in the map is `compose(correction, odom)`.
#[pyclass(module = "nav_rs")]
pub struct Localizer {
    inner: RsLocalizer,
}

fn reference(g: &LogitGrid, p: &LocalizeParams) -> PyResult<Reference> {
    Reference::new(&g.g, p).map_err(|e| value_error(format!("map refused: {e}")))
}

#[pymethods]
impl Localizer {
    /// `ValueError` when `reference` cannot be matched against (too few walls or free cells).
    #[new]
    #[pyo3(signature = (reference, params=None, correction=[0.0, 0.0, 0.0]))]
    fn new(
        py: Python<'_>,
        reference: PyRef<'_, LogitGrid>,
        params: Option<&Bound<'_, PyAny>>,
        correction: [f64; 3],
    ) -> PyResult<Self> {
        let params: LocalizeParams = convert::params(py, params, None)?;
        params.validate().map_err(value_error)?;
        let r = reference_of(py, &reference, &params)?;
        RsLocalizer::new(r, params, pose2("correction", correction)?)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// Match against `reference` from now on (the map grew); the correction and the counters
    /// stay.
    fn set_reference(&mut self, py: Python<'_>, reference: PyRef<'_, LogitGrid>) -> PyResult<()> {
        let r = reference_of(py, &reference, self.inner.params())?;
        self.inner.set_reference(r);
        Ok(())
    }

    /// One scan: `points` `(N, 2)` in the base's frame, taken with the base at `base_odom`;
    /// `window` is `(xy_m, yaw_rad)`, how far from the prior to search. The status after it.
    #[pyo3(signature = (points, base_odom, window=None))]
    fn update<'py>(
        &mut self,
        py: Python<'py>,
        points: PyArrayLike2<'py, f64, AllowTypeChange>,
        base_odom: [f64; 3],
        window: Option<(f64, f64)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let pts: Vec<[f64; 2]> = convert::path(&points, 0)?
            .into_iter()
            .map(|(x, y)| [x, y])
            .collect();
        let odom = pose2("base_odom", base_odom)?;
        let window = match window {
            None => SearchWindow::default(),
            Some((xy, yaw)) => {
                let [xy_m, yaw_rad] = finite("window", [xy, yaw])?;
                // A yaw window past a half turn already covers every heading.
                let window = SearchWindow {
                    xy_m,
                    yaw_rad: yaw_rad.min(std::f64::consts::PI),
                };
                window.validate().map_err(value_error)?;
                window
            }
        };
        // Checked before the search starts: one too large holds the GIL-free thread for hours or
        // asks for more memory than there is, which aborts the interpreter.
        let poses = self.inner.params().search_poses(&window);
        if poses > MAX_SEARCH_POSES {
            return Err(value_error(format!(
                "the window ({}, {}) with these search steps scores {poses:.3e} poses; at most \
                 {MAX_SEARCH_POSES:.0e}: narrow the window or coarsen the steps",
                window.xy_m, window.yaw_rad
            )));
        }
        let inner = &mut self.inner;
        let s = py.detach(|| inner.update(&pts, odom, window));
        status_dict(py, &s)
    }

    /// `map <- odom`, `(x, y, theta)`.
    #[getter]
    fn correction(&self) -> (f64, f64, f64) {
        let c = self.inner.correction();
        (c.x_m, c.y_m, c.theta_rad)
    }

    /// The base in the map for an odometry pose.
    fn pose(&self, base_odom: [f64; 3]) -> PyResult<(f64, f64, f64)> {
        let p = self.inner.pose(pose2("base_odom", base_odom)?);
        Ok((p.x_m, p.y_m, p.theta_rad))
    }

    /// `{"quality", "correction", "last_score", "last_refusal", "agreeing", "updates",
    /// "adopted", "since_confirmed", "refused": {reason: count}}`. `quality` is `tracking`,
    /// `uncertain` or `lost`.
    #[getter]
    fn status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        status_dict(py, &self.inner.status())
    }
}

fn reference_of(py: Python<'_>, g: &LogitGrid, p: &LocalizeParams) -> PyResult<Reference> {
    py.detach(|| reference(g, p))
}
