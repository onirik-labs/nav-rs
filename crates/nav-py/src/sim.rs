//! The kinematic closed loop: world -> costmap -> plan -> controller -> guard -> mux -> base.

use nav_rs::sim::{self, Sim as RsSim, SimParams, Slip, Tick as RsTick};
use numpy::PyArray2;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::control::{pose2, twist, verdict_name};
use crate::convert::{self, path_out, plan_error, snake, state_name, value_error};
use crate::grid::{CostGrid, LogitGrid};
use crate::navigation::{choice_of, report_dict};
use crate::planning::SpeedZones;
use crate::sensing::{MAX_MAP_CELLS, RangeScan};

/// What one control tick did.
#[pyclass(frozen, get_all, module = "nav_rs")]
pub struct Tick {
    /// Seconds since the sim started, this tick included.
    pub t_s: f64,
    /// `(x, y, theta)` where the base stands after the tick.
    pub pose: (f64, f64, f64),
    /// `(v, w)` the controller, or the caller of `step_with`, asked for...
    pub asked: (f64, f64),
    /// ...what the guard made of it (`admit`, `slowed`, `limited`, `stopped`)...
    pub verdict: &'static str,
    /// ...and why, for a stop.
    pub reason: Option<String>,
    /// `(v, w)` the base held over the tick: the mux's pick of the guarded commands.
    pub cmd: (f64, f64),
    /// Who drove: none, nav, teleop or estop.
    pub owner: String,
    pub state: String,
    pub abort_reason: Option<String>,
    /// The kept path was blocked and planned again this tick.
    pub replanned: bool,
    /// An occupied cell is under the outline where the base now stands.
    pub contact: bool,
    /// MPPI only: the controller fell back to RPP / rollouts scored / rollouts that stayed free.
    pub fell_back: bool,
    pub evaluated: u32,
    pub free: u32,
}

impl From<RsTick> for Tick {
    fn from(t: RsTick) -> Self {
        let (verdict, reason) = verdict_name(t.verdict);
        let (state, abort_reason) = state_name(t.state);
        Self {
            t_s: t.t_s,
            pose: (t.pose.x_m, t.pose.y_m, t.pose.theta_rad),
            asked: (t.asked.v, t.asked.w),
            verdict,
            reason,
            cmd: (t.cmd.v, t.cmd.w),
            owner: snake(&format!("{:?}", t.owner)),
            state,
            abort_reason,
            replanned: t.replanned,
            contact: t.contact,
            fell_back: t.control.fell_back,
            evaluated: t.control.evaluated,
            free: t.control.free,
        }
    }
}

#[pymethods]
impl Tick {
    fn __repr__(&self) -> String {
        format!(
            "Tick(t_s={:.2}, pose=({:.3}, {:.3}, {:.3}), verdict={:?}, state={:?}, contact={})",
            self.t_s, self.pose.0, self.pose.1, self.pose.2, self.verdict, self.state, self.contact
        )
    }
}

/// A square room `side_m` across, centred on the origin, `res` metres a cell: all of it seen,
/// free floor, and occupied inside each wall rectangle `(x0, y0, x1, y1)`.
#[pyfunction]
#[pyo3(signature = (side_m, res, walls=Vec::new()))]
pub fn room(side_m: f64, res: f64, walls: Vec<[f64; 4]>) -> PyResult<LogitGrid> {
    if !(side_m.is_finite() && res.is_finite() && res > 0.0 && side_m >= res) {
        return Err(value_error("room needs side_m >= res > 0"));
    }
    // The grid is allocated whole: past the map cap the allocation aborts the interpreter.
    let side = (side_m / res).ceil();
    if side * side > MAX_MAP_CELLS as f64 {
        return Err(value_error(format!(
            "room of {side}x{side} cells: a map has at most {MAX_MAP_CELLS}"
        )));
    }
    convert::point("room's corner", [-side_m / 2.0, -side_m / 2.0])?;
    let walls: Vec<_> = walls.into_iter().map(|[a, b, c, d]| (a, b, c, d)).collect();
    Ok(LogitGrid::wrap(sim::room(side_m, res, &walls)))
}

/// A closed loop with no clock and no I/O: one `step` is one control tick of `dt_s`.
///
/// Every twist that moves the base is guarded on every tick, the controller's, `teleop`'s and
/// the caller's own in `step_with` alike. The world is known exactly; `set_world` changes it.
/// `params` is `SimParams` as a dict (see `default_params("sim")`).
#[pyclass(module = "nav_rs")]
pub struct Sim {
    pub(crate) inner: RsSim,
}

#[pymethods]
impl Sim {
    #[new]
    #[pyo3(signature = (world, start, params=None))]
    fn new(
        py: Python<'_>,
        world: PyRef<'_, LogitGrid>,
        start: [f64; 3],
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let params: SimParams = convert::params(py, params, None)?;
        convert::crop_side("crop_cells", params.crop_cells)?;
        RsSim::new(world.g.clone(), pose2("start", start)?, params)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// The parameters in force, the footprint in every part.
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        convert::to_dict(py, self.inner.params(), None)
    }

    #[getter]
    fn pose(&self) -> (f64, f64, f64) {
        let p = self.inner.pose();
        (p.x_m, p.y_m, p.theta_rad)
    }

    /// `idle`, `planning`, `following`, `succeeded`, `aborted`, `canceled`, `paused_teleop`,
    /// `blocked` or `acting`.
    #[getter]
    fn state(&self) -> String {
        state_name(self.inner.state()).0
    }

    /// Why the goal was given up, when the state is `aborted`.
    #[getter]
    fn abort_reason(&self) -> Option<String> {
        state_name(self.inner.state()).1
    }

    #[getter]
    fn goal(&self) -> Option<(f64, f64, f64)> {
        self.inner.goal().map(|g| (g.x_m, g.y_m, g.theta_rad))
    }

    /// The path being followed, `(N, 2)`.
    #[getter]
    fn path<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        path_out(py, self.inner.path())
    }

    #[getter]
    fn world(&self) -> LogitGrid {
        LogitGrid::wrap(self.inner.world().clone())
    }

    /// The cost crop round the base, what the guard sees.
    #[getter]
    fn crop(&self) -> CostGrid {
        CostGrid::wrap(self.inner.crop().clone())
    }

    #[getter]
    fn time_s(&self) -> f64 {
        self.inner.time_s()
    }

    fn set_world(&mut self, world: PyRef<'_, LogitGrid>) {
        self.inner.set_world(world.g.clone());
    }

    /// Plan to `goal` `(x, y, theta)` and start following. Raises `PlanError` when the planner
    /// refuses. In navigator mode (`params["navigator"]` set) only a refusal that ends the goal
    /// raises: one the navigator recovers from (a speck on the start, the goal or the way) leaves
    /// the goal planning while the navigator asks again, and `state` says how it ends.
    fn set_goal(&mut self, py: Python<'_>, goal: [f64; 3]) -> PyResult<()> {
        let goal = pose2("goal", goal)?;
        py.detach(|| self.inner.set_goal(goal))
            .map_err(|e| plan_error(py, e))
    }

    fn cancel(&mut self) {
        self.inner.cancel();
    }

    /// An operator's twist `(v, w)` for the next tick: guarded, and it pauses the goal.
    fn teleop(&mut self, cmd: (f64, f64)) -> PyResult<()> {
        self.inner.teleop(twist(cmd)?);
        Ok(())
    }

    fn set_estop(&mut self, pressed: bool) {
        self.inner.set_estop(pressed);
    }

    /// Carry on to a goal an operator paused, on a fresh plan. Raises `PlanError` as `set_goal`
    /// does.
    fn resume(&mut self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.resume())
            .map_err(|e| plan_error(py, e))
    }

    /// In navigator mode (`params["navigator"]` set), while the state is `blocked`: why the base
    /// is not getting on and what can be done, as a dict `{"seq", "at", "since_s", "cause",
    /// "stop_reason", "blocked_at", "options"}`; each option `{"choice", "feasible", "extra_m",
    /// "extra_s", "unknown_m", "path"}`. `None` otherwise.
    #[getter]
    fn report<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner.report().map(|r| report_dict(py, r)).transpose()
    }

    /// Answer the report `seq` with `"reroute"`, `"wait"`, `"resume"` or `"abandon"`.
    /// `ValueError` for another word, an old `seq`, an option that cannot be taken, or a sim
    /// with no navigator.
    fn resolve(&mut self, py: Python<'_>, seq: u64, choice: &str) -> PyResult<()> {
        let c = choice_of(choice)?;
        py.detach(|| self.inner.resolve(seq, c))
            .map_err(value_error)
    }

    /// Top speeds by area, applied by the guard to every command from the next tick on; an
    /// empty set limits nothing.
    fn set_speed_zones(&mut self, zones: PyRef<'_, SpeedZones>) {
        self.inner.set_speed_zones(zones.zones.clone());
    }

    /// The world as it is, when `world` holds only what was mapped: the sensor and `contact`
    /// read it.
    fn set_truth(&mut self, truth: PyRef<'_, LogitGrid>) {
        self.inner.set_truth(truth.g.clone());
    }

    /// One reading of the range sensor (`params["sensor"]`) from where the base truly stands.
    fn scan(&mut self, py: Python<'_>) -> RangeScan {
        let inner = &mut self.inner;
        RangeScan {
            scan: py.detach(|| inner.scan()),
        }
    }

    /// The dead-reckoned pose: the start, stepped by the twists the odometry read.
    #[getter]
    fn odom(&self) -> (f64, f64, f64) {
        let p = self.inner.odom();
        (p.x_m, p.y_m, p.theta_rad)
    }

    /// The pose the stack believes it is at: `compose(correction, odom)` once a correction is
    /// set, the true pose before.
    #[getter]
    fn believed(&self) -> (f64, f64, f64) {
        let p = self.inner.believed();
        (p.x_m, p.y_m, p.theta_rad)
    }

    /// How the odometry misreads the wheels from the next tick on, as a dict (see
    /// `default_params("slip")`).
    fn set_slip(&mut self, py: Python<'_>, slip: &Bound<'_, PyAny>) -> PyResult<()> {
        let slip: Slip = convert::params(py, Some(slip), None)?;
        slip.validate().map_err(value_error)?;
        self.inner.set_slip(slip);
        Ok(())
    }

    /// `(x, y, theta)`, `map <- odom`: the stack drives on `compose(correction, odom)` from now
    /// on. `None`: it reads the true pose.
    #[pyo3(signature = (correction))]
    fn set_correction(&mut self, correction: Option<[f64; 3]>) -> PyResult<()> {
        let c = correction.map(|c| pose2("correction", c)).transpose()?;
        self.inner.set_correction(c);
        Ok(())
    }

    /// One control tick of the stack's own controller.
    fn step(&mut self, py: Python<'_>) -> Tick {
        py.detach(|| self.inner.step()).into()
    }

    /// One control tick on a twist `(v, w)` of the caller's, in nav's place: guarded, muxed and
    /// integrated as the controller's is. The goal's state is left alone.
    fn step_with(&mut self, py: Python<'_>, cmd: (f64, f64)) -> PyResult<Tick> {
        let cmd = twist(cmd)?;
        Ok(py.detach(|| self.inner.step_with(cmd)).into())
    }

    /// `step` until the goal is not being worked on, or `max_s` more seconds have run, with
    /// the GIL released throughout. The state it ended in.
    /// `max_s` is finite: the loop cannot be interrupted from Python while it runs.
    fn run(&mut self, py: Python<'_>, max_s: f64) -> PyResult<String> {
        if !(max_s.is_finite() && max_s >= 0.0) {
            return Err(value_error(format!(
                "max_s must be finite and >= 0, got {max_s}"
            )));
        }
        Ok(state_name(py.detach(|| self.inner.run(max_s, |_| {}))).0)
    }
}
