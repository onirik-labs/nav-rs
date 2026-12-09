//! A goal's supervision and the goals themselves: the `Navigator`, `check_goal` and its
//! `GoalRefusal`, named `Places` and the `Mission` sequencer. Times are float seconds here and
//! nanoseconds in the stack.

use std::path::PathBuf;

use nav_rs::controller::{ControllerSpec, LocalController, Mover};
use nav_rs::costmap::Circle;
use nav_rs::follow::{DiffDriveBase, FollowParams, Limits};
use nav_rs::footprint::Footprint;
use nav_rs::goals::{
    self, Evidence, GoalCheck, Leg, LegEnd, Mission as RsMission, MissionCmd, MissionParams,
    MissionPhase, Place, Places as RsPlaces, RefusalReason,
};
use nav_rs::mppi::MppiParams;
use nav_rs::navigator::{
    BlockCause, BlockedReport, Navigator as RsNavigator, NavigatorParams, Planned, View,
    choice_from_name, choice_name,
};
use nav_rs::state::NavState;
use nav_rs::{Grid, Pose2};
use numpy::{AllowTypeChange, PyArray2, PyArrayLike2};
use pyo3::exceptions::{PyKeyError, PyOSError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::control::{Step, pose2, stop_reason, verdict_of};
use crate::convert::{self, GoalRefusal, finite, now_ns, path_out, snake, state_name, value_error};
use crate::grid::{CostGrid, LogitGrid};
use crate::planning::ZoneLayer;
use crate::sim::Sim;

fn pose_out(p: Pose2) -> (f64, f64, f64) {
    (p.x_m, p.y_m, p.theta_rad)
}

/// `BlockCause` as Python spells it: `path_blocked`, `guard_held`, `no_progress`, ...
fn cause_name(c: BlockCause) -> &'static str {
    c.name()
}

/// The report a blocked navigator parks with, as a dict: `seq`, `at`, `since_s`, `cause`,
/// `stop_reason`, `blocked_at` and `options`, each option a dict with `choice`, `feasible`,
/// `extra_m`, `extra_s`, `unknown_m` and `path` (an `(N, 2)` array, or `None`).
pub fn report_dict<'py>(py: Python<'py>, r: &BlockedReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("seq", r.seq)?;
    d.set_item("at", pose_out(r.at))?;
    d.set_item("since_s", r.since_ns as f64 * 1e-9)?;
    d.set_item("cause", cause_name(r.cause))?;
    let stop = match r.cause {
        BlockCause::GuardHeld(s) => Some(stop_reason(s)),
        _ => None,
    };
    d.set_item("stop_reason", stop)?;
    d.set_item("blocked_at", r.blocked_at)?;
    let mut options = Vec::with_capacity(r.options.len());
    for o in &r.options {
        // Only the four choices a report offers have a name; anything else is not offered.
        let Some(choice) = choice_name(o.choice) else {
            continue;
        };
        let od = PyDict::new(py);
        od.set_item("choice", choice)?;
        od.set_item("feasible", o.feasible)?;
        let re = o.reroute.as_ref();
        od.set_item("extra_m", re.map(|r| r.extra_m))?;
        od.set_item("extra_s", re.map(|r| r.extra_s))?;
        od.set_item("unknown_m", re.map(|r| r.unknown_m))?;
        od.set_item("path", re.map(|r| path_out(py, &r.path)))?;
        options.push(od);
    }
    d.set_item("options", options)?;
    Ok(d)
}

/// A goal's supervisor, as a pure state machine: it never plans, never reads a clock and never
/// drives. Each tick the host serves `plan_request` with `plan_result`, guards what `tick`
/// proposes, and tells the verdict back with `judged`.
#[pyclass(module = "nav_rs")]
pub struct Navigator {
    pub(crate) inner: RsNavigator,
    base: DiffDriveBase,
    dt: f64,
}

impl Navigator {
    fn view<'a>(
        &self,
        pose: [f64; 3],
        now_s: f64,
        crop: Option<&'a Grid<u8>>,
        crop_seq: u64,
        movers: &'a [Mover],
    ) -> PyResult<View<'a>> {
        Ok(View {
            now_ns: now_ns(now_s)?,
            pose: pose2("pose", pose)?,
            crop,
            crop_seq,
            movers,
            dt: self.dt,
        })
    }
}

#[pymethods]
impl Navigator {
    /// `params`: the navigator's knobs (see `default_params("navigator")`); `controller`
    /// `"rpp"` or `"mppi"`, with `follow` and `mppi` its parameters; `limits` the base's speed
    /// caps; `footprint` its outline; `dt` the control period, s.
    #[new]
    #[pyo3(signature = (params=None, controller="rpp", follow=None, mppi=None, limits=None, footprint=None, dt=0.05))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        params: Option<&Bound<'_, PyAny>>,
        controller: &str,
        follow: Option<&Bound<'_, PyAny>>,
        mppi: Option<&Bound<'_, PyAny>>,
        limits: Option<&Bound<'_, PyAny>>,
        footprint: Option<&Bound<'_, PyAny>>,
        dt: f64,
    ) -> PyResult<Self> {
        let params: NavigatorParams = convert::params(py, params, None)?;
        let follow: FollowParams = convert::params(py, follow, None)?;
        let spec = match controller {
            "rpp" => {
                if mppi.is_some_and(|m| !m.is_none()) {
                    return Err(value_error("`mppi` parameters need controller=\"mppi\""));
                }
                ControllerSpec::Rpp(follow)
            }
            "mppi" => {
                let mppi: MppiParams = convert::params(py, mppi, None)?;
                mppi.validate().map_err(value_error)?;
                ControllerSpec::Mppi { follow, mppi }
            }
            other => {
                return Err(value_error(format!(
                    "controller {other:?} is not \"rpp\" or \"mppi\""
                )));
            }
        };
        let footprint: Footprint = convert::params(py, footprint, Some("footprint"))?;
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(value_error(format!("dt {dt} must be > 0")));
        }
        let inner =
            RsNavigator::new(params, footprint, LocalController::new(spec)).map_err(value_error)?;
        Ok(Self {
            inner,
            base: DiffDriveBase {
                limits: convert::params::<Limits>(py, limits, None)?,
            },
            dt,
        })
    }

    /// `idle`, `planning`, `following`, `succeeded`, `aborted`, `canceled`, `paused_teleop` or
    /// `blocked`.
    #[getter]
    fn state(&self) -> String {
        state_name(self.inner.state()).0
    }

    /// Why the goal ended, when the state is `aborted`.
    #[getter]
    fn abort_reason(&self) -> Option<String> {
        state_name(self.inner.state()).1
    }

    /// Whether the state holds a goal: planning, following, blocked, acting or paused by teleop.
    #[getter]
    fn holds_goal(&self) -> bool {
        self.inner.state().holds_goal()
    }

    #[getter]
    fn goal(&self) -> Option<(f64, f64, f64)> {
        self.inner.goal().map(pose_out)
    }

    /// The path being followed, `(N, 2)`; empty with no plan.
    #[getter]
    fn path<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        path_out(py, self.inner.path())
    }

    /// Grows by one each time a path is adopted.
    #[getter]
    fn path_revision(&self) -> u64 {
        self.inner.path_revision()
    }

    /// What the navigator is recovering from or blocked on: `path_blocked`, `guard_held`,
    /// `no_progress` or `no_free_rollout`.
    #[getter]
    fn cause(&self) -> Option<&'static str> {
        self.inner.cause().map(cause_name)
    }

    /// The report in force while the state is `blocked`, as a dict (see `Sim.report`).
    #[getter]
    fn report<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner.report().map(|r| report_dict(py, r)).transpose()
    }

    /// A new goal `(x, y, theta)`: planning, a plan requested at once.
    fn set_goal(&mut self, goal: [f64; 3], now_s: f64) -> PyResult<()> {
        let goal = pose2("goal", goal)?;
        self.inner.set_goal(goal, now_ns(now_s)?);
        Ok(())
    }

    fn cancel(&mut self) {
        self.inner.cancel();
    }

    /// An operator took the base: the goal pauses.
    fn pause(&mut self) {
        self.inner.pause();
    }

    /// Carry on with a paused goal, on a fresh plan.
    fn resume(&mut self, now_s: f64) -> PyResult<()> {
        self.inner.resume(now_ns(now_s)?);
        Ok(())
    }

    /// The plan owed now, as `{"seq", "goal", "clear_around_m"}`, or `None`. With
    /// `clear_around_m` set, plan on `clear_around(map, x, y, r)` round the base.
    fn plan_request<'py>(
        &self,
        py: Python<'py>,
        now_s: f64,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(req) = self.inner.plan_request(now_ns(now_s)?) else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("seq", req.seq)?;
        d.set_item("goal", pose_out(req.goal))?;
        d.set_item("clear_around_m", req.clear_around_m)?;
        Ok(Some(d))
    }

    /// The answer to request `seq`: exactly one of `path` (`(N, 2)`, with `unknown_m` the metres
    /// of it over unseen cells) and `error` (a `PlanError` the bindings raised, or its name).
    /// An answer to a request that is not the one in force is dropped.
    #[pyo3(signature = (seq, path, pose, now_s, crop=None, crop_seq=0, unknown_m=0.0, error=None))]
    #[allow(clippy::too_many_arguments)]
    fn plan_result(
        &mut self,
        seq: u64,
        path: Option<PyArrayLike2<'_, f64, AllowTypeChange>>,
        pose: [f64; 3],
        now_s: f64,
        crop: Option<PyRef<'_, CostGrid>>,
        crop_seq: u64,
        unknown_m: f64,
        error: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let error = error.filter(|e| !e.is_none());
        let result = match (path, error) {
            (Some(p), None) => {
                let [unknown_m] = finite("unknown_m", [unknown_m])?;
                Ok(Planned {
                    path: convert::path(&p, 0)?,
                    unknown_m,
                })
            }
            (None, Some(e)) => Err(convert::plan_error_of(e)?),
            _ => return Err(value_error("give exactly one of path and error")),
        };
        let view = self.view(pose, now_s, crop.as_ref().map(|c| &c.g), crop_seq, &[])?;
        self.inner.plan_result(seq, result, &view);
        Ok(())
    }

    /// One control tick from `pose`: the twist to guard (rest unless following), with
    /// `turn_to` for the guard when it is a turn in place. `crop_seq` changes whenever `crop`
    /// is a new one, and is required with a crop: a block is counted once per crop, so one
    /// number kept for every crop would count only the first; `movers` are `(x, y, vx, vy, r)`.
    /// The GIL is released while it runs.
    #[pyo3(signature = (pose, now_s, crop=None, crop_seq=None, movers=None))]
    fn tick(
        &mut self,
        py: Python<'_>,
        pose: [f64; 3],
        now_s: f64,
        crop: Option<PyRef<'_, CostGrid>>,
        crop_seq: Option<u64>,
        movers: Option<Vec<[f64; 5]>>,
    ) -> PyResult<Step> {
        if crop.is_some() && crop_seq.is_none() {
            return Err(value_error(
                "give crop_seq with a crop, changed whenever the crop is a new one",
            ));
        }
        let crop_seq = crop_seq.unwrap_or(0);
        let movers = movers
            .unwrap_or_default()
            .into_iter()
            .map(|m| {
                let [x, y, vx, vy, r] = finite("a mover", m)?;
                Ok(Mover { x, y, vx, vy, r })
            })
            .collect::<PyResult<Vec<Mover>>>()?;
        let view = self.view(pose, now_s, crop.as_ref().map(|c| &c.g), crop_seq, &movers)?;
        let (inner, base) = (&mut self.inner, &self.base);
        let p = py.detach(|| inner.tick(base, &view));
        let mut step = Step::of(p.control, p.aimed.turn_to);
        step.cmd = (p.aimed.cmd.v, p.aimed.cmd.w);
        Ok(step)
    }

    /// What the guard made of the last `tick`'s twist: `verdict` and `reason` as `guard`
    /// returns them.
    #[pyo3(signature = (verdict, reason, now_s))]
    fn judged(&mut self, verdict: &str, reason: Option<&str>, now_s: f64) -> PyResult<()> {
        let v = verdict_of(verdict, reason)?;
        self.inner.judged(v, now_ns(now_s)?);
        Ok(())
    }

    /// Answer the report `seq` with `"reroute"`, `"wait"`, `"resume"` or `"abandon"`.
    /// `ValueError` for another word, an old `seq`, or an option that cannot be taken.
    fn resolve(&mut self, seq: u64, choice: &str, now_s: f64) -> PyResult<()> {
        let c = choice_of(choice)?;
        self.inner
            .resolve(seq, c, now_ns(now_s)?)
            .map_err(value_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "Navigator(state={:?}, path_revision={})",
            state_name(self.inner.state()).0,
            self.inner.path_revision()
        )
    }
}

/// The choice a word names, or a `ValueError` that lists the four.
pub fn choice_of(word: &str) -> PyResult<nav_rs::state::Choice> {
    choice_from_name(word).ok_or_else(|| {
        value_error(format!(
            "choice {word:?} is not reroute, wait, resume or abandon"
        ))
    })
}

/// A `GoalRefusal` exception carrying `reason`, `nearest_free` and `detail`.
fn goal_refusal(py: Python<'_>, r: &goals::GoalRefusal) -> PyResult<PyErr> {
    let err = GoalRefusal::new_err(r.to_string());
    let value = err.value(py);
    let detail = PyDict::new(py);
    match r.reason {
        RefusalReason::Occupied { at } => detail.set_item("at", at)?,
        RefusalReason::InZone { zone } => detail.set_item("zone", zone)?,
        RefusalReason::TooFar { distance_m } => detail.set_item("distance_m", distance_m)?,
        RefusalReason::Plan(e) => {
            detail.set_item("code", e as u8)?;
            detail.set_item("name", snake(&format!("{e:?}")))?;
        }
        _ => {}
    }
    value.setattr("reason", r.reason.name())?;
    value.setattr("nearest_free", r.nearest_free)?;
    value.setattr("detail", detail)?;
    Ok(err)
}

/// Why sending the base to `goal` would be refused, before anything is planned: raises
/// `GoalRefusal` (with the reason, the nearest free spot and a detail dict), returns `None`
/// when nothing known speaks against it. `pose` and `grid` are the evidence (`None`: there is
/// none); `keepouts` are `(x, y, r)` discs; `zones` keep-out polygons; the ages are seconds.
#[pyfunction]
#[pyo3(signature = (goal, pose, grid, footprint=None, params=None, keepouts=None, zones=None, pose_age_s=0.0, map_age_s=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn check_goal(
    py: Python<'_>,
    goal: [f64; 3],
    pose: Option<[f64; 3]>,
    grid: Option<PyRef<'_, LogitGrid>>,
    footprint: Option<&Bound<'_, PyAny>>,
    params: Option<&Bound<'_, PyAny>>,
    keepouts: Option<Vec<[f64; 3]>>,
    zones: Option<PyRef<'_, ZoneLayer>>,
    pose_age_s: f64,
    map_age_s: f64,
) -> PyResult<()> {
    let p: GoalCheck = convert::params(py, params, None)?;
    p.validate().map_err(value_error)?;
    let footprint: Footprint = convert::params(py, footprint, Some("footprint"))?;
    footprint.validate().map_err(value_error)?;
    let keepouts = keepouts
        .unwrap_or_default()
        .into_iter()
        .map(|c| {
            let [x, y, r] = finite("a keep-out", c)?;
            Ok(Circle { x, y, r })
        })
        .collect::<PyResult<Vec<Circle>>>()?;
    // The goal is not checked here: a goal that is not finite is the check's own refusal.
    let goal = Pose2 {
        x_m: goal[0],
        y_m: goal[1],
        theta_rad: goal[2],
    };
    let ev = Evidence {
        pose: pose.map(|p| pose2("pose", p)).transpose()?,
        pose_age_s,
        map: grid.as_ref().map(|g| &g.g),
        map_age_s,
        keepouts: &keepouts,
        zones: zones.as_ref().map(|z| &z.layer),
        footprint: &footprint,
    };
    match py.detach(|| goals::check_goal(goal, &ev, &p)) {
        Ok(()) => Ok(()),
        Err(r) => Err(goal_refusal(py, &r)?),
    }
}

fn place_dict<'py>(py: Python<'py>, p: &Place) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &p.name)?;
    d.set_item("x_m", p.x_m)?;
    d.set_item("y_m", p.y_m)?;
    d.set_item("yaw_deg", p.yaw_deg)?;
    Ok(d)
}

/// Named poses with unique names (case and outer spaces ignored), in the order given. A place
/// is a dict `{"name", "x_m", "y_m", "yaw_deg"}`, its heading in degrees.
#[pyclass(module = "nav_rs")]
pub struct Places {
    inner: RsPlaces,
}

#[pymethods]
impl Places {
    #[new]
    #[pyo3(signature = (places=None))]
    fn new(py: Python<'_>, places: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let list: Vec<Place> = convert::params(py, places, None)?;
        RsPlaces::new(list)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// The places in a JSON file: a list of place dicts.
    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Self> {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| PyOSError::new_err(format!("cannot read {}: {e}", path.display())))?;
        let list: Vec<Place> = serde_json::from_str(&text)
            .map_err(|e| value_error(format!("{}: {e}", path.display())))?;
        RsPlaces::new(list)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// Write the places to `path` as JSON: written beside it first, then renamed over it, so a
    /// reader never sees half a file.
    fn save(&self, path: PathBuf) -> PyResult<()> {
        let text = serde_json::to_string_pretty(self.inner.as_slice()).map_err(value_error)?;
        let name = path
            .file_name()
            .ok_or_else(|| value_error(format!("{} names no file", path.display())))?;
        let mut tmp_name = std::ffi::OsString::from(".");
        tmp_name.push(name);
        tmp_name.push(".tmp");
        let tmp = path.with_file_name(tmp_name);
        let io = |e: std::io::Error| PyOSError::new_err(format!("{}: {e}", path.display()));
        // A temporary file left from before, or a link planted under its name, goes first (a link
        // itself, never what it points at); a new file is then created, which never follows a link.
        if let Err(e) = std::fs::remove_file(&tmp)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            return Err(io(e));
        }
        let written = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .and_then(|mut f| std::io::Write::write_all(&mut f, (text + "\n").as_bytes()));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(io(e));
        }
        std::fs::rename(&tmp, &path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            io(e)
        })
    }

    fn names(&self) -> Vec<String> {
        self.inner.names().into_iter().map(str::to_string).collect()
    }

    /// The place named `name` as a dict, or `None`.
    fn find<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner.find(name).map(|p| place_dict(py, p)).transpose()
    }

    /// The pose `(x, y, theta)` of the place named `name`; `KeyError` when there is none.
    fn pose(&self, name: &str) -> PyResult<(f64, f64, f64)> {
        self.inner
            .find(name)
            .map(|p| pose_out(p.pose()))
            .ok_or_else(|| PyKeyError::new_err(name.to_string()))
    }

    /// Name `pose` `(x, y, theta)`, replacing a place of that name where it stands.
    fn set(&mut self, name: &str, pose: [f64; 3]) -> PyResult<()> {
        let pose = pose2("pose", pose)?;
        self.inner.set(Place::at(name, pose)).map_err(value_error)
    }

    /// Forget the place named `name`; whether there was one.
    fn remove(&mut self, name: &str) -> bool {
        self.inner.remove(name)
    }

    fn as_list<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .as_slice()
            .iter()
            .map(|p| place_dict(py, p))
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!("Places({:?})", self.inner.names())
    }
}

/// A mission's command as Python gets it: `(command, pose)`.
type CmdOut = (&'static str, Option<(f64, f64, f64)>);

/// `MissionCmd` as `(command, pose)`: `("goto", pose)`, `("cancel", None)` or `("none", None)`.
fn cmd_out(c: MissionCmd) -> CmdOut {
    match c {
        MissionCmd::Goto(p) => ("goto", Some(pose_out(p))),
        MissionCmd::Cancel => ("cancel", None),
        _ => ("none", None),
    }
}

/// `(phase, leg)`: `idle`, `driving`, `dwelling`, `done`, `failed` or `canceled`, and the leg
/// for those that have one.
pub fn phase_parts(p: MissionPhase) -> (&'static str, Option<usize>) {
    match p {
        MissionPhase::Idle => ("idle", None),
        MissionPhase::Driving { leg } => ("driving", Some(leg)),
        MissionPhase::Dwelling { leg } => ("dwelling", Some(leg)),
        MissionPhase::Done => ("done", None),
        MissionPhase::Failed { leg } => ("failed", Some(leg)),
        MissionPhase::Canceled => ("canceled", None),
        _ => ("unknown", None),
    }
}

/// `(end, abort reason)`: `reached`, `aborted`, `timed_out` or `canceled`, and for an abort its
/// reason.
pub fn leg_end_parts(e: LegEnd) -> (&'static str, Option<String>) {
    match e {
        LegEnd::Reached => ("reached", None),
        LegEnd::Aborted(r) => ("aborted", Some(snake(&format!("{r:?}")))),
        LegEnd::TimedOut => ("timed_out", None),
        LegEnd::Canceled => ("canceled", None),
        _ => ("unknown", None),
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LegIn {
    label: Option<String>,
    goal: [f64; 3],
    #[serde(default)]
    dwell_s: f64,
}

/// Goals in sequence, as a pure sequencer: each tick it reads the navigation state and says what
/// the host must do next. A leg that fails is tried again, then the mission stops or skips it.
#[pyclass(module = "nav_rs")]
pub struct Mission {
    inner: RsMission,
}

#[pymethods]
impl Mission {
    /// `legs`: dicts `{"label", "goal": (x, y, theta), "dwell_s"}` (label and dwell optional);
    /// `params`: see `default_params("mission")`.
    #[new]
    #[pyo3(signature = (legs, params=None))]
    fn new(
        py: Python<'_>,
        legs: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let legs_in: Vec<LegIn> = convert::params(py, Some(legs), None)?;
        let legs = legs_in
            .into_iter()
            .enumerate()
            .map(|(i, l)| Leg {
                label: l.label.unwrap_or_else(|| format!("leg {i}")),
                goal: Pose2 {
                    x_m: l.goal[0],
                    y_m: l.goal[1],
                    theta_rad: l.goal[2],
                },
                dwell_s: l.dwell_s,
            })
            .collect();
        let params: MissionParams = convert::params(py, params, None)?;
        RsMission::new(legs, params)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// `{"phase": ..., "leg": ...}`: see the phases of the sequencer; `leg` is `None` for
    /// `idle`, `done` and `canceled`.
    #[getter]
    fn phase<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (phase, leg) = phase_parts(self.inner.phase());
        let d = PyDict::new(py);
        d.set_item("phase", phase)?;
        d.set_item("leg", leg)?;
        Ok(d)
    }

    /// Each leg that ended, in order: `{"leg", "tries", "end", "abort_reason"}`.
    #[getter]
    fn records<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .records()
            .iter()
            .map(|r| {
                let (end, reason) = leg_end_parts(r.end);
                let d = PyDict::new(py);
                d.set_item("leg", r.leg)?;
                d.set_item("tries", r.tries)?;
                d.set_item("end", end)?;
                d.set_item("abort_reason", reason)?;
                Ok(d)
            })
            .collect()
    }

    /// Start with the first leg: `("goto", pose)`, or `("none", None)` when already started.
    fn start(&mut self, now_s: f64) -> PyResult<CmdOut> {
        Ok(cmd_out(self.inner.start(now_ns(now_s)?)))
    }

    /// One step, reading the state of `source` (a `Sim` or a `Navigator`) after the host applied
    /// the last command: what to do next.
    fn tick(&mut self, source: &Bound<'_, PyAny>, now_s: f64) -> PyResult<CmdOut> {
        let state: NavState = if let Ok(sim) = source.extract::<PyRef<'_, Sim>>() {
            sim.inner.state()
        } else if let Ok(nav) = source.extract::<PyRef<'_, Navigator>>() {
            nav.inner.state()
        } else {
            return Err(PyTypeError::new_err("source must be a Sim or a Navigator"));
        };
        Ok(cmd_out(self.inner.tick(state, now_ns(now_s)?)))
    }

    /// Cancel the mission: `("cancel", None)` when a leg is being driven.
    fn cancel(&mut self) -> CmdOut {
        cmd_out(self.inner.cancel())
    }

    fn __repr__(&self) -> String {
        let (phase, leg) = phase_parts(self.inner.phase());
        format!(
            "Mission({} legs, phase={phase:?}, leg={leg:?})",
            self.inner.legs().len()
        )
    }
}
