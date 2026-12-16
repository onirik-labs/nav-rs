//! Controllers (`Follower`, `Mppi`) and the guard. A controller proposes a twist, `(v, w)` in
//! m/s and rad/s; `guard` disposes.

use nav_rs::Pose2;
use nav_rs::controller::{
    ControlInput, ControlStep, Controller as _, ControllerSpec, LocalController, Mover,
};
use nav_rs::costmap::Circle;
use nav_rs::follow::{DiffDriveBase, DiffTwist, FollowParams, Limits};
use nav_rs::footprint::Footprint;
use nav_rs::guard::{Aimed, Areas, GuardParams, StopReason, Verdict, guard_zoned};
use nav_rs::mppi::MppiParams;
use numpy::{AllowTypeChange, PyArray2, PyArrayLike2};
use pyo3::PyClassInitializer;
use pyo3::prelude::*;

use crate::convert::{self, finite, path_out, snake, value_error};
use crate::grid::CostGrid;
use crate::planning::SpeedZones;

/// `(x, y, theta)` as a pose; `what` names it in the error when it is not finite, or `(x, y)` is
/// farther than [`crate::convert::MAX_COORD_M`] from the origin.
pub fn pose2(what: &str, pose: [f64; 3]) -> PyResult<Pose2> {
    let [theta] = finite(what, [pose[2]])?;
    let [x, y] = crate::convert::point(what, [pose[0], pose[1]])?;
    Ok(Pose2 {
        x_m: x,
        y_m: y,
        theta_rad: theta,
    })
}

/// `(v, w)` as a twist, finite.
pub fn twist(cmd: (f64, f64)) -> PyResult<DiffTwist> {
    let [v, w] = finite("cmd", [cmd.0, cmd.1])?;
    Ok(DiffTwist { v, w })
}

/// An optional string as Python writes it.
pub fn repr_opt(s: &Option<String>) -> String {
    s.as_ref().map_or("None".into(), |s| format!("{s:?}"))
}

/// `(verdict, reason)`: `"admit"`, `"slowed"`, `"limited"` or `"stopped"` and, for a stop, why.
pub fn verdict_name(v: Verdict) -> (&'static str, Option<String>) {
    match v {
        Verdict::Admit => ("admit", None),
        Verdict::Slowed => ("slowed", None),
        Verdict::Limited => ("limited", None),
        Verdict::Stopped(r) => ("stopped", Some(stop_reason(r))),
        // A verdict this build does not name: reported, never read as an admit.
        _ => ("unknown", None),
    }
}

/// The stop reasons, as Python spells them.
const STOP_REASONS: [StopReason; 6] = [
    StopReason::NoCostmap,
    StopReason::StaleCostmap,
    StopReason::Collision,
    StopReason::TurnBlocked,
    StopReason::Keepout,
    StopReason::Unsweepable,
];

/// `no_costmap`, `stale_costmap`, `collision`, `turn_blocked`, `keepout` or `unsweepable`.
pub fn stop_reason(r: StopReason) -> String {
    snake(&format!("{r:?}"))
}

/// The verdict a `(verdict, reason)` pair names: the inverse of [`verdict_name`].
pub fn verdict_of(verdict: &str, reason: Option<&str>) -> PyResult<Verdict> {
    match (verdict, reason) {
        ("admit", None) => Ok(Verdict::Admit),
        ("slowed", None) => Ok(Verdict::Slowed),
        ("limited", None) => Ok(Verdict::Limited),
        ("stopped", Some(r)) => STOP_REASONS
            .into_iter()
            .find(|&s| stop_reason(s) == r)
            .map(Verdict::Stopped)
            .ok_or_else(|| value_error(format!("no stop reason is named {r:?}"))),
        ("stopped", None) => Err(value_error("a stop needs its reason")),
        (v, Some(_)) if v != "stopped" => Err(value_error(format!("{v:?} carries no reason"))),
        (v, _) => Err(value_error(format!(
            "verdict {v:?} is not admit, slowed, limited or stopped"
        ))),
    }
}

/// One control step's outcome.
#[pyclass(frozen, get_all, module = "nav_rs")]
#[derive(Clone)]
pub struct Step {
    /// `(v, w)`: m/s forward and rad/s counter-clockwise.
    pub cmd: (f64, f64),
    /// MPPI found nothing it could drive and RPP drove this step.
    pub fell_back: bool,
    /// Rollouts scored, of `samples`; 0 for RPP.
    pub evaluated: u32,
    pub samples: u32,
    /// Rollouts that stayed off inscribed and lethal cells.
    pub free: u32,
    /// The heading a turn in place stops at, when the step is one: give it to `guard`.
    pub turn_to: Option<f64>,
}

impl Step {
    pub fn of(s: ControlStep, turn_to: Option<f64>) -> Self {
        Self {
            cmd: (s.cmd.v, s.cmd.w),
            fell_back: s.fell_back,
            evaluated: s.evaluated,
            samples: s.samples,
            free: s.free,
            turn_to,
        }
    }
}

#[pymethods]
impl Step {
    fn __repr__(&self) -> String {
        format!(
            "Step(cmd={:?}, fell_back={}, evaluated={}/{}, free={}, turn_to={:?})",
            self.cmd, self.fell_back, self.evaluated, self.samples, self.free, self.turn_to
        )
    }
}

/// What the guard made of a twist.
#[pyclass(frozen, get_all, module = "nav_rs")]
pub struct Guarded {
    /// `(v, w)` after the guard: the twist, slowed, or `(0, 0)` for a stop.
    pub cmd: (f64, f64),
    /// `"admit"`, `"slowed"`, `"limited"` (held to a speed zone's limit) or `"stopped"`.
    pub verdict: &'static str,
    /// For a stop: `no_costmap`, `stale_costmap`, `collision`, `turn_blocked`, `keepout` or
    /// `unsweepable` (a command or a sweep the guard cannot sample).
    pub reason: Option<String>,
}

#[pymethods]
impl Guarded {
    fn __repr__(&self) -> String {
        format!(
            "Guarded(cmd={:?}, verdict={:?}, reason={})",
            self.cmd,
            self.verdict,
            repr_opt(&self.reason)
        )
    }
}

/// The guard: admit, slow or stop `cmd` from `pose` against the cost crop `crop`.
///
/// A stop is `(0, 0)`. `turn_to` is the heading a turn in place stops at, when known;
/// `keepouts` are `(x, y, r)` discs checked on every sample; `age_ms` is the crop's age;
/// `speed_zones` hold the command to each zone's top speed along its sweep. No crop at all is a
/// stop.
///
/// `ValueError` for a non-finite twist, pose, heading or keep-out, and for `limits` that
/// `Limits::validate` refuses: no command is judged, so the caller must stop the base itself.
#[pyfunction]
#[pyo3(signature = (cmd, pose, crop, params=None, limits=None, age_ms=0, turn_to=None, keepouts=None, speed_zones=None))]
#[allow(clippy::too_many_arguments)]
pub fn guard(
    py: Python<'_>,
    cmd: (f64, f64),
    pose: [f64; 3],
    crop: Option<PyRef<'_, CostGrid>>,
    params: Option<&Bound<'_, PyAny>>,
    limits: Option<&Bound<'_, PyAny>>,
    age_ms: u64,
    turn_to: Option<f64>,
    keepouts: Option<Vec<[f64; 3]>>,
    speed_zones: Option<PyRef<'_, SpeedZones>>,
) -> PyResult<Guarded> {
    let params: GuardParams = convert::params(py, params, None)?;
    let base = DiffDriveBase {
        limits: convert::params(py, limits, None)?,
    };
    base.limits.validate().map_err(value_error)?;
    let aimed = Aimed {
        cmd: twist(cmd)?,
        turn_to: turn_to
            .map(|t| finite("turn_to", [t]))
            .transpose()?
            .map(|[t]| t),
    };
    let keepouts = keepouts
        .unwrap_or_default()
        .into_iter()
        .map(|c| {
            let [x, y, r] = finite("a keep-out", c)?;
            Ok(Circle { x, y, r })
        })
        .collect::<PyResult<Vec<Circle>>>()?;
    let areas = Areas {
        keepouts: &keepouts,
        speed: speed_zones.as_ref().map(|z| &z.zones),
    };
    let (out, verdict) = guard_zoned(
        aimed,
        pose2("pose", pose)?,
        crop.as_ref().map(|c| &c.g),
        age_ms,
        areas,
        &base,
        &params,
    );
    let (verdict, reason) = verdict_name(verdict);
    Ok(Guarded {
        cmd: (out.v, out.w),
        verdict,
        reason,
    })
}

/// A path follower: [`Follower`] (regulated pure pursuit) or [`Mppi`]. Call `new_path()` when
/// the path changes and `note_stopped()` when the guard stopped the base; `step` once per
/// control tick.
#[pyclass(subclass, module = "nav_rs")]
pub struct Controller {
    inner: LocalController,
    base: DiffDriveBase,
    footprint: Footprint,
    dt: f64,
}

impl Controller {
    fn build(
        py: Python<'_>,
        spec: ControllerSpec,
        limits: Option<&Bound<'_, PyAny>>,
        footprint: Option<&Bound<'_, PyAny>>,
        dt: f64,
    ) -> PyResult<Self> {
        let footprint: Footprint = convert::params(py, footprint, Some("footprint"))?;
        footprint.validate().map_err(value_error)?;
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(value_error(format!("dt {dt} must be > 0")));
        }
        let limits: Limits = convert::params(py, limits, None)?;
        limits.validate().map_err(value_error)?;
        Ok(Self {
            inner: LocalController::new(spec),
            base: DiffDriveBase { limits },
            footprint,
            dt,
        })
    }
}

#[pymethods]
impl Controller {
    /// `"rpp"` or `"mppi"`.
    #[getter]
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    /// A new path: start over at its first segment.
    fn new_path(&mut self) {
        self.inner.new_path();
    }

    /// Someone else (the guard, an operator) stopped the base.
    fn note_stopped(&mut self) {
        self.inner.note_stopped();
    }

    /// Whether the goal pose is reached.
    fn done(&self) -> bool {
        self.inner.done()
    }

    /// The heading the last step's turn in place stops at, if it is one.
    fn turning_to(&self) -> Option<f64> {
        self.inner.turning_to()
    }

    /// Whether the controller steers round what it sees itself (MPPI) rather than holding to
    /// the path and leaving the stop to the guard (RPP).
    #[getter]
    fn avoids(&self) -> bool {
        self.inner.avoids()
    }

    /// The part of `path` still ahead of `pose`, as an `(N, 2)` array.
    fn remaining<'py>(
        &self,
        py: Python<'py>,
        pose: [f64; 3],
        path: PyArrayLike2<'py, f64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let p = convert::path(&path, 0)?;
        Ok(path_out(
            py,
            &self.inner.remaining(pose2("pose", pose)?, &p),
        ))
    }

    /// One control tick: the twist to try, from `pose` `(x, y, theta)` along `path` (`(N, 2)`
    /// metres, `N >= 2`), turning onto `goal_yaw` at its end, with `crop` the cost grid round
    /// the base and `movers` people as `(x, y, vx, vy, r)`. The GIL is released while it runs.
    #[pyo3(signature = (pose, path, goal_yaw, crop=None, movers=None))]
    fn step(
        &mut self,
        py: Python<'_>,
        pose: [f64; 3],
        path: PyArrayLike2<'_, f64, AllowTypeChange>,
        goal_yaw: f64,
        crop: Option<PyRef<'_, CostGrid>>,
        movers: Option<Vec<[f64; 5]>>,
    ) -> PyResult<Step> {
        let path = convert::path(&path, 2)?;
        let [goal_yaw] = finite("goal_yaw", [goal_yaw])?;
        let movers = movers
            .unwrap_or_default()
            .into_iter()
            .map(|m| {
                let [x, y, vx, vy, r] = finite("a mover", m)?;
                Ok(Mover { x, y, vx, vy, r })
            })
            .collect::<PyResult<Vec<Mover>>>()?;
        let crop = crop.as_ref().map(|c| &c.g);
        let input = ControlInput {
            pose: pose2("pose", pose)?,
            path: &path,
            goal_yaw,
            crop,
            movers: &movers,
            dt: self.dt,
            footprint: self.footprint,
        };
        let (inner, base) = (&mut self.inner, &self.base);
        Ok(py.detach(|| {
            inner.prepare(base, &input);
            let s = inner.step(base, &input);
            Step::of(s, inner.turning_to())
        }))
    }
}

/// Regulated pure pursuit.
#[pyclass(extends = Controller, module = "nav_rs")]
pub struct Follower;

#[pymethods]
impl Follower {
    /// `params`: `FollowParams` as a dict (see `default_params("follow")`); `limits` the base's
    /// speed and acceleration caps; `footprint` its outline; `dt` the control period, s.
    #[new]
    #[pyo3(signature = (params=None, limits=None, footprint=None, dt=0.05))]
    fn new(
        py: Python<'_>,
        params: Option<&Bound<'_, PyAny>>,
        limits: Option<&Bound<'_, PyAny>>,
        footprint: Option<&Bound<'_, PyAny>>,
        dt: f64,
    ) -> PyResult<PyClassInitializer<Self>> {
        let follow: FollowParams = convert::params(py, params, None)?;
        follow.validate().map_err(value_error)?;
        Ok(PyClassInitializer::from(Controller::build(
            py,
            ControllerSpec::Rpp(follow),
            limits,
            footprint,
            dt,
        )?)
        .add_subclass(Self))
    }
}

/// MPPI on the path, with RPP for the final turn and as the fallback. The GIL is released while
/// a step solves; `Mppi.step` on the same object from two threads at once raises.
#[pyclass(extends = Controller, module = "nav_rs")]
pub struct Mppi;

#[pymethods]
impl Mppi {
    /// `params`: `MppiParams` as a dict (see `default_params("mppi")`), `follow` the RPP
    /// follower's; the rest as for `Follower`. `budget` is wall-clock seconds a solve may score
    /// for: a cut makes a step depend on the machine's speed, so raise it (say to 1e6) wherever
    /// two runs must agree.
    #[new]
    #[pyo3(signature = (params=None, follow=None, limits=None, footprint=None, dt=0.05))]
    fn new(
        py: Python<'_>,
        params: Option<&Bound<'_, PyAny>>,
        follow: Option<&Bound<'_, PyAny>>,
        limits: Option<&Bound<'_, PyAny>>,
        footprint: Option<&Bound<'_, PyAny>>,
        dt: f64,
    ) -> PyResult<PyClassInitializer<Self>> {
        let mppi: MppiParams = convert::params(py, params, None)?;
        mppi.validate().map_err(value_error)?;
        let follow: FollowParams = convert::params(py, follow, None)?;
        follow.validate().map_err(value_error)?;
        Ok(PyClassInitializer::from(Controller::build(
            py,
            ControllerSpec::Mppi { follow, mppi },
            limits,
            footprint,
            dt,
        )?)
        .add_subclass(Self))
    }
}
