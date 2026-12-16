//! Tick-differencing SE(2) integrator with anisotropic, distance-proportional covariance.

use crate::diff_drive::DiffDriveKinematics;
use crate::kiwi3::{Kiwi3Kinematics, mat3_from_rows};
use crate::{Kinematics, Pose2, Twist2};

use glam::{DMat3, DVec3};

/// Process-noise densities: plausible priors, NOT measured. Lateral is far worse than
/// longitudinal because the omni rollers freewheel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CovParams {
    /// Longitudinal position variance per metre travelled, m^2/m.
    pub long_m2_per_m: f64,
    /// Lateral position variance per metre travelled, m^2/m.
    pub lat_m2_per_m: f64,
    /// Heading variance per metre travelled, rad^2/m.
    pub yaw_rad2_per_m: f64,
    /// Heading variance per radian turned, rad^2/rad.
    pub yaw_rad2_per_rad: f64,
}

impl Default for CovParams {
    fn default() -> Self {
        Self {
            long_m2_per_m: 1e-4,
            lat_m2_per_m: 2.5e-3, // 25x longitudinal: the freewheeling-roller direction
            yaw_rad2_per_m: 1e-3,
            yaw_rad2_per_rad: 5e-3,
        }
    }
}

impl CovParams {
    /// Refuse densities the covariance cannot grow by.
    pub fn validate(&self) -> Result<(), String> {
        let nonneg = [
            ("long_m2_per_m", self.long_m2_per_m),
            ("lat_m2_per_m", self.lat_m2_per_m),
            ("yaw_rad2_per_m", self.yaw_rad2_per_m),
            ("yaw_rad2_per_rad", self.yaw_rad2_per_rad),
        ];
        for (name, v) in nonneg {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("{name} {v} must be finite and >= 0"));
            }
        }
        Ok(())
    }
}

/// Integrator configuration: encoder resolution + covariance growth parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OdomConfig {
    /// Encoder resolution, ticks per wheel revolution (4096 for a 12-bit encoder).
    pub ticks_per_rev: u32,
    /// Covariance growth model (anisotropic, distance-proportional).
    pub cov: CovParams,
    /// The smallest tick delta on ANY one wheel that counts as motion, gating an encoder that
    /// flickers at rest. A value of 0 behaves as 1: a zero delta is never motion.
    ///
    /// It gates the WHOLE reading, not just [`WheelOdom::moving`]: below it the twist is zero and
    /// the pose, covariance and distance do not advance.
    ///
    /// See [`TickIntegrator::update`] for why the threshold exists, the
    /// SPLIT-BASELINE rule that keeps a held delta from diluting the eventual velocity, and the one
    /// crawl band that rule still reports as a duty cycle.
    pub moving_min_ticks: u32,
}

impl Default for OdomConfig {
    fn default() -> Self {
        Self {
            ticks_per_rev: 4096,
            cov: CovParams::default(),
            moving_min_ticks: 1,
        }
    }
}

impl OdomConfig {
    /// Refuse a configuration the integrator cannot run.
    pub fn validate(&self) -> Result<(), String> {
        if self.ticks_per_rev == 0 {
            return Err("ticks_per_rev must be >= 1".into());
        }
        self.cov.validate()
    }
}

/// Tick stream rejected by the integrator.
#[derive(Debug, thiserror::Error)]
pub enum OdomError {
    /// Stamps must strictly increase — a repeated or reversed stamp would divide by a
    /// non-positive dt and poison the pose with NaN/Inf.
    #[error("non-monotonic tick stamp: last {last_ns} ns, got {got_ns} ns")]
    NonMonotonicStamp {
        /// Stamp of the previously accepted reading.
        last_ns: u64,
        /// The offending stamp.
        got_ns: u64,
    },
    /// A reading carried fewer channels than the model reads. Only reachable through
    /// [`AnyIntegrator`], where the channel count is not checked by the type system.
    #[error("model reads {need} tick channels, reading carried {got}")]
    TooFewChannels {
        /// Channels the model needs.
        need: usize,
        /// Channels the reading carried.
        got: usize,
    },
    /// A stamp that is monotone but is not on the host epoch — process uptime, most likely.
    ///
    /// See [`EPOCH_FLOOR_NS`].
    #[error(
        "tick stamp {got_ns} ns is not a host-epoch time (floor {floor_ns}); a monotonic uptime \
         clock is the usual cause, and it offsets wheel odometry from everything else by decades"
    )]
    NotEpochStamped {
        /// The offending stamp.
        got_ns: u64,
        /// The floor it failed.
        floor_ns: u64,
    },
    /// An [`AnyIntegratorState`] restored into an integrator of the other wheel model.
    #[error("state for a {got}-wheel model restored into a {need}-wheel integrator")]
    ModelMismatch {
        /// Wheels this integrator's model has.
        need: usize,
        /// Wheels the state was frozen from.
        got: usize,
    },
}

/// The earliest stamp this integrator will accept, in host-epoch nanoseconds: 1.6e9 s after the
/// Unix epoch, in September 2020.
///
/// Producers stamp tick readings in NANOSECONDS SINCE THE UNIX EPOCH, and this is the one integer
/// compare that enforces it where the stamp is USED. It catches a common mistake:
/// ticks stamped with monotonic process uptime offset wheel odometry from every epoch-stamped
/// source by ~1.75e9 seconds and pass every monotonicity check, because uptime is strictly
/// monotone too.
///
/// It rejects any stamp not on the host-epoch axis, a mock clock starting at zero included — so
/// a replay from zero is refused, by design.
pub const EPOCH_FLOOR_NS: u64 = 1_600_000_000_000_000_000;

/// One integrated odometry estimate.
#[derive(Clone, Copy, Debug)]
pub struct WheelOdom {
    /// Capture stamp of the tick reading this estimate integrates to.
    pub ts_ns: u64,
    /// Integrated SE(2) pose in the odom frame.
    pub pose: Pose2,
    /// Body twist over the last interval, rad/s internal.
    pub twist: Twist2,
    /// 3x3 covariance over (x, y, theta), world frame.
    pub cov: [[f64; 3]; 3],
    /// Accumulated path length, metres.
    pub distance_m: f64,
    /// Some wheel moved by at least [`OdomConfig::moving_min_ticks`] since the baseline reading.
    ///
    /// When this is false the whole estimate stood still: twist zero, pose and covariance
    /// unchanged: the twist agrees with this flag. [`TickIntegrator::update`] explains the
    /// deadband behind it.
    pub moving: bool,
}

/// The planar 3x3 `(x, y, theta)` covariance widened to the row-major 6x6 every pose message
/// wants, with the unobserved DOFs marked unknown.
///
/// The layout is PHYSICS, not wire format, so there is one implementation and it lives where the
/// covariance is produced. The 1e6 matters: an all-zero default reads to every consumer as
/// "perfectly known" rather than "not estimated". Both shapes are row-major over `(x, y, theta)`.
pub fn planar_covariance_6x6(cov: &[f64; 9]) -> [f64; 36] {
    let mut out = [0.0; 36];
    for (i, row) in [0usize, 1, 5].into_iter().enumerate() {
        for (j, col) in [0usize, 1, 5].into_iter().enumerate() {
            out[row * 6 + col] = cov[i * 3 + j];
        }
    }
    for k in [2usize, 3, 4] {
        out[k * 6 + k] = 1e6;
    }
    out
}

/// Differences cumulative tick readings into exact SE(2) steps, so a dropped reading loses time
/// resolution but never distance: the next difference spans the gap.
///
/// Generic over the wheel model `K` and its channel count `N`, one tick channel per wheel in the
/// order `K` documents. `K` supplies only the forward map; the covariance growth comes entirely
/// from [`CovParams`].
///
/// # Example
///
/// The two things a caller gets wrong: stamps are HOST-EPOCH nanoseconds, and the first reading
/// only baselines.
///
/// ```
/// use nav_odometry::{DiffDriveGeometry, DiffDriveKinematics, OdomConfig, TickIntegrator};
///
/// let kin = DiffDriveKinematics::new(DiffDriveGeometry {
///     wheel_radius_m: 0.05,
///     track_width_m: 0.40,
/// })
/// .expect("both dimensions positive");
/// let mut odom: TickIntegrator<DiffDriveKinematics, 2> =
///     TickIntegrator::new(kin, OdomConfig::default());
///
/// // A host-epoch stamp. A monotonic uptime clock is REFUSED, on this first reading too —
/// // see `EPOCH_FLOOR_NS`.
/// let t0 = 1_700_000_000_000_000_000;
///
/// // The first reading establishes the baseline every later delta is measured from; it moves
/// // nothing and reports no motion.
/// let first = odom.update(t0, [0, 0]).expect("baseline");
/// assert_eq!(first.pose.x_m, 0.0);
/// assert!(!first.moving);
///
/// // One second later both wheels have turned a quarter revolution (1024 of 4096 ticks), so
/// // the base has driven straight ahead by r * pi/2.
/// let step = odom.update(t0 + 1_000_000_000, [1024, 1024]).expect("step");
/// assert!(step.moving);
/// assert!((step.pose.x_m - 0.05 * std::f64::consts::FRAC_PI_2).abs() < 1e-12);
/// assert_eq!(step.pose.y_m, 0.0, "a differential base cannot move sideways");
/// assert_eq!(step.pose.theta_rad, 0.0, "equal wheels cannot turn");
/// ```
#[derive(Clone, Debug)]
pub struct TickIntegrator<K: Kinematics<N> = Kiwi3Kinematics, const N: usize = 3> {
    kin: K,
    cfg: OdomConfig,
    pose: Pose2,
    /// Converted back to a plain array at the boundary, so no caller sees glam.
    cov: DMat3,
    distance_m: f64,
    /// The baseline the next reading differences against: a STAMP and a TICK vector, advanced
    /// together or held together. `None` before the first reading.
    ///
    /// One field, two baselines, and [`TickIntegrator::update`] is where the rule for advancing
    /// each of them lives: holding the stamp when only the ticks needed holding is the velocity
    /// error described there.
    last: Option<(u64, [i32; N])>,
}

impl<K: Kinematics<N>, const N: usize> TickIntegrator<K, N> {
    /// Fresh integrator at the odom-frame origin. `cfg` is not checked: see
    /// [`OdomConfig::validate`].
    pub fn new(kin: K, cfg: OdomConfig) -> Self {
        Self {
            kin,
            cfg,
            pose: Pose2::default(),
            cov: DMat3::ZERO,
            distance_m: 0.0,
            last: None,
        }
    }

    /// Folds one cumulative tick reading into the pose. The first reading only baselines.
    ///
    /// # The deadband, and the split baseline that makes it honest
    ///
    /// **Below [`OdomConfig::moving_min_ticks`] the robot did not move.** A 12-bit encoder
    /// resolves 4096 counts/rev, 0.088 deg a count, and when the true wheel angle sits on a count
    /// boundary, sensor noise decides which side each read lands on. A parked base then reports
    /// occasional twists of exactly one count, either sign: a value straddling a quantization
    /// boundary, not motion.
    ///
    /// Left on the wire, `omega = dticks * tick_rad / dt` turns that one count into a twist
    /// (one count in a 10 ms period is 0.15 rad/s of wheel rate), and two things break downstream:
    ///
    ///  - **Sensor fusion.** The result is an IMPULSE TRAIN, mostly exact zeros and a few spikes of
    ///    one fixed magnitude, not the zero-mean Gaussian an EKF assumes. Every spike is a large
    ///    innovation that yanks the yaw estimate, so a parked robot jitters in `robot_localization`.
    ///  - **The covariance.** `propagate_cov` grows P with `ds`, so integrating flicker inflates
    ///    the uncertainty of a pose that never changed.
    ///
    /// So a sub-threshold reading advances NOTHING: no twist, no pose, no covariance, no distance.
    /// `moving_min_ticks` is the one threshold for this flicker; there is no second one to
    /// disagree with it.
    ///
    /// **`self.last` holds a STAMP and a TICK VECTOR, and they advance on different rules.**
    /// Holding the stamp with the ticks on every sub-threshold read would let a parked robot
    /// accumulate a `dt` as long as it stood there, and the next real reading would be divided by
    /// it: parked 60 s at 100 Hz, then 100 ticks/wheel in one period, reads 6,000x too slow with
    /// `moving: true` beside it. The pose stays right (`body_displacement(dt)` cancels dt), so only
    /// a twist test sees it. The rules:
    ///
    ///  - **Delta EXACTLY ZERO**, the parked case: advance BOTH. Nothing is accumulating, and
    ///    advancing the stamp keeps `dt` from building up.
    ///  - **`0 < |delta| < min_ticks`**, a partial delta pending: hold BOTH. The delta ACCUMULATES
    ///    until it crosses, and the velocity is over the true accumulation window. Advancing the
    ///    ticks instead would re-zero the delta every read, and a slow crawl would never register.
    ///  - **At or above the threshold**: publish, and reset both to the current reading.
    ///
    /// Dither cannot dilute under that rule: alternating +1/-1 measures 1, 0, 1, 0 against the held
    /// baseline, and every 0 resets the stamp, so `dt` never grows past a couple of reads.
    ///
    /// # The limitation this still has
    ///
    /// A GENUINE CRAWL OF EXACTLY ONE COUNT PER READ publishes as a ~50% duty cycle: the reads that
    /// reach the threshold carry the correct amplitude (two counts over two periods is the true
    /// rate), and the reads between them publish zero, so the TIME AVERAGE is half the truth. With
    /// `moving_min_ticks: 2`, a 4096-count encoder, a 0.05 m wheel and 100 readings a second, the
    /// affected band is 0 to ~7.7 mm/s (7.67e-5 m/tick).
    ///
    /// That is worse than exact and better than both alternatives: the dilution above, and the
    /// impulse train. A consumer that needs the bottom of that band correct needs a finer encoder,
    /// not a smaller threshold: at `moving_min_ticks: 1` the flicker is back on the wire in full.
    /// `a_one_count_per_read_crawl_publishes_as_a_duty_cycle` pins the behaviour.
    pub fn update(&mut self, ts_ns: u64, ticks: [i32; N]) -> Result<WheelOdom, OdomError> {
        // BEFORE the first-reading branch: the first stamp establishes the baseline, so an
        // uptime clock has to be refused there or it is never refused at all.
        if ts_ns < EPOCH_FLOOR_NS {
            return Err(OdomError::NotEpochStamped {
                got_ns: ts_ns,
                floor_ns: EPOCH_FLOOR_NS,
            });
        }
        let Some((last_ts, last_ticks)) = self.last else {
            self.last = Some((ts_ns, ticks));
            return Ok(self.snapshot(ts_ns, Twist2::default(), false));
        };
        if ts_ns <= last_ts {
            return Err(OdomError::NonMonotonicStamp {
                last_ns: last_ts,
                got_ns: ts_ns,
            });
        }
        let dt = (ts_ns - last_ts) as f64 * 1e-9;
        let tick_rad = 1.0 / crate::ticks_per_rad(self.cfg.ticks_per_rev);
        let mut omega = [0.0; N];
        let mut moving = false;
        // Whether ANY channel differs from the baseline at all. Distinct from `moving`, and the
        // distinction is the whole split-baseline rule — see this method's doc.
        let mut pending = false;
        let min_ticks = i64::from(self.cfg.moving_min_ticks.max(1));
        for ((o, now), before) in omega.iter_mut().zip(ticks).zip(last_ticks) {
            let dticks = i64::from(now) - i64::from(before);
            moving |= dticks.abs() >= min_ticks;
            pending |= dticks != 0;
            *o = dticks as f64 * tick_rad / dt;
        }
        // Sub-threshold: nothing advances on the ESTIMATE side — no twist, no pose, no covariance,
        // no distance. What advances on the BASELINE side depends on `pending`, and that is the
        // split-baseline rule in this method's doc: a zero delta has nothing accumulating, so
        // its stamp must move or a parked robot dilutes the next real velocity by however long it
        // stood there. A partial delta holds both, so the eventual
        // velocity is over the true accumulation window.
        if !moving {
            if !pending {
                self.last = Some((ts_ns, ticks));
            }
            return Ok(self.snapshot(ts_ns, Twist2::default(), false));
        }
        let twist = self.kin.body_twist(omega);
        let (dx_b, dy_b, dtheta) = twist.body_displacement(dt);
        let ds = dx_b.hypot(dy_b);
        self.propagate_cov(dx_b, dy_b, dtheta, ds);
        self.pose = self.pose.shifted(dx_b, dy_b, dtheta);
        self.distance_m += ds;
        self.last = Some((ts_ns, ticks));
        // `true` LITERALLY, not the variable: past the branch above `moving` cannot be anything
        // else, and writing the invariant is what makes the post-deadband contract visible here.
        Ok(self.snapshot(ts_ns, twist, true))
    }

    /// EKF-style propagation: P = F P F^T + G Q G^T with Q diagonal in the body frame
    /// (longitudinal / lateral / yaw), rotated into world by G. Uses the PRE-step theta.
    fn propagate_cov(&mut self, dx_b: f64, dy_b: f64, dtheta: f64, ds: f64) {
        let (sin, cos) = self.pose.theta_rad.sin_cos();
        // F, the Jacobian of the pose update, written ROW-major: row i is the sensitivity of
        // output state i. glam is COLUMN-major, hence `mat3_from_rows`. F is not symmetric, and
        // `F P F^T` with F transposed is a different, entirely plausible-looking matrix.
        let f = mat3_from_rows([
            [1.0, 0.0, -(sin * dx_b + cos * dy_b)],
            [0.0, 1.0, cos * dx_b - sin * dy_b],
            [0.0, 0.0, 1.0],
        ]);
        // G rotates body-frame noise into the world: a rotation about the heading.
        let g = DMat3::from_rotation_z(self.pose.theta_rad);
        let q = DMat3::from_diagonal(DVec3::new(
            self.cfg.cov.long_m2_per_m * ds,
            self.cfg.cov.lat_m2_per_m * ds,
            self.cfg.cov.yaw_rad2_per_m * ds + self.cfg.cov.yaw_rad2_per_rad * dtheta.abs(),
        ));

        let next = f * self.cov * f.transpose() + g * q * g.transpose();

        // Re-symmetrise so float drift cannot make the matrix asymmetric over long runs.
        self.cov = (next + next.transpose()) * 0.5;
    }

    /// Everything [`update`](Self::update) carries between readings, for a keyframe.
    pub fn state(&self) -> IntegratorState<N> {
        IntegratorState {
            pose: self.pose,
            cov: self.cov.transpose().to_cols_array_2d(),
            distance_m: self.distance_m,
            last: self.last,
        }
    }

    /// Resume from [`state`](Self::state). The kinematics and config stay this integrator's own.
    pub fn restore(&mut self, s: IntegratorState<N>) {
        self.pose = s.pose;
        self.cov = DMat3::from_cols_array_2d(&s.cov).transpose();
        self.distance_m = s.distance_m;
        self.last = s.last;
    }

    fn snapshot(&self, ts_ns: u64, twist: Twist2, moving: bool) -> WheelOdom {
        WheelOdom {
            ts_ns,
            pose: self.pose,
            twist,
            // `to_cols_array_2d` yields COLUMNS. `P` is symmetric by construction, so the two
            // agree; the transpose is written anyway so the code says "rows".
            cov: self.cov.transpose().to_cols_array_2d(),
            distance_m: self.distance_m,
            moving,
        }
    }
}

/// A [`TickIntegrator`]'s run state without its kinematics or config: what a resumed run needs so
/// its next reading differences against the real baseline rather than baselining again at zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntegratorState<const N: usize> {
    /// Integrated pose.
    pub pose: Pose2,
    /// Covariance over `(x, y, theta)`, ROW-major.
    pub cov: [[f64; 3]; 3],
    /// Accumulated path length, metres.
    pub distance_m: f64,
    /// The `(stamp, ticks)` baseline, `None` before the first reading.
    pub last: Option<(u64, [i32; N])>,
}

/// [`IntegratorState`] tagged by wheel model, as [`AnyIntegrator`] holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnyIntegratorState {
    /// Three-wheel omni base.
    Kiwi3(IntegratorState<3>),
    /// Two-wheel differential base.
    DiffDrive(IntegratorState<2>),
}

/// A [`TickIntegrator`] whose wheel model is chosen at RUN time.
///
/// No `Default`, unlike the bare `TickIntegrator` whose default type parameter is the three-wheel
/// model: on a two-wheel base, selecting a model by omission is the gap between odometry and
/// fiction.
///
/// # Example
///
/// ```
/// use nav_odometry::{
///     AnyIntegrator, DiffDriveGeometry, DiffDriveKinematics, Model, OdomConfig, OdomError,
/// };
///
/// let kin = DiffDriveKinematics::new(DiffDriveGeometry {
///     wheel_radius_m: 0.05,
///     track_width_m: 0.40,
/// })
/// .expect("both dimensions positive");
/// let mut any = AnyIntegrator::new(Model::DiffDrive(kin), OdomConfig::default());
/// assert_eq!(any.wheels(), 2);
///
/// // Host-epoch stamps (see `EPOCH_FLOOR_NS`), and a THREE-channel reading: the two-wheel model
/// // takes the front two in its own `[left, right]` order and ignores the rest.
/// let t0 = 1_700_000_000_000_000_000;
/// any.update(t0, &[0, 0, 0]).expect("baseline");
/// let o = any.update(t0 + 1_000_000_000, &[1024, 1024, -9_999]).expect("step");
/// assert_eq!(o.pose.theta_rad, 0.0, "a surplus channel must not turn the base");
///
/// // Fewer channels than the model has wheels is an error, not a silent zero.
/// assert!(matches!(
///     any.update(t0 + 2_000_000_000, &[0]),
///     Err(OdomError::TooFewChannels { need: 2, got: 1 })
/// ));
/// ```
#[derive(Debug)]
pub enum AnyIntegrator {
    /// Three-wheel omni base.
    Kiwi3(TickIntegrator<Kiwi3Kinematics, 3>),
    /// Two-wheel differential base.
    DiffDrive(TickIntegrator<DiffDriveKinematics, 2>),
}

/// The first `N` channels, or an error naming both counts.
fn prefix<const N: usize>(ticks: &[i32]) -> Result<[i32; N], OdomError> {
    if ticks.len() < N {
        return Err(OdomError::TooFewChannels {
            need: N,
            got: ticks.len(),
        });
    }
    Ok(std::array::from_fn(|i| ticks[i]))
}

/// The kinematics a run-time model name resolves to, before the integrator wraps it.
#[derive(Clone, Copy, Debug)]
pub enum Model {
    /// Three-wheel omni base.
    Kiwi3(Kiwi3Kinematics),
    /// Two-wheel differential base.
    DiffDrive(DiffDriveKinematics),
}

impl AnyIntegrator {
    /// Wraps a resolved model in its integrator. `cfg` is not checked: see
    /// [`OdomConfig::validate`].
    pub fn new(model: Model, cfg: OdomConfig) -> Self {
        match model {
            Model::Kiwi3(k) => Self::Kiwi3(TickIntegrator::new(k, cfg)),
            Model::DiffDrive(k) => Self::DiffDrive(TickIntegrator::new(k, cfg)),
        }
    }

    /// How many tick channels this model reads.
    pub fn wheels(&self) -> usize {
        match self {
            Self::Kiwi3(_) => 3,
            Self::DiffDrive(_) => 2,
        }
    }

    /// The run state, tagged by model.
    pub fn state(&self) -> AnyIntegratorState {
        match self {
            Self::Kiwi3(i) => AnyIntegratorState::Kiwi3(i.state()),
            Self::DiffDrive(i) => AnyIntegratorState::DiffDrive(i.state()),
        }
    }

    /// Resume from [`state`](Self::state); a state of the other model is refused, not coerced.
    pub fn restore(&mut self, s: AnyIntegratorState) -> Result<(), OdomError> {
        let got = match s {
            AnyIntegratorState::Kiwi3(_) => 3,
            AnyIntegratorState::DiffDrive(_) => 2,
        };
        let need = self.wheels();
        match (self, s) {
            (Self::Kiwi3(i), AnyIntegratorState::Kiwi3(s)) => i.restore(s),
            (Self::DiffDrive(i), AnyIntegratorState::DiffDrive(s)) => i.restore(s),
            _ => return Err(OdomError::ModelMismatch { need, got }),
        }
        Ok(())
    }

    /// Folds one reading in, taking the model's channels from the FRONT of `ticks` in the order
    /// the model documents. Surplus channels are IGNORED: a fixed-width payload wider than the
    /// model is the caller's shape.
    pub fn update(&mut self, ts_ns: u64, ticks: &[i32]) -> Result<WheelOdom, OdomError> {
        match self {
            Self::Kiwi3(i) => i.update(ts_ns, prefix(ticks)?),
            Self::DiffDrive(i) => i.update(ts_ns, prefix(ticks)?),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff_drive::{test_geometry, test_kinematics};
    use crate::{DiffDriveKinematics, Kiwi3Geometry};

    /// A real host-epoch instant, ns since the Unix epoch. Stamps from zero are REFUSED.
    const T0: u64 = 1_700_000_000_000_000_000;

    fn integrator() -> TickIntegrator {
        kiwi_integrator_with(CovParams::default())
    }

    /// A Kiwi-3 integrator with the covariance parameters supplied: the two gates below zero the
    /// terms they are not interrogating, so the one they ARE gets a closed-form assertion.
    fn kiwi_integrator_with(cov: CovParams) -> TickIntegrator {
        TickIntegrator::new(
            Kiwi3Kinematics::new(Kiwi3Geometry::lekiwi_reference()).expect("regular"),
            OdomConfig {
                cov,
                ..OdomConfig::default()
            },
        )
    }

    #[test]
    fn validate_passes_the_defaults_and_refuses_each_bad_value() {
        use crate::{GravityYawConfig, GyroFuseConfig};
        assert_eq!(CovParams::default().validate(), Ok(()));
        assert_eq!(OdomConfig::default().validate(), Ok(()));
        assert_eq!(GravityYawConfig::default().validate(), Ok(()));
        assert_eq!(GyroFuseConfig::default().validate(), Ok(()));

        let cov = |f: fn(&mut CovParams)| {
            let mut c = CovParams::default();
            f(&mut c);
            c
        };
        let odom = |f: fn(&mut OdomConfig)| {
            let mut c = OdomConfig::default();
            f(&mut c);
            c.validate()
        };
        let gravity = |f: fn(&mut GravityYawConfig)| {
            let mut c = GravityYawConfig::default();
            f(&mut c);
            c.validate()
        };
        let fuse = |f: fn(&mut GyroFuseConfig)| {
            let mut c = GyroFuseConfig::default();
            f(&mut c);
            c.validate()
        };
        let refused = [
            ("long_m2_per_m", cov(|c| c.long_m2_per_m = -1e-4).validate()),
            (
                "lat_m2_per_m",
                cov(|c| c.lat_m2_per_m = f64::NAN).validate(),
            ),
            (
                "yaw_rad2_per_m",
                cov(|c| c.yaw_rad2_per_m = f64::INFINITY).validate(),
            ),
            (
                "yaw_rad2_per_rad",
                cov(|c| c.yaw_rad2_per_rad = -1.0).validate(),
            ),
            ("ticks_per_rev", odom(|c| c.ticks_per_rev = 0)),
            ("lat_m2_per_m", odom(|c| c.cov.lat_m2_per_m = -1.0)),
            ("accel_tau_s", gravity(|c| c.accel_tau_s = 0.0)),
            ("accel_tau_s", gravity(|c| c.accel_tau_s = f64::NAN)),
            ("max_gap_ns", gravity(|c| c.max_gap_ns = 0)),
            ("max_rate_rad_s", fuse(|c| c.max_rate_rad_s = 0.0)),
            ("stale_ns", fuse(|c| c.stale_ns = 0)),
            ("max_skew_ns", fuse(|c| c.max_skew_ns = 0)),
            ("bias_tau_s", fuse(|c| c.bias_tau_s = 0.0)),
            ("bias_window_s", fuse(|c| c.bias_window_s = -5.0)),
            ("bias_max_rad_s", fuse(|c| c.bias_max_rad_s = -0.02)),
            (
                "bias_spread_rad_s",
                fuse(|c| c.bias_spread_rad_s = f64::NAN),
            ),
            ("max_rate_rad_s", fuse(|c| c.max_rate_rad_s = f64::INFINITY)),
            (
                "rate_noise_rad2_per_s",
                fuse(|c| c.rate_noise_rad2_per_s = -1e-6),
            ),
            ("bias_sd_rad_s", fuse(|c| c.bias_sd_rad_s = -1e-3)),
            ("yaw_rad2_per_rad", fuse(|c| c.cov.yaw_rad2_per_rad = -1.0)),
        ];
        for (field, got) in refused {
            let e = got.expect_err(field);
            assert!(e.starts_with(field), "{field}: {e}");
        }
        // Zero is a density and a limit the fuser can run with.
        assert_eq!(cov(|c| c.lat_m2_per_m = 0.0).validate(), Ok(()));
        assert_eq!(fuse(|c| c.bias_max_rad_s = 0.0), Ok(()));
    }

    #[test]
    fn first_reading_only_baselines() {
        let mut ti = integrator();
        let o = ti.update(T0 + 1_000, [100, -200, 300]).expect("baseline");
        assert_eq!(o.pose, Pose2::default());
        assert!(!o.moving);
        assert_eq!(o.twist, Twist2::default());
        assert_eq!(o.distance_m, 0.0);
    }

    #[test]
    fn repeated_stamp_is_refused_not_divided_by_zero() {
        let mut ti = integrator();
        ti.update(T0 + 1_000, [0; 3]).expect("baseline");
        let err = ti.update(T0 + 1_000, [10; 3]).expect_err("same stamp");
        assert!(matches!(err, OdomError::NonMonotonicStamp { .. }), "{err}");
    }

    /// Equal positive tick deltas = pure CCW rotation: position stays at the origin,
    /// theta = ticks * tick_rad * r / R.
    #[test]
    fn equal_tick_deltas_rotate_in_place() {
        let mut ti = integrator();
        ti.update(T0, [0; 3]).expect("baseline");
        let o = ti.update(T0 + 1_000_000_000, [1024; 3]).expect("step");
        assert!(o.moving);
        assert!(
            o.pose.x_m.abs() < 1e-15 && o.pose.y_m.abs() < 1e-15,
            "in place"
        );
        // 1024 ticks = pi/2 wheel rad; theta = (r/R) * pi/2 = 0.4 * pi/2.
        let want = 0.4 * std::f64::consts::FRAC_PI_2;
        assert!(
            (o.pose.theta_rad - want).abs() < 1e-12,
            "theta {}",
            o.pose.theta_rad
        );
        assert_eq!(o.distance_m, 0.0, "no path length in place");
    }

    /// Zero tick deltas: moving = false, pose frozen, covariance does not grow.
    #[test]
    fn stationary_reading_adds_no_motion_and_no_covariance() {
        let mut ti = integrator();
        ti.update(T0, [0; 3]).expect("baseline");
        ti.update(T0 + 1_000_000_000, [500, 1000, -500])
            .expect("move");
        // Through the SNAPSHOT, not the internal DMat3: this asserts what a consumer sees.
        let cov_after_move = ti.cov.transpose().to_cols_array_2d();
        let o = ti
            .update(T0 + 2_000_000_000, [500, 1000, -500])
            .expect("hold");
        assert!(!o.moving);
        assert_eq!(
            o.cov, cov_after_move,
            "stationary must not inflate covariance"
        );
        assert_eq!(o.twist, Twist2::default());
    }

    /// A dropped reading costs time resolution, never distance.
    #[test]
    fn dropped_reading_loses_no_distance() {
        let mut fine = integrator();
        fine.update(T0, [0; 3]).expect("baseline");
        fine.update(T0 + 500_000_000, [512, 1024, -512])
            .expect("half");
        let fine_end = fine
            .update(T0 + 1_000_000_000, [1024, 2048, -1024])
            .expect("full");
        let mut coarse = integrator();
        coarse.update(T0, [0; 3]).expect("baseline");
        let coarse_end = coarse
            .update(T0 + 1_000_000_000, [1024, 2048, -1024])
            .expect("full");
        assert!((fine_end.pose.x_m - coarse_end.pose.x_m).abs() < 1e-12);
        assert!((fine_end.pose.y_m - coarse_end.pose.y_m).abs() < 1e-12);
        assert!((fine_end.pose.theta_rad - coarse_end.pose.theta_rad).abs() < 1e-12);
    }

    const TPR: u32 = 4096;

    /// Wheel order is the model's `[left, right]`.
    fn diff_integrator() -> TickIntegrator<DiffDriveKinematics, 2> {
        diff_integrator_with(OdomConfig::default().moving_min_ticks)
    }

    fn diff_integrator_with(moving_min_ticks: u32) -> TickIntegrator<DiffDriveKinematics, 2> {
        TickIntegrator::new(
            test_kinematics(),
            OdomConfig {
                ticks_per_rev: TPR,
                moving_min_ticks,
                ..OdomConfig::default()
            },
        )
    }

    /// Equal deltas on both wheels: straight ahead by `2 pi r delta / ticks_per_rev`, no yaw,
    /// and no sideways component — the pose stays exactly on the x-axis.
    #[test]
    fn diff_drive_equal_deltas_drive_straight() {
        let mut ti = diff_integrator();
        ti.update(T0, [0; 2]).expect("baseline");
        let delta = 1000;
        let o = ti.update(T0 + 1_000_000_000, [delta; 2]).expect("step");
        let r = test_geometry().wheel_radius_m;
        let want = std::f64::consts::TAU * r * f64::from(delta) / f64::from(TPR);
        assert!(o.moving);
        assert!(
            (o.pose.x_m - want).abs() < 1e-12,
            "x {} want {want}",
            o.pose.x_m
        );
        assert_eq!(o.pose.y_m, 0.0, "diff drive cannot move sideways");
        assert_eq!(o.pose.theta_rad, 0.0, "equal wheels cannot turn");
        assert!((o.distance_m - want).abs() < 1e-12);
        assert_eq!(o.twist.vy, 0.0);
    }

    /// Opposite deltas spin in place counter-clockwise: the sign gate of the whole base.
    #[test]
    fn diff_drive_opposite_deltas_yaw_ccw_in_place() {
        let mut ti = diff_integrator();
        ti.update(T0, [0; 2]).expect("baseline");
        let (left, right) = (-500, 500);
        let o = ti.update(T0 + 1_000_000_000, [left, right]).expect("step");
        assert!(o.moving);
        assert!(
            o.pose.theta_rad > 0.0,
            "right faster must turn left (CCW): {}",
            o.pose.theta_rad
        );
        // theta = r * (dphi_r - dphi_l) / L with dphi = 2 pi delta / tpr.
        let g = test_geometry();
        let dphi = std::f64::consts::TAU * f64::from(right) / f64::from(TPR);
        let want = g.wheel_radius_m * 2.0 * dphi / g.track_width_m;
        assert!(
            (o.pose.theta_rad - want).abs() < 1e-12,
            "theta {} want {want}",
            o.pose.theta_rad
        );
        assert!(
            o.pose.x_m.abs() < 1e-15 && o.pose.y_m.abs() < 1e-15,
            "in place"
        );
        assert_eq!(o.distance_m, 0.0, "no path length in place");
    }

    /// PINS: one tick on one wheel does not read as motion at a threshold of 2, and the threshold
    /// is PER WHEEL rather than summed across them. The twist is not published raw either; why is
    /// written out once, on [`TickIntegrator::update`].
    #[test]
    fn one_tick_flicker_is_not_moving_but_two_ticks_are() {
        let mut ti = diff_integrator_with(2);
        ti.update(T0, [0; 2]).expect("baseline");
        // 60 Hz interval, right wheel +1, left unchanged.
        let o = ti.update(T0 + 16_666_667, [0, 1]).expect("flicker");
        assert!(!o.moving, "a one-tick flicker must not blink `moving`");
        assert_eq!(o.twist.vx, 0.0, "the flicker must not reach the twist");
        // Back down by one: still a flicker, in the other direction, still nothing on the wire.
        let o = ti.update(T0 + 33_333_334, [0, 0]).expect("flicker back");
        assert!(!o.moving);
        assert_eq!(o.twist.vx, 0.0);
        // Two ticks on the left alone: motion.
        let o = ti.update(T0 + 50_000_001, [-2, 0]).expect("move");
        assert!(o.moving, "two ticks on any one wheel is motion");
        // One tick on EACH wheel is still not: the threshold is per wheel, not summed.
        let o = ti.update(T0 + 66_666_668, [-1, 1]).expect("both flicker");
        assert!(!o.moving, "per-wheel threshold, not a sum across wheels");
    }

    /// PINS: **encoder dither reaches neither the twist nor the pose, the distance or the
    /// covariance** — a robot parked overnight must not inflate its own uncertainty out of its last
    /// bit. Why the threshold exists is on [`TickIntegrator::update`].
    ///
    /// The shape matters as much as the assertion: `+1, 0, +1, 0` is what a value rattling between
    /// two adjacent counts looks like, and under the split baseline every `0` read resets the stamp
    /// — which is what stops a long park from diluting the next real velocity.
    #[test]
    fn alternating_one_tick_dither_reports_no_motion_at_all() {
        let mut ti = diff_integrator_with(2);
        ti.update(T0, [0; 2]).expect("baseline");
        let dt = 10_000_000u64;
        // +1, back to 0, +1, back to 0 — a value rattling between two adjacent counts.
        for (i, ticks) in [[1, 0], [0, 0], [1, 0], [0, 0], [1, 0]].iter().enumerate() {
            let o = ti
                .update(T0 + dt * (i as u64 + 1), *ticks)
                .expect("dither read");
            assert!(!o.moving, "step {i}: one count is not motion");
            assert_eq!(o.twist.wz, 0.0, "step {i}: dither reached the yaw rate");
            assert_eq!(
                o.twist.vx, 0.0,
                "step {i}: dither reached the forward speed"
            );
        }
        // ...and nothing accumulated: not the pose, not the distance, not the covariance. A robot
        // parked overnight must not inflate its own uncertainty out of its last bit.
        let o = ti.update(T0 + dt * 6, [0, 0]).expect("still parked");
        assert_eq!(o.pose.theta_rad, 0.0, "dither turned the robot");
        assert_eq!(o.pose.x_m, 0.0, "dither moved the robot");
        assert_eq!(o.distance_m, 0.0, "dither travelled");
    }

    /// PINS: **a deadband must not become a blind spot.** A PARTIAL delta holds both halves of the
    /// baseline, so a genuine creep of one count per read accumulates, registers on the read that
    /// reaches the threshold, and reports the rate over the ACCUMULATED window rather than two
    /// counts in one period. Advancing the ticks instead would re-zero the delta every read and
    /// this motion would be invisible forever; see [`TickIntegrator::update`] for the rule and for
    /// the duty cycle it leaves behind.
    #[test]
    fn a_creep_of_one_tick_per_read_is_delayed_but_never_lost() {
        let mut ti = diff_integrator_with(2);
        ti.update(T0, [0; 2]).expect("baseline");
        let dt = 10_000_000u64;
        // One count per read, always forward — a real crawl, not dither.
        let first = ti.update(T0 + dt, [1, 1]).expect("one count");
        assert!(!first.moving, "one count is below the threshold");
        let second = ti.update(T0 + 2 * dt, [2, 2]).expect("two counts");
        assert!(second.moving, "the creep must register on the second read");
        assert!(
            second.twist.vx > 0.0,
            "the accumulated motion was lost, not delayed: vx = {}",
            second.twist.vx
        );
        // The velocity is over the ACCUMULATED window, so it reports the true crawl rate rather
        // than two counts in one period.
        let expected = 2.0 / crate::ticks_per_rad(TPR) * test_geometry().wheel_radius_m
            / (2.0 * dt as f64 * 1e-9);
        assert!(
            (second.twist.vx - expected).abs() < 1e-9,
            "vx {} is not the rate over the held window {expected}",
            second.twist.vx
        );
    }

    /// A 100 Hz wheel reading period, in nanoseconds.
    const CYCLE_NS: u64 = 10_000_000;

    /// One count per read at 100 Hz, in m/s: 7.67e-5 m/tick, so ~7.7 mm/s. The top of the band the
    /// duty cycle below affects, and the unit both tests here are stated in.
    fn one_count_rate() -> f64 {
        1.0 / crate::ticks_per_rad(TPR) * test_geometry().wheel_radius_m / (CYCLE_NS as f64 * 1e-9)
    }

    /// A zero delta advances the stamp baseline, so a parked robot does not accumulate a `dt` as
    /// long as it stood there and divide the next real reading by it. Parked 60 s at zero tick
    /// delta (`moving_min_ticks` 2, 100 Hz), then one read carrying 100 ticks/wheel over ONE 10 ms
    /// period must read the one-period 0.767 m/s. The pose would be right either way
    /// (`body_displacement(dt)` cancels dt), so the assertion is on the twist, which is what
    /// reaches `nav_msgs/Odometry.twist` and any fusion behind it.
    #[test]
    fn a_park_then_move_reports_the_true_rate_and_not_a_diluted_one() {
        let mut ti = diff_integrator_with(2);
        ti.update(T0, [0; 2]).expect("baseline");
        // 60 s of EXACTLY zero delta: 6,000 reads, each of which has to carry the stamp baseline
        // forward, because nothing is accumulating for it to be a window over.
        let parked = 60_000_000_000u64 / CYCLE_NS;
        for i in 1..=parked {
            let o = ti.update(T0 + i * CYCLE_NS, [0; 2]).expect("parked read");
            assert!(!o.moving, "read {i}: a zero delta is never motion");
        }
        let moved = ti
            .update(T0 + (parked + 1) * CYCLE_NS, [100; 2])
            .expect("one real period of motion");
        assert!(moved.moving);
        let want = 100.0 * one_count_rate();
        assert!(
            (want - 0.767).abs() < 1e-3,
            "the fixture must reproduce the 0.767 m/s case, got {want}"
        );
        assert!(
            (moved.twist.vx - want).abs() < 1e-9,
            "vx {} is not the ONE-PERIOD rate {want}: the parked stamps diluted it",
            moved.twist.vx
        );
    }

    /// The limitation the split baseline has, pinned. A genuine crawl of exactly one count per read publishes as a ~50% DUTY CYCLE:
    /// correct amplitude on the reads that cross the threshold, zero on the reads between, so the
    /// TIME AVERAGE is half the truth. The affected band is 0 to ~7.7 mm/s at
    /// `moving_min_ticks: 2` and 100 readings a second.
    ///
    /// Kept on purpose: see [`TickIntegrator::update`] for why it beats both the dilution and the
    /// impulse train. The POSE is exact throughout, which is asserted here too,
    /// because "the twist is halved" and "the robot loses distance" are very different bugs and
    /// only one of them is present.
    #[test]
    fn a_one_count_per_read_crawl_publishes_as_a_duty_cycle() {
        let mut ti = diff_integrator_with(2);
        ti.update(T0, [0; 2]).expect("baseline");
        let rate = one_count_rate();
        assert!(
            (rate - 0.00767).abs() < 1e-4,
            "one count per read at 100 Hz is ~7.7 mm/s, got {rate}"
        );

        let mut published = 0usize;
        let mut sum = 0.0;
        for i in 1..=10i32 {
            let o = ti
                .update(T0 + (i as u64) * CYCLE_NS, [i; 2])
                .expect("crawl read");
            sum += o.twist.vx;
            if o.moving {
                published += 1;
                assert!(
                    (o.twist.vx - rate).abs() < 1e-12,
                    "read {i}: vx {} is not the true crawl rate {rate} — the AMPLITUDE must be \
                     right on the reads that publish",
                    o.twist.vx
                );
            } else {
                assert_eq!(o.twist.vx, 0.0, "read {i}: a held read publishes zero");
            }
        }
        assert_eq!(
            published, 5,
            "one in two reads crosses the threshold: a duty cycle, not an impulse train and not \
             silence"
        );
        assert!(
            (sum / 10.0 - rate / 2.0).abs() < 1e-12,
            "mean vx {} is not half the true rate {rate}",
            sum / 10.0
        );
        // The POSE is exact: every count of travel arrives, just on half the samples.
        let ten = 10.0 / crate::ticks_per_rad(TPR) * test_geometry().wheel_radius_m;
        assert!(
            (ti.pose.x_m - ten).abs() < 1e-12,
            "the crawl lost distance: x {} want {ten}",
            ti.pose.x_m
        );
    }

    #[test]
    fn moving_min_ticks_is_config_and_zero_means_one() {
        for (min, one_tick_moves) in [(1u32, true), (0, true), (3, false)] {
            let mut ti = diff_integrator_with(min);
            ti.update(T0, [0; 2]).expect("baseline");
            let o = ti.update(T0 + 16_666_667, [1, 0]).expect("one tick");
            assert_eq!(o.moving, one_tick_moves, "moving_min_ticks = {min}");
            // A zero delta is never motion, whatever the threshold.
            let o = ti.update(T0 + 33_333_334, [1, 0]).expect("hold");
            assert!(!o.moving, "moving_min_ticks = {min}: zero delta");
        }
    }

    /// What the epoch floor exists for: ticks stamped with monotonic process UPTIME would sit
    /// decades away from epoch-stamped sources. The floor is checked on the FIRST reading too,
    /// because that is the one that sets the baseline.
    #[test]
    fn an_uptime_stamp_is_refused_on_the_very_first_reading() {
        let mut ti = diff_integrator();
        // What any clock counting from zero hands you a few seconds into a run.
        let err = ti
            .update(3_000_000_000, [0; 2])
            .expect_err("uptime, not epoch");
        assert!(
            matches!(err, OdomError::NotEpochStamped { got_ns, .. } if got_ns == 3_000_000_000),
            "{err}"
        );
        // Refused, not merely reported: no baseline was taken, so a correctly stamped reading
        // afterwards still starts clean rather than differencing against uptime.
        let o = ti.update(T0, [0; 2]).expect("epoch stamp");
        assert_eq!((o.pose.x_m, o.pose.y_m, o.pose.theta_rad), (0.0, 0.0, 0.0));
        assert!(ti.update(T0 + 1_000_000_000, [1000; 2]).is_ok());
    }

    /// Stamp discipline is model-independent: same error on the 2-wheel path.
    #[test]
    fn diff_drive_repeated_stamp_is_refused() {
        let mut ti = diff_integrator();
        ti.update(T0 + 1_000, [0; 2]).expect("baseline");
        let err = ti.update(T0 + 1_000, [10; 2]).expect_err("same stamp");
        assert!(matches!(err, OdomError::NonMonotonicStamp { .. }), "{err}");
        let err = ti.update(T0 + 999, [10; 2]).expect_err("reversed stamp");
        assert!(
            matches!(
                err,
                OdomError::NonMonotonicStamp {
                    last_ns,
                    got_ns
                } if last_ns == T0 + 1_000 && got_ns == T0 + 999
            ),
            "{err}"
        );
    }

    // `stationary_reading_adds_no_motion_and_no_covariance` runs at `ds == 0` and `dtheta == 0`,
    // where Q is zero and BOTH G and F drop out of `P = F P F^T + G Q G^T` entirely. The two
    // gates below are what keep either from being transposed, negated or deleted unnoticed.

    /// LAYOUT GATE for the `DMat3::from_rotation_z` in `propagate_cov`, the one matrix here that
    /// does NOT go through `mat3_from_rows`.
    ///
    /// Q is ANISOTROPIC and the heading is 45 degrees, where the rotated covariance's OFF-DIAGONAL
    /// is `(long - lat)/2 * ds`, i.e. NEGATIVE: transposing G flips that sign, deleting G makes it
    /// zero, and the DIAGONAL is the same under all three. The yaw terms are zeroed so P is still
    /// zero when the forward step begins, or the test would pass on F alone while G is wrong.
    #[test]
    fn body_frame_noise_is_rotated_into_the_world_at_a_non_zero_heading() {
        let cov = CovParams {
            yaw_rad2_per_m: 0.0,
            yaw_rad2_per_rad: 0.0,
            ..CovParams::default()
        };
        let mut ti = kiwi_integrator_with(cov);
        ti.update(T0, [0; 3]).expect("baseline");

        // Equal tick deltas turn in place. 1280 of 4096 ticks is (r/R) * 2pi * 1280/4096 = pi/4.
        let turned = ti
            .update(T0 + 1_000_000_000, [1280; 3])
            .expect("turn in place to 45 degrees");
        assert!(
            (turned.pose.theta_rad - std::f64::consts::FRAC_PI_4).abs() < 1e-12,
            "the fixture must reach 45 degrees, got {}",
            turned.pose.theta_rad
        );
        assert!(
            turned.cov.iter().flatten().all(|v| v.abs() < 1e-18),
            "with the yaw terms zeroed an in-place turn must leave P at zero: {:?}",
            turned.cov
        );

        // One second of PURE FORWARD motion at that heading: tick deltas proportional to
        // [-sin(phi_i)] = [-0.5, 1, -0.5].
        let o = ti
            .update(T0 + 2_000_000_000, [1280 - 500, 1280 + 1000, 1280 - 500])
            .expect("drive forward at 45 degrees");

        // vx = omega_middle * r, and dt is 1 s, so the step length is that in metres.
        let ds =
            1000.0 / crate::ticks_per_rad(TPR) * Kiwi3Geometry::lekiwi_reference().wheel_radius_m;
        assert!(
            (o.distance_m - ds).abs() < 1e-12,
            "step length {} want {ds}",
            o.distance_m
        );

        let want_off = (cov.long_m2_per_m - cov.lat_m2_per_m) * 0.5 * ds;
        assert!(
            want_off < 0.0,
            "the fixture must stay anisotropic or this gate proves nothing"
        );
        assert!(
            (o.cov[0][1] - want_off).abs() < 1e-14,
            "world xy covariance {} want {want_off}: G is transposed, negated or missing",
            o.cov[0][1]
        );
        assert_eq!(o.cov[0][1], o.cov[1][0], "P must stay symmetric");

        let want_diag = (cov.long_m2_per_m + cov.lat_m2_per_m) * 0.5 * ds;
        for (name, got) in [("xx", o.cov[0][0]), ("yy", o.cov[1][1])] {
            assert!(
                (got - want_diag).abs() < 1e-14,
                "world {name} covariance {got} want {want_diag}"
            );
        }
    }

    /// LAYOUT GATE for the Jacobian F in `propagate_cov`. Its third COLUMN is
    /// `[-(s dx + c dy), c dx - s dy, 1]`, so driving `d` metres with heading variance `p` must
    /// grow the PERPENDICULAR position variance by `d^2 p` and leave along-track alone.
    /// Transposed, `F P F^T` collapses to `diag(0, 0, p)` and the cross-track term vanishes
    /// silently — still symmetric, still positive semi-definite, still growing.
    ///
    /// The position noise densities are zeroed so only the Jacobian can put variance into y.
    #[test]
    fn heading_variance_inflates_cross_track_position_variance() {
        const YAW_PER_M: f64 = 1.0;
        let mut ti = kiwi_integrator_with(CovParams {
            long_m2_per_m: 0.0,
            lat_m2_per_m: 0.0,
            yaw_rad2_per_m: YAW_PER_M,
            yaw_rad2_per_rad: 0.0,
        });
        ti.update(T0, [0; 3]).expect("baseline");

        // Two identical seconds of pure forward motion; the heading never leaves zero, so the
        // world axes stay aligned with along-track (x) and cross-track (y).
        let first = ti
            .update(T0 + 1_000_000_000, [-500, 1000, -500])
            .expect("first step");
        assert!(
            first.pose.theta_rad.abs() < 1e-15,
            "the fixture must drive straight, got {}",
            first.pose.theta_rad
        );
        assert!(
            first.cov[1][1] < 1e-18,
            "no heading variance existed yet to propagate: {}",
            first.cov[1][1]
        );

        let d = first.distance_m;
        let p = YAW_PER_M * d; // the heading variance the first step accumulated
        let second = ti
            .update(T0 + 2_000_000_000, [-1000, 2000, -1000])
            .expect("second step");

        assert!(
            (second.cov[1][1] - p * d * d).abs() < 1e-14,
            "cross-track variance {} want d^2 * p = {}: F is transposed",
            second.cov[1][1],
            p * d * d
        );
        assert!(
            second.cov[0][0] < 1e-18,
            "heading variance alone must not grow ALONG-track variance: {}",
            second.cov[0][0]
        );
        assert!(
            (second.cov[2][2] - 2.0 * p).abs() < 1e-14,
            "heading variance {} want 2 * {p}",
            second.cov[2][2]
        );
    }

    /// [`OdomError::TooFewChannels`] is reachable only through this type.
    #[test]
    fn any_integrator_reports_its_channel_count_and_refuses_a_short_reading() {
        let kiwi =
            Model::Kiwi3(Kiwi3Kinematics::new(Kiwi3Geometry::lekiwi_reference()).expect("regular"));
        assert_eq!(AnyIntegrator::new(kiwi, OdomConfig::default()).wheels(), 3);

        let mut any =
            AnyIntegrator::new(Model::DiffDrive(test_kinematics()), OdomConfig::default());
        assert_eq!(any.wheels(), 2);

        let err = any
            .update(T0, &[0])
            .expect_err("one channel for a two-wheel base");
        assert!(
            matches!(err, OdomError::TooFewChannels { need: 2, got: 1 }),
            "{err}"
        );
    }

    /// A fixed-width payload wider than the base must not leak its spare channels into the pose.
    #[test]
    fn any_integrator_ignores_channels_past_the_model() {
        let mut any =
            AnyIntegrator::new(Model::DiffDrive(test_kinematics()), OdomConfig::default());
        any.update(T0, &[0, 0, 12_345]).expect("baseline");
        // The third channel swings wildly and must not move the base off the x-axis.
        let o = any
            .update(T0 + 1_000_000_000, &[1024, 1024, -9_999])
            .expect("step");
        let want = std::f64::consts::TAU * test_geometry().wheel_radius_m * 1024.0 / f64::from(TPR);
        assert!(
            (o.pose.x_m - want).abs() < 1e-12,
            "x {} want {want}",
            o.pose.x_m
        );
        assert_eq!(o.pose.y_m, 0.0);
        assert_eq!(
            o.pose.theta_rad, 0.0,
            "a surplus channel must not turn the base"
        );
    }

    /// The [0, 1, 5] row/column pattern and the 1e6 on the unobserved DOFs. The input is
    /// ASYMMETRIC so a transposed mapping fails.
    #[test]
    fn planar_covariance_expands_to_the_ros_six_by_six() {
        let cov = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let out = planar_covariance_6x6(&cov);
        for (i, row) in [0usize, 1, 5].into_iter().enumerate() {
            for (j, col) in [0usize, 1, 5].into_iter().enumerate() {
                assert_eq!(out[row * 6 + col], cov[i * 3 + j], "({row}, {col})");
            }
        }
        for k in [2usize, 3, 4] {
            assert_eq!(
                out[k * 6 + k],
                1e6,
                "DOF {k} must read as unknown, not as known-zero"
            );
        }
        assert_eq!(out[1], 2.0, "row-major: a transposed mapping puts 4.0 here");
        // Every other cell stays zero.
        let touched = |i: usize| {
            let (r, c) = (i / 6, i % 6);
            ([0, 1, 5].contains(&r) && [0, 1, 5].contains(&c)) || (r == c && [2, 3, 4].contains(&r))
        };
        for (i, v) in out.iter().enumerate() {
            if !touched(i) {
                assert_eq!(*v, 0.0, "cell {i} must be untouched");
            }
        }
    }

    /// A restored integrator differences its next reading against the frozen baseline. Without
    /// `restore` the fresh one only baselines that reading and stays at the origin.
    #[test]
    fn a_restored_integrator_continues_where_the_frozen_one_stood() {
        let mut a = integrator();
        a.update(T0, [0, 0, 0]).expect("baseline");
        a.update(T0 + 1_000_000_000, [400, -300, 100])
            .expect("step");
        let mut b = integrator();
        b.restore(a.state());
        let next = [900, -500, 350];
        let wa = a.update(T0 + 2_000_000_000, next).expect("a");
        let wb = b.update(T0 + 2_000_000_000, next).expect("b");
        assert!(
            wb.moving,
            "the restored baseline makes this a step, not a baseline"
        );
        assert_eq!(wb.pose, wa.pose);
        assert_eq!(wb.cov, wa.cov, "row-major out, row-major in");
        assert_eq!(wb.distance_m, wa.distance_m);
    }

    /// A two-wheel state into a three-wheel integrator is refused rather than reinterpreted.
    #[test]
    fn a_state_of_the_other_model_is_refused() {
        let diff = AnyIntegrator::new(Model::DiffDrive(test_kinematics()), OdomConfig::default());
        let kin = Kiwi3Kinematics::new(Kiwi3Geometry::lekiwi_reference()).expect("regular");
        let mut kiwi = AnyIntegrator::new(Model::Kiwi3(kin), OdomConfig::default());
        let err = kiwi.restore(diff.state()).expect_err("model mismatch");
        assert!(
            matches!(err, OdomError::ModelMismatch { need: 3, got: 2 }),
            "{err}"
        );
    }

    /// Whole trajectories through the Kiwi-3 integrator and its covariance: the single-step tests
    /// above stay green on a drift that only accumulates over hundreds of steps.
    mod trajectories {
        use super::*;
        use crate::wrap_pi;
        use std::f64::consts::{FRAC_PI_2, PI, TAU};

        const TICKS_PER_REV: u32 = 4096; // a 12-bit encoder
        const RATE_HZ: f64 = 30.0; // lerobot observation rate

        fn kin() -> Kiwi3Kinematics {
            Kiwi3Kinematics::new(Kiwi3Geometry::lekiwi_reference()).expect("regular")
        }

        /// Piecewise-constant twists as a 30 Hz stream of ROUNDED cumulative ticks, so the
        /// stream carries real encoder quantisation; the bounds below are computed from it.
        #[derive(Clone)]
        struct Path {
            segments: Vec<(Twist2, f64)>,
        }

        impl Path {
            fn straight() -> Self {
                Self {
                    segments: vec![(Twist2::new(0.2, 0.0, 0.0), 10.0)],
                }
            }

            fn turn_in_place() -> Self {
                Self {
                    segments: vec![(Twist2::new(0.0, 0.0, 0.5), 4.0 * PI)],
                }
            }

            fn quarter_arc() -> Self {
                Self {
                    segments: vec![(Twist2::new(0.2, 0.0, 0.2), 2.5 * PI)],
                }
            }

            /// All three with 1 s pauses between them; analytic endpoint (3, 1, pi/2).
            fn standard() -> Self {
                let pause = (Twist2::default(), 1.0);
                let mut segments = Self::straight().segments;
                segments.push(pause);
                segments.extend(Self::turn_in_place().segments);
                segments.push(pause);
                segments.extend(Self::quarter_arc().segments);
                Self { segments }
            }

            /// Exact per-segment SE(2) exp: one step per segment is exact for a constant twist.
            fn analytic_endpoint(&self) -> Pose2 {
                self.segments
                    .iter()
                    .fold(Pose2::default(), |p, (t, d)| p.stepped(*t, *d))
            }

            fn total_s(&self) -> f64 {
                self.segments.iter().map(|(_, d)| d).sum()
            }

            fn path_length_m(&self) -> f64 {
                self.segments
                    .iter()
                    .map(|(t, d)| t.vx.hypot(t.vy) * d)
                    .sum()
            }

            fn total_turn_rad(&self) -> f64 {
                self.segments.iter().map(|(t, d)| t.wz.abs() * d).sum()
            }

            /// Heading bound from tick quantisation: theta is linear in cumulative ticks.
            fn heading_error_bound(&self) -> f64 {
                let g = *kin().geometry();
                let tick_rad = TAU / f64::from(TICKS_PER_REV);
                4.0 * (g.wheel_radius_m / g.base_radius_m) * tick_rad / 2.0
            }

            /// Position bound: <= 0.5 tick per wheel per reading deflects the path by L times the
            /// heading bound, and the FK term telescopes except where rotation breaks it.
            fn endpoint_tolerance(&self) -> f64 {
                let g = *kin().geometry();
                let tick_rad = TAU / f64::from(TICKS_PER_REV);
                let lin = g.wheel_radius_m * tick_rad * (2.0 + self.total_turn_rad());
                4.0 * (self.path_length_m() * self.heading_error_bound() / 4.0 + lin)
            }

            fn reading_at(&self, t: f64) -> (u64, [i32; 3]) {
                let k = kin();
                let mut acc = [0.0; 3];
                let mut seg_start = 0.0;
                for (twist, dur) in &self.segments {
                    let dt = (t - seg_start).clamp(0.0, *dur);
                    for (a, w) in acc.iter_mut().zip(k.wheel_speeds(*twist)) {
                        *a += w * dt;
                    }
                    seg_start += dur;
                }
                let n = f64::from(TICKS_PER_REV);
                (
                    (t * 1e9).round() as u64,
                    acc.map(|a| (a / TAU * n).round() as i32),
                )
            }

            /// Every reading on the 30 Hz grid, landing exactly on the trajectory end.
            fn readings(&self) -> Vec<(u64, [i32; 3])> {
                let total = self.total_s();
                let mut out: Vec<(u64, [i32; 3])> = Vec::new();
                for i in 0.. {
                    let t = (f64::from(i) / RATE_HZ).min(total);
                    let r = self.reading_at(t);
                    if out.last().map(|l| l.0) != Some(r.0) {
                        out.push(r);
                    }
                    if t >= total {
                        break;
                    }
                }
                out
            }
        }

        /// Runs a path through the integrator; returns every odom sample.
        fn run(path: &Path) -> Vec<WheelOdom> {
            let mut ti = TickIntegrator::new(kin(), OdomConfig::default());
            path.readings()
                .into_iter()
                .map(|(ts, ticks)| ti.update(T0 + ts, ticks).expect("monotone stamps"))
                .collect()
        }

        fn assert_endpoint(path: &Path, got: Pose2) {
            let want = path.analytic_endpoint();
            let tol = path.endpoint_tolerance();
            let err = (got.x_m - want.x_m).hypot(got.y_m - want.y_m);
            assert!(
                err <= tol,
                "endpoint off by {err} m > quantisation bound {tol} (got {got:?}, want {want:?})"
            );
            let herr = wrap_pi(got.theta_rad - want.theta_rad).abs();
            let htol = path.heading_error_bound();
            assert!(herr <= htol, "heading off by {herr} rad > bound {htol}");
        }

        /// Straight line: 2 m endpoint, within the computed tick-quantisation bound (~3e-3 m,
        /// exact integration alone is ~1e-9).
        #[test]
        fn integrated_straight_line_hits_two_metres() {
            let path = Path::straight();
            let end = run(&path).last().expect("samples").pose;
            assert_endpoint(&path, end);
        }

        /// Full in-place turn: back to heading 0 (mod 2pi), position pinned near the origin.
        #[test]
        fn integrated_turn_returns_to_zero_heading() {
            let path = Path::turn_in_place();
            let end = run(&path).last().expect("samples").pose;
            assert_endpoint(&path, end);
        }

        /// Quarter arc: (1, 1, pi/2) and chord sqrt(2), within the quantisation bound.
        #[test]
        fn integrated_quarter_arc_hits_one_one_and_its_chord() {
            let path = Path::quarter_arc();
            let end = run(&path).last().expect("samples").pose;
            assert_endpoint(&path, end);
            let chord = end.x_m.hypot(end.y_m);
            assert!(
                (chord - 2f64.sqrt()).abs() <= path.endpoint_tolerance(),
                "chord {chord}"
            );
        }

        /// The combined trajectory composes to (3, 1, pi/2); the pauses read as moving = false.
        #[test]
        fn standard_trajectory_composes_and_flags_pauses() {
            let path = Path::standard();
            let want = path.analytic_endpoint();
            assert!((want.x_m - 3.0).abs() < 1e-9 && (want.y_m - 1.0).abs() < 1e-9);
            assert!((want.theta_rad - FRAC_PI_2).abs() < 1e-9);
            let samples = run(&path);
            assert_endpoint(&path, samples.last().expect("samples").pose);
            let paused = samples.iter().filter(|o| !o.moving).count();
            let moving = samples.iter().filter(|o| o.moving).count();
            // Two 1 s pauses at 30 Hz: ~60 stationary readings (first reading also baselines).
            assert!(
                paused >= 50,
                "expected the pauses to show: {paused} stationary"
            );
            assert!(moving > 500, "the motion segments: {moving} moving");
        }

        /// Covariance discipline on the straight line: longitudinal variance grows linearly with
        /// distance and matches its configured density; lateral stays well above longitudinal
        /// (freewheeling rollers); heading variance matches its density.
        #[test]
        fn covariance_is_anisotropic_and_distance_proportional() {
            let cfg = OdomConfig::default();
            let samples = run(&Path::straight());
            let end = samples.last().expect("samples");
            let mid = samples
                .iter()
                .find(|o| o.distance_m >= end.distance_m / 2.0)
                .expect("passes half distance");
            // Along +x with theta ~ 0: longitudinal = xx. Linear in distance:
            let xx = end.cov[0][0];
            assert!(
                (xx - cfg.cov.long_m2_per_m * end.distance_m).abs() < 0.01 * xx,
                "xx {xx} vs density * {} m",
                end.distance_m
            );
            assert!(
                (mid.cov[0][0] - xx / 2.0).abs() < 0.05 * xx,
                "half the distance, half the variance"
            );
            // Anisotropy: lateral >= its own density * L, and >= the configured ratio over xx.
            let yy = end.cov[1][1];
            assert!(
                yy >= cfg.cov.lat_m2_per_m * end.distance_m * 0.99,
                "yy {yy}"
            );
            assert!(yy / xx >= cfg.cov.lat_m2_per_m / cfg.cov.long_m2_per_m * 0.99);
            // Yaw: base density * distance, plus the yaw_rad2_per_rad term fed by the tick
            // quantisation's dtheta wiggle — bounded at one tick per wheel per step.
            let tt = end.cov[2][2];
            let base = cfg.cov.yaw_rad2_per_m * end.distance_m;
            let g = *kin().geometry();
            let tick_rad = TAU / f64::from(TICKS_PER_REV);
            let wiggle_max = cfg.cov.yaw_rad2_per_rad
                * samples.len() as f64
                * (g.wheel_radius_m / g.base_radius_m)
                * tick_rad;
            assert!(
                tt >= 0.99 * base && tt <= base + wiggle_max,
                "tt {tt} outside [{}, {}]",
                0.99 * base,
                base + wiggle_max
            );
            // Symmetric by construction.
            assert_eq!(end.cov[0][1], end.cov[1][0]);
            assert_eq!(end.cov[0][2], end.cov[2][0]);
        }
    }
}
