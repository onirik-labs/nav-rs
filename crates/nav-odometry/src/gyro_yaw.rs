//! Gyro-aided heading for wheel odometry. [`GravityYaw`] integrates an IMU's rate about gravity
//! into a cumulative angle where the IMU is; [`GyroYawFuser`] takes the HEADING of a wheel odometry
//! stream from consecutive cumulative angles and keeps the wheels' arc length.
//!
//! Why: wheels over-read yaw in a turn by stick-slip, while a gyro integrated about gravity
//! drifts only by its residual bias.
//!
//! The gyro may arrive late and at a lower rate than the wheel ticks, so past the newest gyro
//! sample the heading is bridged by the last gyro rate (the wheels' yaw right after a re-seed, or
//! in fallback); each gyro sample then replaces that bridge with its own increment. The correction is bounded by the rate CHANGE over one sample's latency.

use std::collections::VecDeque;

use glam::{DMat3, DVec3};

use crate::odom::{CovParams, WheelOdom};
use crate::{Pose2, Twist2, wrap_pi};

/// [`GravityYaw`]'s settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GravityYawConfig {
    /// Time constant of the accel low-pass that estimates gravity, seconds.
    pub accel_tau_s: f64,
    /// A gap between consecutive samples longer than this is not integrated across: it starts a
    /// new [`GravityYaw::segment`], nanoseconds.
    pub max_gap_ns: u64,
}

impl Default for GravityYawConfig {
    fn default() -> Self {
        Self {
            accel_tau_s: 1.0,
            max_gap_ns: 50_000_000,
        }
    }
}

impl GravityYawConfig {
    /// Refuse settings the low-pass cannot run.
    pub fn validate(&self) -> Result<(), String> {
        let v = self.accel_tau_s;
        if !(v.is_finite() && v > 0.0) {
            return Err(format!("accel_tau_s {v} must be finite and > 0"));
        }
        // A zero gap would start a new segment at every sample and never integrate.
        if self.max_gap_ns == 0 {
            return Err("max_gap_ns must be >= 1".into());
        }
        Ok(())
    }
}

/// The cumulative rotation of an IMU about gravity, radians, CCW about UP positive.
///
/// Up is the low-passed accel direction (specific force points up at rest), so the chip's mounting
/// never enters; a tilting link costs only the low-pass lag. The angle is raw: bias is the
/// consumer's, which sees when the base is still and this side does not.
///
/// # Example
///
/// ```
/// use nav_odometry::{GravityYaw, GravityYawConfig};
///
/// let mut g = GravityYaw::new(GravityYawConfig::default());
/// let t0 = 1_700_000_000_000_000_000_u64;
/// // Chip z up, spinning CCW at 0.5 rad/s for one second at 200 Hz.
/// for i in 0..=200 {
///     g.push(t0 + i * 5_000_000, [0.0, 0.0, 0.5], [0.0, 0.0, 9.81]);
/// }
/// assert!((g.cumulative_rad() - 0.5).abs() < 1e-9);
/// ```
#[derive(Clone, Debug)]
pub struct GravityYaw {
    cfg: GravityYawConfig,
    up: Option<DVec3>,
    last_ns: Option<u64>,
    cumulative_rad: f64,
    segment: u32,
}

impl GravityYaw {
    /// No sample yet, segment 0. `cfg` is not checked: see [`GravityYawConfig::validate`].
    pub fn new(cfg: GravityYawConfig) -> Self {
        Self {
            cfg,
            up: None,
            last_ns: None,
            cumulative_rad: 0.0,
            segment: 0,
        }
    }

    /// Folds one sample (rad/s, m/s^2, chip axes); returns whether it was integrated. The first
    /// sample of a segment only baselines; an older or repeated stamp is ignored.
    pub fn push(&mut self, ts_ns: u64, gyro_rad_s: [f64; 3], accel_mps2: [f64; 3]) -> bool {
        let w = DVec3::from_array(gyro_rad_s);
        let a = DVec3::from_array(accel_mps2);
        if !w.is_finite() || !a.is_finite() || a.length() < 1e-3 {
            self.break_continuity();
            return false;
        }
        let a_hat = a.normalize();
        let Some(last) = self.last_ns else {
            self.up.get_or_insert(a_hat);
            self.last_ns = Some(ts_ns);
            return false;
        };
        if ts_ns <= last {
            return false;
        }
        let dt_ns = ts_ns - last;
        self.last_ns = Some(ts_ns);
        if dt_ns > self.cfg.max_gap_ns {
            self.segment = self.segment.wrapping_add(1);
            return false;
        }
        let dt = dt_ns as f64 * 1e-9;
        let alpha = 1.0 - (-dt / self.cfg.accel_tau_s).exp();
        let prev = self.up.unwrap_or(a_hat);
        let up = (prev + alpha * (a_hat - prev))
            .try_normalize()
            .unwrap_or(a_hat);
        self.up = Some(up);
        self.cumulative_rad += w.dot(up) * dt;
        true
    }

    /// The next sample baselines a new segment: a hole the caller knows of (dropped samples).
    pub fn break_continuity(&mut self) {
        if self.last_ns.take().is_some() {
            self.segment = self.segment.wrapping_add(1);
        }
    }

    /// Radians since construction, unwrapped.
    pub fn cumulative_rad(&self) -> f64 {
        self.cumulative_rad
    }

    /// Bumped on every gap; differencing [`Self::cumulative_rad`] across two segments is wrong.
    pub fn segment(&self) -> u32 {
        self.segment
    }

    /// Stamp of the newest integrated or baselining sample.
    pub fn last_ns(&self) -> Option<u64> {
        self.last_ns
    }
}

/// One [`GravityYaw`] reading as the fuser receives it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GyroYawSample {
    /// Stamp of the newest IMU sample integrated, host-epoch nanoseconds (the wheels' axis).
    pub ts_ns: u64,
    /// [`GravityYaw::cumulative_rad`] at that stamp.
    pub cumulative_rad: f64,
    /// Identifies the gyro source: a new value marks a restarted source, which is never
    /// differenced across.
    pub session: u64,
    /// [`GravityYaw::segment`].
    pub segment: u32,
}

/// [`GyroYawFuser`]'s settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GyroFuseConfig {
    /// Time constant of the bias estimate, learnt only while the wheels are still, seconds.
    pub bias_tau_s: f64,
    /// The bias estimate is clamped to +-this, rad/s; a still window whose rate is past it (a hand
    /// turning the parked base) teaches nothing.
    pub bias_max_rad_s: f64,
    /// The bias learns from whole still WINDOWS this long, by the median of their intervals'
    /// rates, seconds. A run of still intervals shorter than this teaches nothing.
    pub bias_window_s: f64,
    /// A window whose interval rates spread (median absolute deviation) more than this is the IMU
    /// itself moving about the base, not bias, and teaches nothing, rad/s.
    pub bias_spread_rad_s: f64,
    /// No gyro sample for this long, by stamp, falls back to the wheels' yaw, nanoseconds. Must
    /// exceed the gyro's sample period plus its lag: 400 ms for a 10 Hz stream.
    pub stale_ns: u64,
    /// A gyro sample stamped further than this ahead of or behind the newest wheel reading on
    /// arrival is on a skewed clock, and the wheels carry the heading, nanoseconds. Arrival
    /// latency is milliseconds and varies; a skew is constant, so it is the wrong axis.
    pub max_skew_ns: u64,
    /// A gyro interval faster than this is refused as out of range, rad/s.
    pub max_rate_rad_s: f64,
    /// Heading variance per second of gyro integration (angle random walk squared), rad^2/s.
    pub rate_noise_rad2_per_s: f64,
    /// Uncertainty of the bias estimate, rad/s. Correlated: it costs `(sd * T)^2` over `T` s.
    pub bias_sd_rad_s: f64,
    /// The wheels' covariance growth: position always, heading while the wheels carry it.
    pub cov: CovParams,
}

impl Default for GyroFuseConfig {
    fn default() -> Self {
        Self {
            bias_tau_s: 30.0,
            bias_max_rad_s: 0.02,
            bias_window_s: 5.0,
            bias_spread_rad_s: 0.003,
            stale_ns: 400_000_000,
            max_skew_ns: 150_000_000,
            max_rate_rad_s: 4.0,
            rate_noise_rad2_per_s: 1e-6,
            bias_sd_rad_s: 1e-3,
            cov: CovParams::default(),
        }
    }
}

impl GyroFuseConfig {
    /// Refuse settings the fuser cannot run.
    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("bias_tau_s", self.bias_tau_s),
            ("bias_window_s", self.bias_window_s),
            // Zero would refuse every turning interval, so the gyro would never carry the heading.
            ("max_rate_rad_s", self.max_rate_rad_s),
        ];
        for (name, v) in positive {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("{name} {v} must be finite and > 0"));
            }
        }
        let nonneg = [
            ("bias_max_rad_s", self.bias_max_rad_s),
            ("bias_spread_rad_s", self.bias_spread_rad_s),
            ("rate_noise_rad2_per_s", self.rate_noise_rad2_per_s),
            ("bias_sd_rad_s", self.bias_sd_rad_s),
        ];
        for (name, v) in nonneg {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("{name} {v} must be finite and >= 0"));
            }
        }
        // Zero would make every gyro sample stale or skewed, so the wheels would always carry it.
        for (name, v) in [
            ("stale_ns", self.stale_ns),
            ("max_skew_ns", self.max_skew_ns),
        ] {
            if v == 0 {
                return Err(format!("{name} must be >= 1"));
            }
        }
        self.cov.validate()
    }
}

/// Why the wheels carry the heading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WheelsWhy {
    /// No gyro sample yet, or none since a restore.
    NoGyro,
    /// The newest gyro sample is older than [`GyroFuseConfig::stale_ns`].
    Stale,
    /// The last gyro interval was faster than [`GyroFuseConfig::max_rate_rad_s`].
    OutOfRange,
    /// The last gyro sample arrived stamped past [`GyroFuseConfig::max_skew_ns`] from the wheels.
    ClockSkew,
}

/// Where the fused heading's increments come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadingSource {
    /// The gyro, up to its newest stamp.
    Gyro,
    /// The wheels, for this reason.
    Wheels(WheelsWhy),
}

/// One fused estimate.
#[derive(Clone, Copy, Debug)]
pub struct FusedOdom {
    /// The wheel reading with the fused heading: pose, twist (`wz` the gyro's), covariance.
    pub odom: WheelOdom,
    /// Where the heading came from at this reading.
    pub source: HeadingSource,
    /// The gyro bias estimate, rad/s.
    pub bias_rad_s: f64,
}

/// A [`GyroYawFuser`]'s run state for a keyframe. The gyro anchor is not kept: a resumed run
/// re-seeds on its first gyro sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FuserState {
    /// Fused pose.
    pub pose: Pose2,
    /// Fused heading, unwrapped.
    pub heading_rad: f64,
    /// Covariance over `(x, y, theta)`, ROW-major.
    pub cov: [[f64; 3]; 3],
    /// Path length, metres.
    pub distance_m: f64,
    /// The previous wheel reading's stamp and pose, the baseline of the next step.
    pub last_wheel: Option<(u64, Pose2)>,
    /// Gyro bias estimate, rad/s.
    pub bias_rad_s: f64,
    /// Seconds of moving gyro integration on this bias, the `T` of its correlated variance.
    pub gyro_moving_s: f64,
}

#[derive(Clone, Copy, Debug)]
struct Anchor {
    ts_ns: u64,
    cumulative_rad: f64,
    session: u64,
    segment: u32,
}

/// A wheel step after the anchor stamp: `(t0, t1]`, the yaw already applied for it, and whether
/// the wheels moved in it.
#[derive(Clone, Copy, Debug)]
struct Step {
    t0: u64,
    t1: u64,
    yaw: f64,
    moving: bool,
}

/// Wheel steps kept for a late gyro sample; past this the gyro is long stale anyway.
const MAX_TAIL: usize = 1024;
/// Gyro samples held for the wheels to pass; at 10 Hz this is far past `max_skew_ns`.
const MAX_PENDING: usize = 64;

/// Wheel odometry whose heading increments are a gyro's, its translation the wheels' arc length.
///
/// Two entry points, in any arrival order: [`Self::wheel`] per wheel reading (it returns the
/// estimate), [`Self::gyro`] per gyro sample. A gyro sample waits until a wheel reading at or past
/// its stamp is in: only then is it known whether the base moved inside its interval. Folded on
/// arrival, a sample a few ms newer than the wheels reads time with no wheel reading as motion,
/// and a parked heading drifts.
///
/// - **Still**: a gyro interval in which no wheel step moved adds NO yaw, so an IMU wobbling
///   about a parked base cannot turn the odometry. Turn start (wheels moving, gyro ~0) is NOT still:
///   that is the slip this exists for. A base turning slower than the wheels' deadband
///   (`moving_min_ticks`, ~0.5 deg/s on a small base) reads as still and does not turn.
/// - **Bias**: the median rate of each still window ([`GyroFuseConfig::bias_window_s`]) whose
///   intervals agree, EMA-folded; a wobble, a hand turn, a slow pan each fail the spread or the
///   clamp and teach nothing, and a bias that really changed wins over a few windows.
/// - **Fallback**: stale, out of range, a skewed clock, a new session or segment: never difference
///   across it. The next good sample RE-SEEDS from the current heading, so neither direction steps
///   it.
/// - **Bridge**: past the newest sample the last gyro rate carries the heading (zero right after a
///   still interval: at a turn's start the base sticks while the wheels spin), the wheels'
///   yaw right after a re-seed or in fallback.
///
/// # Example
///
/// ```
/// use nav_odometry::{GyroFuseConfig, GyroYawFuser, GyroYawSample, HeadingSource, Pose2, WheelOdom};
///
/// let t0 = 1_700_000_000_000_000_000_u64;
/// let wheel = |ts_ns, theta_rad, moving| WheelOdom {
///     ts_ns,
///     pose: Pose2 { x_m: 0.0, y_m: 0.0, theta_rad },
///     twist: Default::default(),
///     cov: [[0.0; 3]; 3],
///     distance_m: 0.0,
///     moving,
/// };
/// let gyro = |ts_ns, cumulative_rad| GyroYawSample { ts_ns, cumulative_rad, session: 7, segment: 0 };
/// let mut f = GyroYawFuser::new(GyroFuseConfig::default());
/// f.wheel(&wheel(t0, 0.0, false));
/// f.gyro(gyro(t0, 0.0));
/// // The wheels claim 0.3 rad over 100 ms; the gyro saw 0.2.
/// f.wheel(&wheel(t0 + 100_000_000, 0.3, true));
/// f.gyro(gyro(t0 + 100_000_000, 0.2));
/// let out = f.wheel(&wheel(t0 + 110_000_000, 0.3, false));
/// assert_eq!(out.source, HeadingSource::Gyro);
/// assert!((out.odom.pose.theta_rad - 0.2).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct GyroYawFuser {
    cfg: GyroFuseConfig,
    pose: Pose2,
    heading: f64,
    cov: DMat3,
    distance_m: f64,
    last_wheel: Option<(u64, Pose2)>,
    anchor: Option<Anchor>,
    tail: VecDeque<Step>,
    pending: VecDeque<GyroYawSample>,
    bias: f64,
    /// The current still run's interval rates, and its length, for the next bias window.
    window: Vec<f64>,
    window_s: f64,
    gyro_moving_s: f64,
    /// Bias-corrected rate of the last gyro interval: the twist, and the bridge past the newest
    /// sample. `None` after a re-seed, when the wheels bridge instead.
    rate: Option<f64>,
    source: HeadingSource,
    reseeds: u64,
}

impl GyroYawFuser {
    /// Fresh fuser; the first wheel reading seeds the pose. `cfg` is not checked: see
    /// [`GyroFuseConfig::validate`].
    pub fn new(cfg: GyroFuseConfig) -> Self {
        Self {
            cfg,
            pose: Pose2::default(),
            heading: 0.0,
            cov: DMat3::ZERO,
            distance_m: 0.0,
            last_wheel: None,
            anchor: None,
            tail: VecDeque::new(),
            pending: VecDeque::new(),
            bias: 0.0,
            window: Vec::new(),
            window_s: 0.0,
            gyro_moving_s: 0.0,
            rate: None,
            source: HeadingSource::Wheels(WheelsWhy::NoGyro),
            reseeds: 0,
        }
    }

    /// Where the heading's increments come from now.
    pub fn source(&self) -> HeadingSource {
        self.source
    }

    /// The gyro bias estimate, rad/s.
    pub fn bias_rad_s(&self) -> f64 {
        self.bias
    }

    /// Gyro samples that re-seeded instead of differencing: a new session or segment, a resume
    /// after fallback. The first sample is not counted.
    pub fn reseeds(&self) -> u64 {
        self.reseeds
    }

    /// Takes one gyro sample in; it is folded once the wheels have reported up to its stamp. A
    /// non-finite one is ignored, one on a skewed clock refused.
    pub fn gyro(&mut self, s: GyroYawSample) {
        if !s.cumulative_rad.is_finite() {
            return;
        }
        if let Some((t, _)) = self.last_wheel
            && s.ts_ns.abs_diff(t) > self.cfg.max_skew_ns
        {
            self.anchor = None;
            self.pending.clear();
            self.source = HeadingSource::Wheels(WheelsWhy::ClockSkew);
            return;
        }
        self.pending.push_back(s);
        if self.pending.len() > MAX_PENDING {
            self.pending.pop_front();
        }
        self.drain();
    }

    /// Folds every pending sample the wheels have reported past, oldest first.
    fn drain(&mut self) {
        let Some((t, _)) = self.last_wheel else {
            return;
        };
        while self.pending.front().is_some_and(|s| s.ts_ns <= t) {
            if let Some(s) = self.pending.pop_front() {
                self.fold(s);
            }
        }
    }

    fn fold(&mut self, s: GyroYawSample) {
        let Some(a) = self
            .anchor
            .filter(|a| a.session == s.session && a.segment == s.segment)
        else {
            return self.reseed(s);
        };
        if s.ts_ns <= a.ts_ns {
            return;
        }
        let dt = (s.ts_ns - a.ts_ns) as f64 * 1e-9;
        let dcum = s.cumulative_rad - a.cumulative_rad;
        if (dcum / dt - self.bias).abs() > self.cfg.max_rate_rad_s {
            self.anchor = None;
            self.source = HeadingSource::Wheels(WheelsWhy::OutOfRange);
            return;
        }
        let dyaw = if self.still_between(a.ts_ns, s.ts_ns) {
            self.learn_bias(dcum / dt, dt);
            0.0
        } else {
            self.window.clear();
            self.window_s = 0.0;
            dcum - self.bias * dt
        };
        self.rate = Some(dyaw / dt);
        let bridged = self.trim_tail(s.ts_ns);
        self.heading += dyaw - bridged;
        self.pose.theta_rad = wrap_pi(self.heading);
        self.anchor = Some(Anchor {
            ts_ns: s.ts_ns,
            cumulative_rad: s.cumulative_rad,
            session: s.session,
            segment: s.segment,
        });
        self.source = HeadingSource::Gyro;
    }

    /// One still interval's rate into the current window; a full window that agrees with itself
    /// and is inside the clamp moves the bias by its median.
    fn learn_bias(&mut self, rate: f64, dt: f64) {
        self.window.push(rate);
        self.window_s += dt;
        if self.window_s < self.cfg.bias_window_s {
            return;
        }
        let mid = median(&mut self.window);
        let mut dev: Vec<f64> = self.window.iter().map(|r| (r - mid).abs()).collect();
        let spread = median(&mut dev);
        if spread <= self.cfg.bias_spread_rad_s && mid.abs() <= self.cfg.bias_max_rad_s {
            let k = 1.0 - (-self.window_s / self.cfg.bias_tau_s).exp();
            self.bias += k * (mid - self.bias);
        }
        self.window.clear();
        self.window_s = 0.0;
    }

    /// Folds one wheel reading (a [`crate::TickIntegrator`] snapshot) in and returns the estimate.
    pub fn wheel(&mut self, w: &WheelOdom) -> FusedOdom {
        let Some((t_prev, p_prev)) = self.last_wheel else {
            self.pose = w.pose;
            self.heading = w.pose.theta_rad;
            self.cov = DMat3::from_cols_array_2d(&w.cov).transpose();
            self.distance_m = w.distance_m;
            self.last_wheel = Some((w.ts_ns, w.pose));
            self.drain();
            return self.snapshot(w, w.twist);
        };
        if w.ts_ns <= t_prev {
            return self.snapshot(w, w.twist);
        }
        if self
            .anchor
            .is_some_and(|a| w.ts_ns.saturating_sub(a.ts_ns) > self.cfg.stale_ns)
        {
            self.anchor = None;
            self.source = HeadingSource::Wheels(WheelsWhy::Stale);
        }
        let (sin, cos) = p_prev.theta_rad.sin_cos();
        let (dx, dy) = (w.pose.x_m - p_prev.x_m, w.pose.y_m - p_prev.y_m);
        let (dx_b, dy_b) = (cos * dx + sin * dy, -sin * dx + cos * dy);
        let yaw_w = wrap_pi(w.pose.theta_rad - p_prev.theta_rad);
        // The part of this step a gyro sample already covers turned the heading there.
        let covered = self
            .anchor
            .map_or(t_prev, |a| a.ts_ns.clamp(t_prev, w.ts_ns));
        let frac = (w.ts_ns - covered) as f64 / (w.ts_ns - t_prev) as f64;
        // Past the newest sample the last gyro rate bridges, not the wheels: they can slip at a
        // turn's start, and bridging on their yaw makes the next gyro sample correct by more.
        let yaw = match (self.anchor, self.rate) {
            (Some(_), Some(r)) if w.moving => r * (w.ts_ns - covered) as f64 * 1e-9,
            (Some(_), Some(_)) => 0.0,
            _ => yaw_w * frac,
        };
        if covered < w.ts_ns {
            self.tail.push_back(Step {
                t0: covered,
                t1: w.ts_ns,
                yaw,
                moving: w.moving,
            });
            if self.tail.len() > MAX_TAIL {
                self.tail.pop_front();
            }
        }
        // The chord leaves at half the step's turn: re-aim it at half the fused turn.
        let (s, c) = (0.5 * (yaw - yaw_w)).sin_cos();
        let (dx_f, dy_f) = (c * dx_b - s * dy_b, s * dx_b + c * dy_b);
        let ds = dx_b.hypot(dy_b);
        let dt = (w.ts_ns - t_prev) as f64 * 1e-9;
        let gyro = self.source == HeadingSource::Gyro;
        if w.moving {
            let q_yaw = if gyro {
                // The bias error is one number for the whole run: (sd * T)^2, not sd^2 * T * dt.
                let t = self.gyro_moving_s;
                self.gyro_moving_s += dt;
                let sd2 = self.cfg.bias_sd_rad_s.powi(2);
                self.cfg.rate_noise_rad2_per_s * dt + sd2 * ((t + dt).powi(2) - t * t)
            } else {
                self.cfg.cov.yaw_rad2_per_m * ds + self.cfg.cov.yaw_rad2_per_rad * yaw_w.abs()
            };
            self.propagate_cov(dx_f, dy_f, ds, q_yaw);
        }
        self.pose = self.pose.shifted(dx_f, dy_f, yaw);
        self.heading += yaw;
        self.pose.theta_rad = wrap_pi(self.heading);
        self.distance_m += ds;
        self.last_wheel = Some((w.ts_ns, w.pose));
        self.drain();
        let gyro = self.source == HeadingSource::Gyro;
        let twist = match self.rate {
            Some(r) if w.moving && gyro => Twist2::new(w.twist.vx, w.twist.vy, r),
            _ => w.twist,
        };
        self.snapshot(w, twist)
    }

    /// Everything carried between readings but the gyro anchor, for a keyframe.
    pub fn state(&self) -> FuserState {
        FuserState {
            pose: self.pose,
            heading_rad: self.heading,
            cov: self.cov.transpose().to_cols_array_2d(),
            distance_m: self.distance_m,
            last_wheel: self.last_wheel,
            bias_rad_s: self.bias,
            gyro_moving_s: self.gyro_moving_s,
        }
    }

    /// Resume from [`Self::state`]; the next gyro sample re-seeds.
    pub fn restore(&mut self, s: FuserState) {
        self.pose = s.pose;
        self.heading = s.heading_rad;
        self.cov = DMat3::from_cols_array_2d(&s.cov).transpose();
        self.distance_m = s.distance_m;
        self.last_wheel = s.last_wheel;
        self.bias = s.bias_rad_s;
        self.gyro_moving_s = s.gyro_moving_s;
        self.anchor = None;
        self.tail.clear();
        self.pending.clear();
        self.window.clear();
        self.window_s = 0.0;
        self.rate = None;
        self.source = HeadingSource::Wheels(WheelsWhy::NoGyro);
    }

    /// Anchors on `s` without differencing; the heading does not move.
    fn reseed(&mut self, s: GyroYawSample) {
        if self.anchor.is_some() || self.source != HeadingSource::Wheels(WheelsWhy::NoGyro) {
            self.reseeds += 1;
        }
        self.trim_tail(s.ts_ns);
        self.rate = None;
        self.window.clear();
        self.window_s = 0.0;
        self.anchor = Some(Anchor {
            ts_ns: s.ts_ns,
            cumulative_rad: s.cumulative_rad,
            session: s.session,
            segment: s.segment,
        });
        self.source = HeadingSource::Gyro;
    }

    /// Still over `(t0, t1]`: no wheel step in it moved. [`Self::drain`] folds a sample only once
    /// the wheels reported past `t1`, so the whole interval is covered.
    fn still_between(&self, t0: u64, t1: u64) -> bool {
        self.tail
            .iter()
            .filter(|s| s.t1 > t0 && s.t0 < t1)
            .all(|s| !s.moving)
    }

    /// Drops the tail up to `t`, splitting a straddling step; returns the yaw it had applied.
    fn trim_tail(&mut self, t: u64) -> f64 {
        let mut applied = 0.0;
        while let Some(step) = self.tail.front_mut() {
            if step.t1 <= t {
                applied += step.yaw;
                self.tail.pop_front();
            } else {
                if step.t0 < t {
                    let f = (t - step.t0) as f64 / (step.t1 - step.t0) as f64;
                    applied += step.yaw * f;
                    step.yaw *= 1.0 - f;
                    step.t0 = t;
                }
                break;
            }
        }
        applied
    }

    /// [`crate::TickIntegrator`]'s propagation with the heading's own noise term.
    fn propagate_cov(&mut self, dx_b: f64, dy_b: f64, ds: f64, q_yaw: f64) {
        let (sin, cos) = self.pose.theta_rad.sin_cos();
        let f = crate::kiwi3::mat3_from_rows([
            [1.0, 0.0, -(sin * dx_b + cos * dy_b)],
            [0.0, 1.0, cos * dx_b - sin * dy_b],
            [0.0, 0.0, 1.0],
        ]);
        let g = DMat3::from_rotation_z(self.pose.theta_rad);
        let q = DMat3::from_diagonal(DVec3::new(
            self.cfg.cov.long_m2_per_m * ds,
            self.cfg.cov.lat_m2_per_m * ds,
            q_yaw,
        ));
        let next = f * self.cov * f.transpose() + g * q * g.transpose();
        self.cov = (next + next.transpose()) * 0.5;
    }

    fn snapshot(&self, w: &WheelOdom, twist: Twist2) -> FusedOdom {
        FusedOdom {
            odom: WheelOdom {
                ts_ns: w.ts_ns,
                pose: self.pose,
                twist,
                cov: self.cov.transpose().to_cols_array_2d(),
                distance_m: self.distance_m,
                moving: w.moving,
            },
            source: self.source,
            bias_rad_s: self.bias,
        }
    }
}

/// The median of `v` (reordered); `0` when empty.
fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_unstable_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0: u64 = 1_700_000_000_000_000_000;
    const GYRO_NS: u64 = 100_000_000;
    /// The gyro's arrival latency, ms: U(8, 20) here.
    const LATENCY_MS: (f64, f64) = (8.0, 20.0);

    /// A drive in time: true heading rate, forward speed, and what the wheels claim of the turn.
    struct Drive {
        /// `(until_s, true wz, vx, wheel/true yaw ratio)`, consecutive phases.
        phases: Vec<(f64, f64, f64, f64)>,
        /// Gyro bias, rad/s, and an IMU wobble about the base, `(amplitude rad, Hz)`.
        bias: f64,
        wobble: (f64, f64),
        /// The wobble starts here, seconds.
        wobble_from_s: f64,
        /// Gyro samples are not sent in these `[from_s, to_s)` windows.
        gaps: Vec<(f64, f64)>,
        /// The gyro session changes at these times, its cumulative angle offset by 0.05 rad each:
        /// a plausible rate, so only the session id tells the restart.
        restarts: Vec<f64>,
        /// The gyro producer's epoch axis minus the wheels', ns: a timesync step between the two
        /// starts.
        offset_ns: i64,
        /// Hands turning the parked base, `(from_s, to_s, rad)`: the gyro sees it, the wheels not.
        hands: Vec<(f64, f64, f64)>,
    }

    struct Run {
        out: Vec<FusedOdom>,
        wheel: Vec<WheelOdom>,
        true_yaw: f64,
        true_xy: (f64, f64),
        fuser: GyroYawFuser,
    }

    impl Drive {
        fn new(phases: Vec<(f64, f64, f64, f64)>) -> Self {
            Self {
                phases,
                bias: 0.0,
                wobble: (0.0, 0.0),
                wobble_from_s: 0.0,
                gaps: vec![],
                restarts: vec![],
                offset_ns: 0,
                hands: vec![],
            }
        }

        fn phase(&self, t: f64) -> (f64, f64, f64) {
            let p = self
                .phases
                .iter()
                .find(|p| t < p.0)
                .unwrap_or(self.phases.last().unwrap());
            (p.1, p.2, p.3)
        }

        fn end_s(&self) -> f64 {
            self.phases.last().unwrap().0
        }

        /// Simulates at 1 ms; wheels every 13 ms, gyro every 100 ms arriving [`LATENCY_MS`] late,
        /// folded before the wheel reading of the same tick.
        fn run(&self, cfg: GyroFuseConfig) -> Run {
            let mut f = GyroYawFuser::new(cfg);
            let (mut yaw, mut x, mut y, mut wyaw, mut wx, mut wy) =
                (0.0_f64, 0.0, 0.0, 0.0_f64, 0.0, 0.0);
            let mut cum = 0.0;
            let mut pending: VecDeque<(u64, GyroYawSample)> = VecDeque::new();
            let (mut out, mut wheel) = (vec![], vec![]);
            let mut moved = false;
            let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
            let mut latency_ns = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let u = (rng % 10_000) as f64 / 10_000.0;
                ((LATENCY_MS.0 + (LATENCY_MS.1 - LATENCY_MS.0) * u) * 1e6) as u64
            };
            let steps = (self.end_s() * 1000.0) as u64;
            for k in 0..=steps {
                let ts = T0 + k * 1_000_000;
                let t = k as f64 * 1e-3;
                let (wz, vx, ratio) = self.phase(t);
                if k > 0 {
                    let dt = 1e-3;
                    x += vx * dt * yaw.cos();
                    y += vx * dt * yaw.sin();
                    yaw += wz * dt;
                    wx += vx * dt * wyaw.cos();
                    wy += vx * dt * wyaw.sin();
                    wyaw += wz * ratio * dt;
                    moved |= wz != 0.0 || vx != 0.0;
                    let (a, hz) = self.wobble;
                    let tau = std::f64::consts::TAU;
                    let tw = t - self.wobble_from_s;
                    let wob = if tw >= 0.0 {
                        a * tau * hz * (tau * hz * tw).cos()
                    } else {
                        0.0
                    };
                    let hand: f64 = self
                        .hands
                        .iter()
                        .map(|&(a, b, rad)| if t > a && t <= b { rad / (b - a) } else { 0.0 })
                        .sum();
                    cum += (wz + self.bias + wob + hand) * dt;
                }
                let session = self.restarts.iter().filter(|r| t >= **r).count() as u64;
                if ts.is_multiple_of(GYRO_NS) && !self.gaps.iter().any(|g| t >= g.0 && t < g.1) {
                    let s = GyroYawSample {
                        ts_ns: ts.saturating_add_signed(self.offset_ns),
                        cumulative_rad: cum + 0.05 * session as f64,
                        session,
                        segment: 0,
                    };
                    pending.push_back((ts + latency_ns(), s));
                }
                while pending.front().is_some_and(|p| p.0 <= ts) {
                    f.gyro(pending.pop_front().unwrap().1);
                }
                if k % 13 == 0 {
                    let w = WheelOdom {
                        ts_ns: ts,
                        pose: Pose2 {
                            x_m: wx,
                            y_m: wy,
                            theta_rad: wrap_pi(wyaw),
                        },
                        twist: Twist2::new(vx, 0.0, wz * ratio),
                        cov: [[0.0; 3]; 3],
                        distance_m: 0.0,
                        moving: moved,
                    };
                    moved = false;
                    wheel.push(w);
                    out.push(f.wheel(&w));
                }
            }
            Run {
                out,
                wheel,
                true_yaw: yaw,
                true_xy: (x, y),
                fuser: f,
            }
        }
    }

    fn last(r: &Run) -> &FusedOdom {
        r.out.last().unwrap()
    }

    // The wheels over-read every turn (a slipping base); the gyro does not.
    // A quarter turn, then 1 m straight: the arc must follow the fused heading.
    #[test]
    fn a_slipping_turn_follows_the_gyro_and_the_drive_follows_the_fused_heading() {
        let quarter = std::f64::consts::FRAC_PI_2;
        let r = Drive::new(vec![
            (1.0, 0.0, 0.0, 1.0),
            (4.0, quarter / 3.0, 0.0, 1.38),
            (14.0, 0.0, 0.1, 1.0),
            (15.0, 0.0, 0.0, 1.0),
        ])
        .run(GyroFuseConfig::default());
        let o = last(&r);
        assert_eq!(o.source, HeadingSource::Gyro);
        let wheel_yaw = r.wheel.last().unwrap().pose.theta_rad;
        assert!(
            (wheel_yaw - 1.38 * quarter).abs() < 0.01,
            "the wheels slipped: {wheel_yaw}"
        );
        assert!(
            (o.odom.pose.theta_rad - r.true_yaw).abs() < 0.01,
            "fused {} true {}",
            o.odom.pose.theta_rad,
            r.true_yaw
        );
        let (x, y) = r.true_xy;
        assert!(
            (x - 0.0).abs() < 0.02 && (y - 1.0).abs() < 0.01,
            "true ({x}, {y})"
        );
        assert!(
            (o.odom.pose.x_m - x).abs() < 0.02 && (o.odom.pose.y_m - y).abs() < 0.02,
            "fused ({}, {}) true ({x}, {y})",
            o.odom.pose.x_m,
            o.odom.pose.y_m
        );
        assert!(o.odom.cov[2][2] > 0.0, "the heading has a variance");
    }

    // 0.01 rad/s of bias over a 10 s turn is 5.7 deg; parked first, the fuser learns it.
    #[test]
    fn a_bias_learnt_while_parked_does_not_reach_the_turn() {
        let mut d = Drive::new(vec![
            (150.0, 0.0, 0.0, 1.0),
            (160.0, 0.15, 0.0, 1.2),
            (161.0, 0.0, 0.0, 1.0),
        ]);
        d.bias = 0.01;
        let r = d.run(GyroFuseConfig::default());
        assert!(
            (r.fuser.bias_rad_s() - 0.01).abs() < 1e-4,
            "bias {}",
            r.fuser.bias_rad_s()
        );
        let err = last(&r).odom.pose.theta_rad - r.true_yaw;
        assert!(err.abs() < 0.003, "turn error {err} rad");
        assert_eq!(
            r.out[r.out.len() / 2].odom.pose.theta_rad,
            0.0,
            "parked stays put"
        );
    }

    // The gyro stops mid-turn: the wheels carry the heading, flagged, from where it was.
    #[test]
    fn a_gyro_dropout_falls_back_to_the_wheel_yaw_and_says_so() {
        let mut d = Drive::new(vec![
            (1.0, 0.0, 0.0, 1.0),
            (6.0, 0.4, 0.0, 1.3),
            (7.0, 0.0, 0.0, 1.0),
        ]);
        d.gaps = vec![(3.0, 100.0)];
        let r = d.run(GyroFuseConfig::default());
        let at = |t: f64| {
            let i = r
                .out
                .iter()
                .position(|o| o.odom.ts_ns >= T0 + (t * 1e9) as u64)
                .unwrap();
            (&r.out[i], &r.wheel[i])
        };
        let (o, w) = at(4.0);
        assert_eq!(o.source, HeadingSource::Wheels(WheelsWhy::Stale));
        let (o2, w2) = at(6.0);
        assert_eq!(o2.source, HeadingSource::Wheels(WheelsWhy::Stale));
        let fused = o2.odom.pose.theta_rad - o.odom.pose.theta_rad;
        let wheel = w2.pose.theta_rad - w.pose.theta_rad;
        assert!((fused - wheel).abs() < 1e-9, "fused {fused} wheel {wheel}");
        assert!((wheel - 0.8 * 1.3).abs() < 0.02);
        // Up to the dropout the gyro held it; 3 s in, the turn is 0.8 rad true.
        assert!((at(2.9).0.odom.pose.theta_rad - 0.4 * 1.9).abs() < 0.05);
    }

    /// The largest heading change between consecutive estimates in `[from_s, to_s)`, against the
    /// wheels' own.
    fn max_jump(r: &Run, from_s: f64, to_s: f64) -> f64 {
        let within =
            |ts: u64| (ts - T0) as f64 * 1e-9 >= from_s && ((ts - T0) as f64 * 1e-9) < to_s;
        r.out
            .windows(2)
            .zip(r.wheel.windows(2))
            .filter(|(o, _)| within(o[1].odom.ts_ns))
            .map(|(o, w)| {
                let fused = wrap_pi(o[1].odom.pose.theta_rad - o[0].odom.pose.theta_rad);
                let wheel = wrap_pi(w[1].pose.theta_rad - w[0].pose.theta_rad);
                (fused - wheel).abs()
            })
            .fold(0.0, f64::max)
    }

    // Dropout and recovery mid-turn, then a gyro producer restart (new session):
    // each re-seeds from the current heading, and nothing steps it.
    #[test]
    fn a_resume_or_a_new_session_reseeds_without_a_heading_step() {
        let mut d = Drive::new(vec![
            (1.0, 0.0, 0.0, 1.0),
            (9.0, 0.4, 0.0, 1.3),
            (10.0, 0.0, 0.0, 1.0),
        ]);
        d.gaps = vec![(2.5, 3.5)];
        d.restarts = vec![5.05];
        let r = d.run(GyroFuseConfig::default());
        assert!(r.fuser.reseeds() >= 2, "reseeds {}", r.fuser.reseeds());
        assert_eq!(last(&r).source, HeadingSource::Gyro);
        // Around the recovery (3.5 s) and the restart (5.05 s) the wheels bridge one gyro period,
        // so the correction is that period's slip: 30 % of 0.4 rad/s over <= 0.2 s.
        for (from, to) in [(3.3, 3.9), (4.9, 5.5)] {
            let jump = max_jump(&r, from, to);
            assert!(
                jump < 0.4 * 0.3 * 0.2,
                "heading stepped {jump} rad in [{from}, {to}) s"
            );
        }
        // True turn 3.2 rad; the wheels carried ~1 s of it at 1.3x and the rest is the gyro's.
        let err = last(&r).odom.pose.theta_rad - wrap_pi(r.true_yaw);
        assert!(err.abs() < 0.4 * 0.3 * 1.5, "error {err}");
    }

    // A host-wide hitch stalls wheels and gyro together: the first wheel
    // reading past it marks the anchor stale, so the gyro re-seeds rather than differencing 2 s.
    #[test]
    fn a_hitch_stalling_wheels_and_gyro_together_reseeds() {
        let mut f = GyroYawFuser::new(GyroFuseConfig::default());
        let w = |ts_ns, moving| WheelOdom {
            ts_ns,
            pose: Pose2::default(),
            twist: Twist2::default(),
            cov: [[0.0; 3]; 3],
            distance_m: 0.0,
            moving,
        };
        let g = |ts_ns, cumulative_rad| GyroYawSample {
            ts_ns,
            cumulative_rad,
            session: 1,
            segment: 0,
        };
        f.wheel(&w(T0, false));
        f.gyro(g(T0, 0.0));
        f.wheel(&w(T0 + 2_000_000_000, true));
        f.gyro(g(T0 + 2_000_000_000, 0.3));
        let o = f.wheel(&w(T0 + 2_010_000_000, false));
        assert_eq!(f.reseeds(), 1);
        assert_eq!(
            o.odom.pose.theta_rad, 0.0,
            "0.3 rad over a 2 s hole is not a turn"
        );
    }

    #[test]
    fn a_stuck_turn_start_does_not_saw_the_heading() {
        let r = Drive::new(vec![
            (1.0, 0.0, 0.0, 1.0),
            (2.0, 1e-9, 0.0, 0.5e9),
            (4.0, 0.5, 0.0, 1.0),
            (5.0, 0.0, 0.0, 1.0),
        ])
        .run(GyroFuseConfig::default());
        let stuck = r
            .out
            .iter()
            .filter(|o| o.odom.ts_ns > T0 + 1_000_000_000 && o.odom.ts_ns < T0 + 2_000_000_000);
        let worst = stuck
            .map(|o| o.odom.pose.theta_rad.abs())
            .fold(0.0, f64::max);
        assert!(worst < 0.01, "the stuck base turned {worst} rad");
        assert!((last(&r).odom.pose.theta_rad - r.true_yaw).abs() < 0.01);
    }

    // Parked and settled, then the IMU rocks about the base for a minute: the bias holds.
    #[test]
    fn a_parked_wobble_does_not_teach_the_bias() {
        let mut d = Drive::new(vec![(150.0, 0.0, 0.0, 1.0)]);
        d.bias = 0.004;
        d.wobble_from_s = 90.0;
        d.wobble = (0.122, 0.3);
        let r = d.run(GyroFuseConfig::default());
        let settled = r
            .out
            .iter()
            .find(|o| o.odom.ts_ns >= T0 + 90_000_000_000)
            .unwrap();
        assert!(
            (settled.bias_rad_s - 0.004).abs() < 5e-4,
            "learnt {}",
            settled.bias_rad_s
        );
        let worst = r
            .out
            .iter()
            .filter(|o| o.odom.ts_ns >= T0 + 90_000_000_000)
            .map(|o| (o.bias_rad_s - settled.bias_rad_s).abs())
            .fold(0.0, f64::max);
        assert!(worst < 3e-4, "the wobble moved the bias by {worst} rad/s");
    }

    // An IMU wobbling from the very start teaches nothing either: no window agrees with itself.
    #[test]
    fn a_wobble_from_boot_teaches_no_bias() {
        let mut d = Drive::new(vec![(300.0, 0.0, 0.0, 1.0)]);
        d.wobble = (0.122, 0.3);
        let r = d.run(GyroFuseConfig::default());
        let worst = r.out.iter().map(|o| o.bias_rad_s.abs()).fold(0.0, f64::max);
        assert!(worst < 5e-4, "bias reached {worst}");
    }

    // Parked, the IMU yaws back and forth about the base: odometry must not turn.
    #[test]
    fn a_parked_base_with_a_wobbling_imu_keeps_its_heading() {
        let mut d = Drive::new(vec![(60.0, 0.0, 0.0, 1.0)]);
        d.wobble = (0.122, 0.3);
        let r = d.run(GyroFuseConfig::default());
        assert!(r.out.iter().all(|o| o.odom.pose.theta_rad == 0.0));
        assert_eq!(last(&r).source, HeadingSource::Gyro);
        assert!(last(&r).odom.cov[2][2] == 0.0, "no variance grows parked");
    }

    /// The fused heading at `t_s` into the run.
    fn heading_at(r: &Run, t_s: f64) -> f64 {
        r.out
            .iter()
            .find(|o| o.odom.ts_ns >= T0 + (t_s * 1e9) as u64)
            .map_or(f64::NAN, |o| o.odom.pose.theta_rad)
    }

    // Parked 5 min with the gyro arriving late: a sample newer than the wheels must wait for
    // them, or its interval reads as motion and the heading creeps.
    #[test]
    fn a_parked_base_with_a_late_gyro_does_not_creep() {
        let mut d = Drive::new(vec![(300.0, 0.0, 0.0, 1.0)]);
        d.bias = 0.004;
        let r = d.run(GyroFuseConfig::default());
        assert!(
            r.out.iter().all(|o| o.odom.pose.theta_rad == 0.0),
            "crept to {}",
            last(&r).odom.pose.theta_rad
        );
        assert!(
            (r.fuser.bias_rad_s() - 0.004).abs() < 2e-4,
            "bias {}",
            r.fuser.bias_rad_s()
        );
        let mut d = Drive::new(vec![(600.0, 0.0, 0.0, 1.0)]);
        d.wobble = (0.122, 0.3);
        d.wobble_from_s = 90.0;
        let r = d.run(GyroFuseConfig::default());
        assert!(
            r.out.iter().all(|o| o.odom.pose.theta_rad == 0.0),
            "wobble crept to {}",
            last(&r).odom.pose.theta_rad
        );
    }

    // A clock step between the gyro's and the wheels' sources offsets their epoch axes by a constant.
    // 50 ms is within the skew bound and still parks dead still and turns right; 200 ms either way
    // is refused, flagged, and the wheels carry the heading.
    #[test]
    fn a_skewed_gyro_clock_is_tolerated_small_and_refused_large() {
        for off_ms in [-50i64, 50] {
            let mut d = Drive::new(vec![
                (60.0, 0.0, 0.0, 1.0),
                (65.0, 0.3, 0.0, 1.3),
                (70.0, 0.0, 0.0, 1.0),
            ]);
            d.bias = 0.004;
            d.offset_ns = off_ms * 1_000_000;
            let r = d.run(GyroFuseConfig::default());
            assert_eq!(
                heading_at(&r, 59.0),
                0.0,
                "{off_ms} ms: parked heading moved"
            );
            assert_eq!(last(&r).source, HeadingSource::Gyro, "{off_ms} ms");
            let err = last(&r).odom.pose.theta_rad - r.true_yaw;
            assert!(err.abs() < 0.02, "{off_ms} ms: turn error {err}");
        }
        for off_ms in [-200i64, 200] {
            let mut d = Drive::new(vec![
                (60.0, 0.0, 0.0, 1.0),
                (65.0, 0.3, 0.0, 1.3),
                (70.0, 0.0, 0.0, 1.0),
            ]);
            d.bias = 0.004;
            d.offset_ns = off_ms * 1_000_000;
            let r = d.run(GyroFuseConfig::default());
            assert_eq!(
                last(&r).source,
                HeadingSource::Wheels(WheelsWhy::ClockSkew),
                "{off_ms} ms"
            );
            let wheel = r.wheel.last().unwrap().pose.theta_rad;
            assert!(
                (last(&r).odom.pose.theta_rad - wheel).abs() < 1e-9,
                "{off_ms} ms: not the wheels'"
            );
        }
    }

    // A large bias (over 0.015 rad/s) is learnt whole, not partly.
    #[test]
    fn a_large_bias_converges() {
        let mut d = Drive::new(vec![(300.0, 0.0, 0.0, 1.0)]);
        d.bias = 0.015;
        let r = d.run(GyroFuseConfig::default());
        assert!(
            (r.fuser.bias_rad_s() - 0.015).abs() < 3e-4,
            "bias {}",
            r.fuser.bias_rad_s()
        );
    }

    // The parked base is pushed through 90 deg in its first seconds: the wheels never move, so
    // the heading stays, and the turn must not be learnt as bias either.
    #[test]
    fn a_hand_turn_while_parked_early_does_not_lock_a_bias_in() {
        let mut d = Drive::new(vec![(120.0, 0.0, 0.0, 1.0)]);
        d.bias = 0.004;
        d.hands = vec![(5.0, 8.0, std::f64::consts::FRAC_PI_2)];
        let r = d.run(GyroFuseConfig::default());
        let worst = r
            .out
            .iter()
            .map(|o| (o.bias_rad_s - 0.004).abs())
            .fold(0.0, f64::max);
        assert!(worst < 0.0045, "the hand turn moved the bias by {worst}");
        assert!(
            (r.fuser.bias_rad_s() - 0.004).abs() < 3e-4,
            "bias {}",
            r.fuser.bias_rad_s()
        );
    }

    // The parked IMU gets knocked, 0.03 rad over 0.2 s every 10 s: two outlying intervals in a
    // window. The window's median ignores them; its mean would learn 0.003 rad/s of them.
    #[test]
    fn knocks_on_a_parked_head_do_not_bias_the_median() {
        let mut d = Drive::new(vec![(300.0, 0.0, 0.0, 1.0)]);
        d.bias = 0.004;
        d.hands = (1..30)
            .map(|k| (k as f64 * 10.0 + 2.0, k as f64 * 10.0 + 2.2, 0.03))
            .collect();
        let r = d.run(GyroFuseConfig::default());
        assert!(
            (r.fuser.bias_rad_s() - 0.004).abs() < 5e-4,
            "bias {}",
            r.fuser.bias_rad_s()
        );
    }

    // The bias error is one number for the run, so its heading variance grows as (sd * T)^2:
    // a 10 s turn at sd 1e-3 rad/s is sqrt(1e-6 * 10 + (1e-3 * 10)^2) = 0.0105 rad.
    #[test]
    fn the_heading_variance_grows_with_the_bias_squared_over_time() {
        let r = Drive::new(vec![
            (1.0, 0.0, 0.0, 1.0),
            (11.0, 0.15, 0.0, 1.2),
            (12.0, 0.0, 0.0, 1.0),
        ])
        .run(GyroFuseConfig::default());
        let sd = last(&r).odom.cov[2][2].sqrt();
        assert!((sd - 0.0105).abs() < 0.001, "sd {sd}");
    }

    // The gravity estimate is the accel's direction, so a pitched chip still reads the rate about up.
    #[test]
    fn gravity_yaw_reads_the_rate_about_up_on_a_pitched_chip() {
        let mut g = GravityYaw::new(GravityYawConfig::default());
        let pitch: f64 = 0.39;
        let up = [pitch.sin(), 0.0, pitch.cos()];
        let spin = 0.5;
        let rate = [spin * up[0] + 0.3 * up[2], 0.2, spin * up[2] - 0.3 * up[0]];
        for i in 0..=200 {
            g.push(T0 + i * 5_000_000, rate, up.map(|u| 9.81 * u));
        }
        assert!(
            (g.cumulative_rad() - spin).abs() < 1e-9,
            "{}",
            g.cumulative_rad()
        );
        assert_eq!(g.segment(), 0);
        g.push(T0 + 2_000_000_000, rate, up.map(|u| 9.81 * u));
        assert_eq!(g.segment(), 1, "a gap starts a segment");
        assert!(
            (g.cumulative_rad() - spin).abs() < 1e-9,
            "and is not integrated across"
        );
    }
}
