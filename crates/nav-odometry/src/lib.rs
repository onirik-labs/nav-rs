#![doc = include_str!("../README.md")]
//!
//! ## API map
//!
//! Planar wheel kinematics and dead reckoning for differential and three-omniwheel (Kiwi-3)
//! bases: wheel rates in, an SE(2) pose and a covariance out.
//! [`gyro_yaw`] takes a wheel odometry's heading from a gyro about gravity.
//!
//! Deliberately free of any middleware — no transport, no payload types, no hardware — so the
//! maths can be read and tested without a robot attached. Reading the wheels and publishing the
//! estimate is the caller's job.
//!
//! # Conventions, fixed for the whole crate
//!
//! Body frame: x forward, y **left**, z up; `wz` CCW-positive. A wheel angle `phi_i` is measured
//! from the body x-axis to the wheel's **position** vector `p_i = R_base * (cos phi_i, sin phi_i)`;
//! the drive direction is the CCW tangential `(-sin phi_i, cos phi_i)`. `omega_i > 0` means the
//! rim moves along that tangential at `r_wheel * omega_i`.
//!
//! Angular unit is **rad/s only**. Sources that speak deg/s convert at their own boundary.
//!
//! The [`Kiwi3Geometry::lekiwi_reference`] angles `[150, -90, 30]` deg are lerobot's lekiwi
//! DRIVE-direction angles; as POSITION angles they describe a base rotated 90 deg from lerobot's
//! layout (lerobot-equivalent position angles: `[60, 180, -60]`). Harmless for synthesised ticks,
//! since IK and FK share one matrix; check the angles against your own base before you read real
//! encoders. Hence: config, never constants.
//!
//! Kiwi dead reckoning is structurally bad laterally (rollers freewheel), so the integrator's
//! covariance is anisotropic and distance-proportional; the trustworthy output is `moving`.
//!
//! # glam
//!
//! Not for speed but for its types and matrix algebra. **Double precision
//! only** — this is cumulative dead reckoning and the error never washes out, so `Vec2`, `Mat3`
//! and friends must not appear.
//!
//! **glam is COLUMN-major** while every matrix here is written one ROW per wheel or per state
//! variable. Exactly one place bridges that, `kiwi3::mat3_from_rows`, and each converted matrix
//! is pinned by a test that fails under transposition:
//! `wheel_matrix_rows_are_one_per_wheel`, `forward_matrix_matches_closed_form`, and — for the
//! `DMat3::from_rotation_z` in `odom::propagate_cov`, which is not built that way —
//! `body_frame_noise_is_rotated_into_the_world_at_a_non_zero_heading` and
//! `heading_variance_inflates_cross_track_position_variance`.

#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]

pub use nav_core::{Pose2, Twist2, wrap_pi};

pub mod diff_drive;
pub mod gyro_yaw;
pub mod kiwi3;
pub mod odom;

pub use diff_drive::{DiffDriveGeometry, DiffDriveKinematics, ServoConvention};
pub use gyro_yaw::{
    FusedOdom, FuserState, GravityYaw, GravityYawConfig, GyroFuseConfig, GyroYawFuser,
    GyroYawSample, HeadingSource, WheelsWhy,
};
pub use kiwi3::{Kiwi3Geometry, Kiwi3Kinematics};
// `EPOCH_FLOOR_NS` is part of the same contract: `OdomError::NotEpochStamped` names it, and a
// producer deciding which clock to stamp with is the caller who has to read it.
pub use odom::{
    AnyIntegrator, AnyIntegratorState, CovParams, EPOCH_FLOOR_NS, IntegratorState, Model,
    OdomConfig, OdomError, TickIntegrator, WheelOdom, planar_covariance_6x6,
};

/// A wheel model the tick integrator can run: `N` wheel rates in rad/s <-> one body twist. Only
/// the two maps; covariance policy stays in [`odom::CovParams`] (config, never constants).
///
/// # Channel order — the ONE rule, stated here and only here
///
/// Wheel ORDER inside the `N`-array is the order the model DOCUMENTS, and nothing between a tick
/// source and this trait reorders channels — any swap on the way is a robot whose odometry turns
/// the other way.
///
/// * [`Kiwi3Kinematics`]: the order of `Kiwi3Geometry::wheel_angles_rad`.
/// * [`DiffDriveKinematics`]: `[left, right]`.
///
/// # Example
///
/// ```
/// use nav_odometry::{
///     DiffDriveGeometry, DiffDriveKinematics, Kinematics, Kiwi3Geometry, Kiwi3Kinematics,
/// };
///
/// // Kiwi-3: the order of `Kiwi3Geometry::wheel_angles_rad`. Equal positive
/// // rates on all three are a pure CCW spin, whatever the angles are.
/// let kiwi = Kiwi3Kinematics::new(Kiwi3Geometry::lekiwi_reference()).expect("regular geometry");
/// let t = kiwi.body_twist([1.0, 1.0, 1.0]);
/// assert!(t.wz > 0.0);
/// assert!(t.vx.abs() < 1e-12 && t.vy.abs() < 1e-12);
///
/// // Differential: `[left, right]`.
/// let diff = DiffDriveKinematics::new(DiffDriveGeometry {
///     wheel_radius_m: 0.05,
///     track_width_m: 0.40,
/// })
/// .expect("both dimensions positive");
/// assert!(diff.body_twist([0.0, 1.0]).wz > 0.0, "the right wheel alone turns left (CCW)");
/// assert!(
///     diff.body_twist([1.0, 0.0]).wz < 0.0,
///     "the channels swapped is a base that turns the other way"
/// );
/// ```
pub trait Kinematics<const N: usize> {
    /// Forward kinematics: wheel rates (rad/s) -> body twist.
    fn body_twist(&self, omega: [f64; N]) -> Twist2;

    /// Inverse kinematics: body twist -> wheel rates (rad/s).
    fn wheel_speeds(&self, t: Twist2) -> [f64; N];
}

/// Geometry rejected at construction — bad radii or a singular wheel matrix. Raised by both
/// models and by [`ServoConvention::new`], hence its place beside the [`Kinematics`] trait.
#[derive(Debug, thiserror::Error)]
pub enum KinematicsError {
    /// A quantity that must be strictly positive and finite was not: a radius, a tick scale, a
    /// speed cap. `what` is what makes it actionable.
    #[error("{what} must be positive, got {value}")]
    NonPositiveValue {
        /// Which quantity.
        what: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// The wheel angles make the 3x3 wheel matrix (near-)singular — e.g. two coincident wheels.
    #[error("wheel geometry is degenerate: |det| = {det:e} of the wheel matrix")]
    DegenerateGeometry {
        /// Determinant of the near-singular wheel matrix.
        det: f64,
    },
}

/// Encoder ticks per radian of wheel rotation: the ONE conversion the integrator, the servo
/// command scaling and the synthetic encoders share, so the two directions cannot drift apart.
///
/// # Example
///
/// ```
/// // A 12-bit encoder counts 4096 ticks per revolution, so a radian is 4096 / 2pi of them.
/// let tpr = nav_odometry::ticks_per_rad(4096);
/// assert!((tpr * std::f64::consts::TAU - 4096.0).abs() < 1e-9);
/// ```
pub fn ticks_per_rad(ticks_per_rev: u32) -> f64 {
    f64::from(ticks_per_rev) / std::f64::consts::TAU
}

#[cfg(test)]
mod tests {
    use super::ticks_per_rad;

    // A radian is `ticks_per_rev / 2 pi` ticks: the conversion every tick <-> angle site hangs on.
    #[test]
    fn ticks_per_rad_is_a_turn_over_two_pi() {
        let tpr = ticks_per_rad(4096);
        assert!((tpr * std::f64::consts::TAU - 4096.0).abs() < 1e-9);
        assert!((ticks_per_rad(1) - 1.0 / std::f64::consts::TAU).abs() < 1e-15);
    }
}
