//! Fixtures the integration tests share.

use nav_rs::Pose2;
use nav_rs::follow::Limits;

/// A pose at `(x_m, y_m)`, heading `deg` degrees.
pub fn pose(x_m: f64, y_m: f64, deg: f64) -> Pose2 {
    Pose2 {
        x_m,
        y_m,
        theta_rad: deg.to_radians(),
    }
}

/// The test base's limits: v_max 0.2, w_max 0.5, a_lin 0.4, a_ang 1.5.
pub const LIMITS: Limits = Limits {
    v_max: 0.2,
    w_max: 0.5,
    a_lin: 0.4,
    a_ang: 1.5,
};
