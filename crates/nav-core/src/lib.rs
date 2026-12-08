#![doc = include_str!("../README.md")]
//!
//! ## API map
//!
//! The vocabulary the navigation crates share: the SE(2) [`Pose2`], the body [`Twist2`], the
//! exact exponential step between them, [`wrap_pi`], the row-major [`Grid`] and the grid cell
//! encoding ([`cells`]).
//!
//! Only glam (double precision), so wheel dead reckoning and the map can both sit on it. The
//! optional `serde` feature derives `Serialize` and `Deserialize` on the three data types.

#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]

use glam::{DAffine2, DVec2};

mod grid;

pub use grid::Grid;

/// A planar body twist: velocities in the body frame, `wz` in rad/s CCW.
///
/// Named scalars and NOT a `DVec3`: two components are m/s and one is rad/s, so `twist.length()`
/// would be meaningless.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Twist2 {
    /// Forward, m/s.
    pub vx: f64,
    /// Left, m/s.
    pub vy: f64,
    /// Yaw rate, rad/s.
    pub wz: f64,
}

impl Twist2 {
    /// Body twist from components (vx forward, vy left, wz CCW).
    pub const fn new(vx: f64, vy: f64, wz: f64) -> Self {
        Self { vx, vy, wz }
    }
}

/// An SE(2) pose in the odom frame. `theta_rad` wrapped to `(-pi, pi]`, which downstream heading
/// comparisons rely on and a rotation matrix would lose.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pose2 {
    /// Metres, odom frame.
    pub x_m: f64,
    /// Metres, odom frame.
    pub y_m: f64,
    /// Radians, wrapped to `(-pi, pi]`.
    pub theta_rad: f64,
}

// Euler (`pose += R(theta) * v * dt`) is forbidden: an arc integrated with Euler does not close,
// and the analytic asserts downstream would need tolerances sloppy enough to hide real sign bugs.
// With the exponential the step count is irrelevant (group property), so tolerances stay tight.

/// Below this |dtheta| the sin/(wz) forms lose digits; the Taylor forms are exact to ~1e-24
/// there. The switch is on |dtheta| = |wz*dt|, NOT |wz|: a tiny wz with a huge dt is well
/// out of the small-angle regime.
const SMALL_DTHETA: f64 = 1e-6;

impl Twist2 {
    /// Displacement in the body frame at the START of the step: `(dx_b, dy_b, dtheta)`.
    ///
    /// The `(a, b)` pair is the SE(2) exponential's `V` matrix, kept scalar so no column-major
    /// construction can hide a transpose. Pinned by `quarter_arc_hits_one_one`. Returns a triple
    /// because the covariance Jacobian needs the components separately.
    pub fn body_displacement(self, dt: f64) -> (f64, f64, f64) {
        let dtheta = self.wz * dt;
        let (a, b) = if dtheta.abs() > SMALL_DTHETA {
            (dtheta.sin() / self.wz, (1.0 - dtheta.cos()) / self.wz)
        } else {
            (
                dt * (1.0 - dtheta * dtheta / 6.0),
                dt * (dtheta / 2.0 - dtheta.powi(3) / 24.0),
            )
        };
        (a * self.vx - b * self.vy, b * self.vx + a * self.vy, dtheta)
    }
}

impl Pose2 {
    /// Applies a body-frame displacement. Rotation uses the PRE-step theta; theta is wrapped.
    /// `quarter_arc_hits_one_one` is the transposition gate — transposed, the CCW quarter arc
    /// ends at `(1, -1)`, every magnitude still right.
    pub fn shifted(self, dx_b: f64, dy_b: f64, dtheta: f64) -> Self {
        let body_to_world =
            DAffine2::from_angle_translation(self.theta_rad, DVec2::new(self.x_m, self.y_m));
        let world = body_to_world.transform_point2(DVec2::new(dx_b, dy_b));
        Self {
            x_m: world.x,
            y_m: world.y,
            theta_rad: wrap_pi(self.theta_rad + dtheta),
        }
    }

    /// One exact step of a constant body twist over `dt`.
    ///
    /// # Example
    ///
    /// A counter-clockwise quarter arc of radius 1 m, in ONE step, landing exactly on
    /// `(1, 1, pi/2)` — which an Euler increment would not.
    ///
    /// ```
    /// use nav_core::{Pose2, Twist2};
    ///
    /// let quarter_turn = std::f64::consts::FRAC_PI_2;
    /// // 0.2 m/s forward while yawing at 0.2 rad/s: radius = vx / wz = 1 m.
    /// let p = Pose2::default().stepped(Twist2::new(0.2, 0.0, 0.2), quarter_turn / 0.2);
    /// assert!((p.x_m - 1.0).abs() < 1e-12);
    /// assert!((p.y_m - 1.0).abs() < 1e-12);
    /// assert!((p.theta_rad - quarter_turn).abs() < 1e-12);
    /// ```
    pub fn stepped(self, twist: Twist2, dt: f64) -> Self {
        let (dx_b, dy_b, dtheta) = twist.body_displacement(dt);
        self.shifted(dx_b, dy_b, dtheta)
    }
}

/// Frame algebra: a pose read as the transform from its own frame to its parent's.
impl Pose2 {
    /// The identity: the origin, facing +x.
    pub const IDENTITY: Pose2 = Pose2 {
        x_m: 0.0,
        y_m: 0.0,
        theta_rad: 0.0,
    };

    /// `self * rhs`: `rhs`, given in `self`'s frame, expressed in `self`'s parent frame.
    ///
    /// ```
    /// use nav_core::Pose2;
    ///
    /// let a = Pose2 { x_m: 1.0, y_m: 2.0, theta_rad: std::f64::consts::FRAC_PI_2 };
    /// let b = a.compose(Pose2 { x_m: 1.0, y_m: 0.0, theta_rad: 0.0 });
    /// assert!((b.x_m - 1.0).abs() < 1e-12 && (b.y_m - 3.0).abs() < 1e-12);
    /// ```
    pub fn compose(self, rhs: Pose2) -> Pose2 {
        let (s, c) = self.theta_rad.sin_cos();
        Pose2 {
            x_m: self.x_m + c * rhs.x_m - s * rhs.y_m,
            y_m: self.y_m + s * rhs.x_m + c * rhs.y_m,
            theta_rad: wrap_pi(self.theta_rad + rhs.theta_rad),
        }
    }

    /// The pose that undoes `self`: `self.compose(self.inverse())` is the identity.
    pub fn inverse(self) -> Pose2 {
        let (s, c) = self.theta_rad.sin_cos();
        Pose2 {
            x_m: -(c * self.x_m + s * self.y_m),
            y_m: s * self.x_m - c * self.y_m,
            theta_rad: wrap_pi(-self.theta_rad),
        }
    }

    /// `to` as seen from `self`: `self.inverse().compose(to)`.
    pub fn between(self, to: Pose2) -> Pose2 {
        self.inverse().compose(to)
    }

    /// The point `(x, y)`, given in `self`'s frame, in the parent frame.
    pub fn apply(self, x: f64, y: f64) -> (f64, f64) {
        let (s, c) = self.theta_rad.sin_cos();
        (self.x_m + c * x - s * y, self.y_m + s * x + c * y)
    }
}

/// Wraps an angle to `(-pi, pi]`.
pub fn wrap_pi(a: f64) -> f64 {
    let mut r = a % std::f64::consts::TAU;
    if r > std::f64::consts::PI {
        r -= std::f64::consts::TAU;
    } else if r <= -std::f64::consts::PI {
        r += std::f64::consts::TAU;
    }
    r
}

impl From<[f64; 3]> for Pose2 {
    /// `[x, y, heading]`, in field order.
    fn from([x_m, y_m, theta_rad]: [f64; 3]) -> Self {
        Self {
            x_m,
            y_m,
            theta_rad,
        }
    }
}

/// Grid cell encoding: the signed log-odds bytes a grid carries and the three predicates on them
/// the navigation code reads. Values are frozen: map writers encode cells with the same numbers.
pub mod cells {
    /// A cell nothing has ever observed. **Distinct from a cell observed to be 50/50**, which is
    /// logit `0`: "I have looked and cannot tell" is not "I have never looked", and a nav stack
    /// that confuses them drives into the second one.
    ///
    /// `i8::MIN`, with [`GRID_LOGIT_CLAMP`] one short of `-127` so there is a dead value between
    /// the most-free logit and this sentinel.
    pub const GRID_UNKNOWN: i8 = i8::MIN;

    /// Largest magnitude a stored logit may reach: +/-2.0 log-odds at 63 stored units per
    /// log-odd, p ~ 0.88 / 0.12.
    pub const GRID_LOGIT_CLAMP: i8 = 126;

    /// The least-free known value a cleared cell is written with (the base's own footprint, or a
    /// cell a map writer freed without a ray). A threshold stricter than it makes cleared cells
    /// unknown.
    pub const CLEARED_LOGIT: i8 = -1;

    /// Whether a stored logit says occupied: above 50/50.
    pub fn is_occupied(c: i8) -> bool {
        // The sentinel is negative, so `> 0` already excludes it.
        c > 0
    }
}

#[cfg(test)]
mod exp_tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    fn assert_close(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            (got - want).abs() <= tol,
            "{what}: got {got}, want {want} (tol {tol})"
        );
    }

    fn integrate(twist: Twist2, total: f64, steps: usize) -> Pose2 {
        let dt = total / steps as f64;
        (0..steps).fold(Pose2::default(), |p, _| p.stepped(twist, dt))
    }

    /// Ground truth A: 0.2 m/s forward for 10 s = exactly 2 m, whatever the step count.
    #[test]
    fn straight_line_integrates_to_exactly_two_metres() {
        let p = integrate(Twist2::new(0.2, 0.0, 0.0), 10.0, 1237);
        assert_close(p.x_m, 2.0, 1e-9, "x");
        assert_close(p.y_m, 0.0, 1e-9, "y");
        assert_close(p.theta_rad, 0.0, 1e-9, "theta");
    }

    /// Ground truth B: a full 2*pi in-place turn returns to heading 0; position is STRUCTURALLY
    /// zero, so its tolerance is tighter.
    #[test]
    fn full_in_place_turn_returns_to_zero_heading() {
        let p = integrate(Twist2::new(0.0, 0.0, 0.5), 4.0 * PI, 1237);
        assert_close(p.x_m, 0.0, 1e-9, "x");
        assert_close(p.y_m, 0.0, 1e-9, "y");
        assert_close(wrap_pi(p.theta_rad), 0.0, 1e-6, "theta mod 2pi");
    }

    /// Ground truth C: quarter arc of radius 1 m CCW ends at (1, 1, pi/2); chord = sqrt(2).
    #[test]
    fn quarter_arc_hits_one_one() {
        let p = integrate(Twist2::new(0.2, 0.0, 0.2), 2.5 * PI, 1237);
        assert_close(p.x_m, 1.0, 1e-6, "x");
        assert_close(p.y_m, 1.0, 1e-6, "y");
        assert_close(p.theta_rad, FRAC_PI_2, 1e-6, "theta");
        assert_close(p.x_m.hypot(p.y_m), 2f64.sqrt(), 1e-6, "chord");
    }

    /// The group property that makes the step count irrelevant: N steps of a constant twist
    /// equal one step of the whole interval.
    #[test]
    fn many_steps_equal_one_step() {
        let twist = Twist2::new(0.17, -0.05, 0.31);
        let total = 3.7;
        let many = integrate(twist, total, 997);
        let one = Pose2::default().stepped(twist, total);
        assert_close(many.x_m, one.x_m, 1e-12, "x");
        assert_close(many.y_m, one.y_m, 1e-12, "y");
        assert_close(many.theta_rad, one.theta_rad, 1e-12, "theta");
    }

    /// Both branches agree with a high-order series reference at the switch point. The reference
    /// is NOT the closed form in f64: `(1 - cos(1e-6))/wz` cancels catastrophically there
    /// (~1e-10), which is why the Taylor branch exists.
    #[test]
    fn small_angle_branch_is_continuous_and_exact_at_zero() {
        let dt = 1.0;
        for (wz, tol) in [(SMALL_DTHETA * 0.999, 1e-15), (SMALL_DTHETA * 1.001, 1e-9)] {
            let (dx, dy, _) = Twist2::new(1.0, 0.5, wz).body_displacement(dt);
            let x = wz * dt;
            let a = dt * (1.0 - x * x / 6.0 + x.powi(4) / 120.0);
            let b = dt * (x / 2.0 - x.powi(3) / 24.0 + x.powi(5) / 720.0);
            assert_close(dx, a * 1.0 - b * 0.5, tol, "dx near switch");
            assert_close(dy, b * 1.0 + a * 0.5, tol, "dy near switch");
        }
        let (dx, dy, dtheta) = Twist2::new(0.3, -0.2, 0.0).body_displacement(2.0);
        assert_eq!(
            (dx, dy, dtheta),
            (0.6, -0.4, 0.0),
            "wz = 0 is pure translation"
        );
    }

    /// LAYOUT GATE for the `DAffine2` in [`Pose2::shifted`]. At heading +90 deg a body step
    /// STRAIGHT AHEAD must move along world **+y** and a step to the body LEFT along world
    /// **-x**; a transposed rotation sends the first to -y and the second to +x.
    #[test]
    fn body_step_at_ninety_degrees_goes_along_world_y() {
        let at90 = |dx, dy| {
            Pose2 {
                x_m: 0.0,
                y_m: 0.0,
                theta_rad: FRAC_PI_2,
            }
            .shifted(dx, dy, 0.0)
        };
        let fwd = at90(1.0, 0.0);
        assert_close(fwd.x_m, 0.0, 1e-15, "forward at +90 deg: x");
        assert_close(fwd.y_m, 1.0, 1e-15, "forward at +90 deg is world +y");
        let left = at90(0.0, 1.0);
        assert_close(left.x_m, -1.0, 1e-15, "body left at +90 deg is world -x");
        assert_close(left.y_m, 0.0, 1e-15, "body left at +90 deg: y");

        // Translation is applied AFTER the rotation, not rotated with it.
        let offset = Pose2 {
            x_m: 3.0,
            y_m: -2.0,
            theta_rad: FRAC_PI_2,
        }
        .shifted(1.0, 0.0, 0.0);
        assert_close(offset.x_m, 3.0, 1e-15, "offset x is carried, not rotated");
        assert_close(offset.y_m, -1.0, 1e-15, "offset y + 1");
    }

    #[test]
    fn wrap_pi_lands_in_half_open_interval() {
        assert_close(wrap_pi(PI), PI, 0.0, "+pi stays");
        assert_close(wrap_pi(-PI), PI, 0.0, "-pi wraps to +pi");
        assert_close(wrap_pi(TAU + 0.25), 0.25, 1e-12, "2pi + x");
        assert_close(wrap_pi(-TAU - 0.25), -0.25, 1e-12, "-2pi - x");
        assert_close(wrap_pi(3.0 * PI), PI, 1e-12, "3pi");
        assert_close(wrap_pi(-7.0), -7.0 + TAU, 1e-12, "-7");
    }

    /// The `rem_euclid` form of the wrap: the two must agree, the cut included.
    fn rem_euclid_wrap(a: f64) -> f64 {
        let r = a.rem_euclid(TAU);
        if r > PI { r - TAU } else { r }
    }

    /// Poses over +-50 m and +-500 rad from a fixed LCG, so a failure reproduces.
    fn seeded_poses(n: usize) -> Vec<Pose2> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut draw = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        (0..n)
            .map(|_| Pose2 {
                x_m: draw() * 100.0,
                y_m: draw() * 100.0,
                theta_rad: draw() * 1000.0,
            })
            .collect()
    }

    fn assert_pose(got: Pose2, want: Pose2, tol: f64, what: &str) {
        assert_close(got.x_m, want.x_m, tol, what);
        assert_close(got.y_m, want.y_m, tol, what);
        assert_close(wrap_pi(got.theta_rad - want.theta_rad), 0.0, tol, "heading");
    }

    #[test]
    fn a_pose_and_its_inverse_compose_to_the_identity() {
        for a in seeded_poses(1000) {
            assert_pose(a.compose(a.inverse()), Pose2::IDENTITY, 1e-9, "a * a^-1");
            assert_pose(a.inverse().compose(a), Pose2::IDENTITY, 1e-9, "a^-1 * a");
        }
    }

    #[test]
    fn between_is_what_takes_one_pose_to_the_other() {
        let ps = seeded_poses(1000);
        for w in ps.windows(2) {
            let (a, b) = (w[0], w[1]);
            assert_pose(a.compose(a.between(b)), b, 1e-9, "a * (a -> b)");
        }
    }

    #[test]
    fn composition_is_associative() {
        let ps = seeded_poses(1002);
        for w in ps.windows(3) {
            let (a, b, c) = (w[0], w[1], w[2]);
            assert_pose(
                a.compose(b).compose(c),
                a.compose(b.compose(c)),
                1e-6,
                "(a*b)*c",
            );
        }
    }

    #[test]
    fn between_across_the_branch_cut_is_a_short_turn() {
        let deg = PI / 180.0;
        let a = Pose2 {
            x_m: 0.0,
            y_m: 0.0,
            theta_rad: 179.0 * deg,
        };
        let b = Pose2 {
            theta_rad: -179.0 * deg,
            ..a
        };
        let d = a.between(b);
        assert_close(d.theta_rad, 2.0 * deg, 1e-12, "+2 deg turn");
        assert_close(d.x_m.hypot(d.y_m), 0.0, 1e-12, "no offset");
    }

    #[test]
    fn the_identity_changes_nothing_but_the_wrap() {
        for a in seeded_poses(200) {
            let wrapped = Pose2 {
                theta_rad: wrap_pi(a.theta_rad),
                ..a
            };
            assert_eq!(Pose2::IDENTITY.compose(a).theta_rad, wrapped.theta_rad);
            assert_pose(Pose2::IDENTITY.compose(a), wrapped, 1e-12, "I * a");
            assert_pose(a.compose(Pose2::IDENTITY), wrapped, 1e-12, "a * I");
        }
    }

    #[test]
    fn apply_moves_a_point_as_compose_moves_a_pose() {
        for a in seeded_poses(200) {
            let (x, y) = a.apply(0.7, -1.3);
            let p = a.compose(Pose2 {
                x_m: 0.7,
                y_m: -1.3,
                theta_rad: 0.0,
            });
            assert_close(x, p.x_m, 1e-12, "x");
            assert_close(y, p.y_m, 1e-12, "y");
        }
        let flat = Pose2 {
            x_m: 2.0,
            y_m: -1.0,
            theta_rad: 0.0,
        };
        assert_eq!(flat.apply(0.5, 0.25), (2.5, -0.75));
    }

    #[test]
    fn a_quarter_turned_frame_maps_its_x_onto_the_parent_y() {
        let a = Pose2 {
            x_m: 1.0,
            y_m: 2.0,
            theta_rad: FRAC_PI_2,
        };
        let p = a.compose(Pose2 {
            x_m: 1.0,
            y_m: 0.0,
            theta_rad: 0.0,
        });
        assert_close(p.x_m, 1.0, 1e-12, "x");
        assert_close(p.y_m, 3.0, 1e-12, "y");
        assert_close(p.theta_rad, FRAC_PI_2, 1e-12, "heading");
    }

    #[test]
    fn wrap_pi_agrees_with_the_rem_euclid_form() {
        let mut cases = vec![0.0, PI, -PI, TAU, -TAU, 3.0 * PI, -3.0 * PI, 1e-9, 1000.0];
        // A fixed LCG, so a failure reproduces: angles over about +-500 rad.
        let mut x = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..1000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            cases.push(((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1000.0);
        }
        for a in cases {
            let (got, want) = (wrap_pi(a), rem_euclid_wrap(a));
            assert!(
                (got - want).abs() < 1e-12,
                "wrap_pi({a}) = {got}, rem_euclid form {want}"
            );
        }
    }
}
