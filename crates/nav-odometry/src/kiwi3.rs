//! Kiwi-3 kinematics: wheel speeds <-> body twist.
//!
//! The forward matrix is the numeric inverse of the assembled inverse-kinematics matrix, NOT the
//! textbook closed form: the closed form is only valid for exactly 120-deg-spaced angles, and the
//! angles are config a user can edit.

use crate::{Kinematics, KinematicsError, Twist2};

use glam::{DMat3, DVec3};

/// Base geometry. All fields are config, and there is deliberately no `Default`: nothing hands
/// these numbers out unasked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kiwi3Geometry {
    /// Angle from body x-axis to each wheel's POSITION vector, radians, one per wheel in
    /// channel order.
    pub wheel_angles_rad: [f64; 3],
    /// Wheel radius, metres.
    pub wheel_radius_m: f64,
    /// Wheel-contact circle radius, metres.
    pub base_radius_m: f64,
}

impl Kiwi3Geometry {
    /// LEROBOT's published LeKiwi numbers — not a default, and not known to describe YOUR base:
    /// the crate docs record that they are drive-direction angles used as position angles, i.e. a
    /// base rotated 90 degrees from lerobot's layout. Call it deliberately, or measure your base.
    pub fn lekiwi_reference() -> Self {
        Self {
            wheel_angles_rad: [
                150f64.to_radians(),
                (-90f64).to_radians(),
                30f64.to_radians(),
            ],
            wheel_radius_m: 0.05,
            base_radius_m: 0.125,
        }
    }
}

/// Precomputed IK/FK matrices for one geometry.
#[derive(Clone, Copy, Debug)]
pub struct Kiwi3Kinematics {
    geom: Kiwi3Geometry,
    /// omega = w * [vx, vy, wz]^T ; ROW i = [-sin(phi_i), cos(phi_i), R] / r, one row per wheel
    /// in `wheel_angles_rad` order. glam stores COLUMNS, so this is built through
    /// `mat3_from_rows` and nowhere else.
    w: DMat3,
    /// [vx, vy, wz]^T = f * omega ; numeric inverse of `w`.
    f: DMat3,
}

impl Kiwi3Kinematics {
    /// Validates the geometry and precomputes the IK/FK matrices.
    pub fn new(geom: Kiwi3Geometry) -> Result<Self, KinematicsError> {
        for (what, value) in [
            ("wheel_radius_m", geom.wheel_radius_m),
            ("base_radius_m", geom.base_radius_m),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(KinematicsError::NonPositiveValue { what, value });
            }
        }
        let r = geom.wheel_radius_m;
        let big_r = geom.base_radius_m;
        let mut rows = [[0.0; 3]; 3];
        for (row, phi) in rows.iter_mut().zip(geom.wheel_angles_rad) {
            let (s, c) = phi.sin_cos();
            *row = [-s / r, c / r, big_r / r];
        }
        // Relative singularity test (Hadamard bound) so the threshold is scale-free in r and R.
        let hadamard: f64 = rows
            .iter()
            .map(|row| row.iter().map(|v| v * v).sum::<f64>().sqrt())
            .product();
        let w = mat3_from_rows(rows);
        let det = w.determinant();
        if det.abs() <= 1e-9 * hadamard {
            return Err(KinematicsError::DegenerateGeometry { det });
        }
        Ok(Self {
            geom,
            w,
            f: w.inverse(),
        })
    }

    /// The geometry these matrices were built from.
    pub fn geometry(&self) -> &Kiwi3Geometry {
        &self.geom
    }
}

/// Wheel order is the order of `Kiwi3Geometry::wheel_angles_rad`; the order
/// rule itself is on the [`Kinematics`] trait.
impl Kinematics<3> for Kiwi3Kinematics {
    /// Forward kinematics: wheel speeds (rad/s) -> body twist.
    fn body_twist(&self, omega: [f64; 3]) -> Twist2 {
        let v = self.f * DVec3::from_array(omega);
        Twist2 {
            vx: v.x,
            vy: v.y,
            wz: v.z,
        }
    }

    /// Inverse kinematics: body twist -> wheel speeds, rad/s. Used by the mock.
    fn wheel_speeds(&self, t: Twist2) -> [f64; 3] {
        (self.w * DVec3::new(t.vx, t.vy, t.wz)).to_array()
    }
}

/// Builds a [`DMat3`] from ROWS — the one place row-major meets column-major in this crate.
///
/// `DMat3::from_cols_array_2d` reads each inner array as a COLUMN, so feeding it rows silently
/// yields the transpose: for the wheel matrix that is a robot that drives sideways when told to
/// spin, with every magnitude still plausible. `wheel_matrix_rows_are_one_per_wheel` and
/// `forward_matrix_matches_closed_form` both fail if this transpose is dropped.
pub(crate) fn mat3_from_rows(rows: [[f64; 3]; 3]) -> DMat3 {
    DMat3::from_cols_array_2d(&rows).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_kin() -> Kiwi3Kinematics {
        Kiwi3Kinematics::new(Kiwi3Geometry::lekiwi_reference())
            .expect("default geometry is regular")
    }

    fn assert_close(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            (got - want).abs() <= tol,
            "{what}: got {got}, want {want} (tol {tol})"
        );
    }

    /// Sign gate: pure +wz (CCW) must give three EQUAL POSITIVE speeds R*wz/r.
    #[test]
    fn pure_yaw_gives_equal_positive_wheel_speeds() {
        let w = default_kin().wheel_speeds(Twist2::new(0.0, 0.0, 0.5));
        for (i, wi) in w.iter().enumerate() {
            assert_close(*wi, 1.25, 1e-12, &format!("wheel {i}")); // 0.125*0.5/0.05
        }
    }

    /// Sign gate: pure +vx gives omega proportional to -sin(phi_i) = [-0.5, 1, -0.5]*vx/r.
    /// [-0.866, 0, 0.866]*vx/r instead means drive-angle convention with position numbers.
    #[test]
    fn pure_forward_wheel_speeds_match_reference() {
        let w = default_kin().wheel_speeds(Twist2::new(0.2, 0.0, 0.0));
        for (got, want) in w.iter().zip([-2.0, 4.0, -2.0]) {
            assert_close(*got, want, 1e-12, "pure vx wheel speed");
        }
    }

    /// The quarter-arc twist from the analytic ground-truth table.
    #[test]
    fn arc_twist_wheel_speeds_match_reference() {
        let w = default_kin().wheel_speeds(Twist2::new(0.2, 0.0, 0.2));
        for (got, want) in w.iter().zip([-1.5, 4.5, -1.5]) {
            assert_close(*got, want, 1e-12, "arc wheel speed");
        }
    }

    /// LAYOUT GATE. Row `i` of the wheel matrix must be `[-sin(phi_i), cos(phi_i), R] / r`.
    /// Transposed it is still regular, still invertible, still round-trips through FK, and
    /// completely wrong — so this reads the storage directly.
    #[test]
    fn wheel_matrix_rows_are_one_per_wheel() {
        let kin = default_kin();
        let g = Kiwi3Geometry::lekiwi_reference();
        let r = g.wheel_radius_m;
        for (i, phi) in g.wheel_angles_rad.into_iter().enumerate() {
            let (sin, cos) = phi.sin_cos();
            let row = kin.w.row(i);
            assert_close(row.x, -sin / r, 1e-12, &format!("W row {i} col 0 (-sin/r)"));
            assert_close(row.y, cos / r, 1e-12, &format!("W row {i} col 1 (cos/r)"));
            assert_close(
                row.z,
                g.base_radius_m / r,
                1e-12,
                &format!("W row {i} col 2 (R/r)"),
            );
        }
        // The gate above only has teeth if W is asymmetric.
        assert!(
            kin.w != kin.w.transpose(),
            "W must not be symmetric, or the row/column gate proves nothing"
        );
    }

    /// LAYOUT GATE. The numerically inverted forward matrix must match the closed form for
    /// 120-deg-spaced angles. `want` is NOT symmetric, so a transposed `F` fails immediately.
    #[test]
    fn forward_matrix_matches_closed_form() {
        let kin = default_kin();
        let want = [
            [-1.0 / 60.0, 1.0 / 30.0, -1.0 / 60.0],
            [-0.028_867_513_459_481_29, 0.0, 0.028_867_513_459_481_29],
            [2.0 / 15.0, 2.0 / 15.0, 2.0 / 15.0],
        ];
        for (i, wrow) in want.into_iter().enumerate() {
            let grow = kin.f.row(i);
            for (g, w) in grow.to_array().into_iter().zip(wrow) {
                assert_close(g, w, 1e-12, &format!("F row {i}"));
            }
        }
    }

    /// FK is the exact inverse of IK for arbitrary twists.
    #[test]
    fn fk_inverts_ik_exactly() {
        let kin = default_kin();
        for t in [
            Twist2::new(0.2, 0.0, 0.0),
            Twist2::new(0.0, -0.13, 0.0),
            Twist2::new(0.0, 0.0, 0.7),
            Twist2::new(-0.11, 0.31, -1.7),
        ] {
            let back = kin.body_twist(kin.wheel_speeds(t));
            assert_close(back.vx, t.vx, 1e-12, "vx");
            assert_close(back.vy, t.vy, 1e-12, "vy");
            assert_close(back.wz, t.wz, 1e-12, "wz");
        }
    }

    /// Numeric inversion is what makes non-120-spaced angles work: the closed form produces
    /// garbage for them, silently.
    #[test]
    fn non_uniform_angles_still_round_trip() {
        let kin = Kiwi3Kinematics::new(Kiwi3Geometry {
            wheel_angles_rad: [10f64.to_radians(), 100f64.to_radians(), 250f64.to_radians()],
            ..Kiwi3Geometry::lekiwi_reference()
        })
        .expect("regular, just not uniform");
        let t = Twist2::new(0.15, -0.07, 0.4);
        let back = kin.body_twist(kin.wheel_speeds(t));
        assert_close(back.vx, t.vx, 1e-12, "vx");
        assert_close(back.vy, t.vy, 1e-12, "vy");
        assert_close(back.wz, t.wz, 1e-12, "wz");
    }

    /// Coincident wheels must be refused, not silently inverted into garbage.
    #[test]
    fn coincident_wheels_are_degenerate() {
        let err = Kiwi3Kinematics::new(Kiwi3Geometry {
            wheel_angles_rad: [0.3, 0.3, 2.0],
            ..Kiwi3Geometry::lekiwi_reference()
        })
        .expect_err("two wheels at the same angle");
        assert!(
            matches!(err, KinematicsError::DegenerateGeometry { .. }),
            "{err}"
        );
    }

    #[test]
    fn non_positive_radius_is_refused() {
        let err = Kiwi3Kinematics::new(Kiwi3Geometry {
            wheel_radius_m: 0.0,
            ..Kiwi3Geometry::lekiwi_reference()
        })
        .expect_err("zero radius");
        assert!(
            matches!(err, KinematicsError::NonPositiveValue { .. }),
            "{err}"
        );
    }
}
