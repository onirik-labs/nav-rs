//! Differential-drive kinematics: two wheel speeds <-> body twist.
//!
//! A separate model from [`crate::kiwi3`], not a Kiwi-3 with a wheel removed: a differential base
//! is non-holonomic, so `vy` is not small but STRUCTURALLY ZERO. A model that CAN report sideways
//! velocity reports one from encoder noise alone, which integrates into the pose as drift no
//! filter can tell from real motion.
//!
//! Running a 2-wheel base through Kiwi-3 is MASKED while ticks are synthesised — the mock
//! integrates a commanded twist through Kiwi-3 IK and back, and forward-of-inverse is the
//! identity — and the masking ends the moment real encoders are read: two live tick channels and
//! one dead one through a 3x3 inverse produce a `vy` that is pure fiction. A two-wheel base
//! therefore runs this model.
//!
//! # The model
//!
//! With wheel radius `r`, track width `L` (LEFT wheel centre to RIGHT wheel centre), and wheel
//! angular rates `omega_l`, `omega_r` in rad/s:
//!
//! ```text
//! vx = r * (omega_r + omega_l) / 2        forward, m/s
//! wz = r * (omega_r - omega_l) / L        yaw rate, rad/s (CCW positive)
//! vy = 0                                  by construction, not by measurement
//! ```
//!
//! and the inverse, which turns a commanded body twist into wheel rates:
//!
//! ```text
//! omega_l = (vx - wz * L / 2) / r
//! omega_r = (vx + wz * L / 2) / r
//! ```
//!
//! Sign convention matches [`Twist2`]: `vx` forward, `wz` counter-clockwise, so a positive `wz`
//! turns left and therefore the RIGHT wheel runs faster. Getting that backwards is a robot that
//! turns the wrong way while every magnitude looks right.

use crate::{Kinematics, KinematicsError, Twist2};

/// Two-wheel base geometry. Both fields are config and there is deliberately no `Default`: a
/// guessed track width scales yaw LINEARLY, so heading drifts in proportion to how wrong it is
/// while straight-line distance stays perfect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffDriveGeometry {
    /// Wheel radius, metres.
    pub wheel_radius_m: f64,
    /// Track width: distance between the two wheel contact points, metres.
    pub track_width_m: f64,
}

/// Validated differential-drive kinematics.
///
/// # Example
///
/// `vy` is structurally zero, and a counter-clockwise yaw runs the RIGHT wheel faster.
///
/// ```
/// use nav_odometry::{DiffDriveGeometry, DiffDriveKinematics, Kinematics, Twist2};
///
/// let kin = DiffDriveKinematics::new(DiffDriveGeometry {
///     wheel_radius_m: 0.05,
///     track_width_m: 0.40,
/// })
/// .expect("both dimensions positive");
///
/// // Equal wheel rates drive straight: vx = r * omega, no yaw, and no sideways component that
/// // encoder noise could later integrate into drift.
/// let t = kin.body_twist([2.0, 2.0]);
/// assert!((t.vx - 0.1).abs() < 1e-12);
/// assert_eq!(t.wz, 0.0);
/// assert_eq!(t.vy, 0.0);
///
/// // Wheel order is `[left, right]`, and a positive (CCW) yaw turns left.
/// let [left, right] = kin.wheel_speeds(Twist2::new(0.0, 0.0, 1.0));
/// assert!(right > left, "ccw yaw must run the right wheel faster");
/// ```
#[derive(Clone, Copy, Debug)]
pub struct DiffDriveKinematics {
    geom: DiffDriveGeometry,
}

impl DiffDriveKinematics {
    /// Validates the geometry. Both dimensions must be finite and positive — a zero track width
    /// divides by zero in the yaw term, and a zero radius makes every wheel speed meaningless.
    pub fn new(geom: DiffDriveGeometry) -> Result<Self, KinematicsError> {
        for (what, value) in [
            ("wheel_radius_m", geom.wheel_radius_m),
            ("track_width_m", geom.track_width_m),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(KinematicsError::NonPositiveValue { what, value });
            }
        }
        Ok(Self { geom })
    }

    /// The geometry these equations were built from.
    pub fn geometry(&self) -> &DiffDriveGeometry {
        &self.geom
    }
}

/// Wheel order is `[left, right]`; the order rule itself is on the [`Kinematics`] trait.
impl Kinematics<2> for DiffDriveKinematics {
    /// Forward kinematics: `[omega_l, omega_r]` in rad/s -> body twist.
    ///
    /// `vy` is returned as exactly `0.0`, not computed and found small.
    fn body_twist(&self, omega: [f64; 2]) -> Twist2 {
        let (l, r) = (omega[0], omega[1]);
        let radius = self.geom.wheel_radius_m;
        Twist2 {
            vx: radius * (r + l) / 2.0,
            vy: 0.0,
            wz: radius * (r - l) / self.geom.track_width_m,
        }
    }

    /// Inverse kinematics: body twist -> `[omega_l, omega_r]` in rad/s.
    ///
    /// `t.vy` is IGNORED rather than rejected: a teleop path may hand over a joystick's full
    /// twist, and the dropped component is visible in the round trip.
    fn wheel_speeds(&self, t: Twist2) -> [f64; 2] {
        let half_track = self.geom.track_width_m / 2.0;
        let radius = self.geom.wheel_radius_m;
        [
            (t.vx - t.wz * half_track) / radius,
            (t.vx + t.wz * half_track) / radius,
        ]
    }
}

/// TEST FIXTURE: a sample two-wheel base. NOT a default and nothing falls back to it.
///
/// The numbers are plausible for a small indoor base, not a calibration: the tests built on them
/// are arithmetic about the model, and changing them would silently re-baseline every one. A real
/// base must measure its own radius and track width (the track width against a gyro).
///
/// Test-only so that no caller mistakes it for a sane starting point; this crate's tests share
/// the one set.
#[cfg(test)]
pub(crate) fn test_geometry() -> DiffDriveGeometry {
    DiffDriveGeometry {
        wheel_radius_m: 0.05,
        track_width_m: 0.40,
    }
}

/// TEST FIXTURE: [`test_geometry`] as a model, for the tests that drive the forward or
/// inverse map rather than read the numbers.
#[cfg(test)]
pub(crate) fn test_kinematics() -> DiffDriveKinematics {
    DiffDriveKinematics::new(test_geometry()).expect("the test geometry is valid")
}

/// How a differential base's SERVOS are wired and counted, relative to the body frame.
///
/// Two servos facing each other across a base do not share a positive direction: on a mirrored
/// mount, right `+cmd` drives forward and left `+cmd` drives BACKWARD. The sign travels with the
/// unit conversion and the clamp because the outbound negation and the inbound one must agree.
///
/// Servo-sign arrays are ordered `[right, left]`, the servo channel order.
/// Body-sign arrays are `[left, right]`, the order [`DiffDriveKinematics`] documents.
///
/// # Example
///
/// ```
/// use nav_odometry::{DiffDriveGeometry, DiffDriveKinematics, ServoConvention, Twist2};
///
/// let kin = DiffDriveKinematics::new(DiffDriveGeometry {
///     wheel_radius_m: 0.05,
///     track_width_m: 0.40,
/// })
/// .expect("both dimensions positive");
/// // A 12-bit encoder counts 4096 ticks per revolution; cap each wheel at 1500 steps/s; and the
/// // left servo is mounted mirrored, so its positive direction opposes the body's.
/// let conv = ServoConvention::new(4096, 1500, true).expect("a valid wiring");
///
/// // Driving straight forward, in SERVO sign and `[right, left]` order: equal and OPPOSITE.
/// let [right, left] = conv.command(&kin, Twist2::new(0.1, 0.0, 0.0));
/// assert!(right > 0);
/// assert_eq!(left, -right, "the left servo needs -cmd to drive the body forward");
///
/// // Back in BODY sign both wheels read forward-positive, which is what the kinematics wants.
/// assert_eq!(conv.body_right_left([right, left]), [right, right]);
///
/// // Full stick is capped AFTER the IK, both wheels scaled so the turn keeps its radius.
/// let [right, _] = conv.command(&kin, Twist2::new(10.0, 0.0, 0.0));
/// assert_eq!(right, conv.max_steps_per_s());
/// ```
///
/// # Construction
///
/// Through [`new`](Self::new) only, and the fields are private, because two of the three fail
/// SILENTLY: `ticks_per_rad` is a DIVISOR at every telemetry site, so a zero or NaN puts infinite
/// joint angles on the wire, which publish, decode and render; and `max_steps_per_s` is the
/// last-line speed clamp, where a negative value makes `clamp(-max, max)` panic on an inverted
/// range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ServoConvention {
    /// Encoder steps per radian of wheel rotation.
    ticks_per_rad: f64,
    /// Per-wheel cap on commanded speed, steps/s. Applied AFTER the inverse kinematics, by
    /// scaling both wheels together, so a turn at full stick keeps its curvature.
    max_steps_per_s: i32,
    /// Whether the left servo's positive direction opposes the body's.
    negate_left: bool,
}

impl ServoConvention {
    /// Build a convention, refusing the values that fail silently downstream. `ticks_per_rev` is
    /// the servo's RESOLUTION (4096 for a 12-bit encoder); `ticks_per_rad` is derived from it.
    pub fn new(
        ticks_per_rev: u32,
        max_steps_per_s: i32,
        negate_left: bool,
    ) -> Result<Self, KinematicsError> {
        if ticks_per_rev == 0 {
            return Err(KinematicsError::NonPositiveValue {
                what: "ticks_per_rev",
                value: 0.0,
            });
        }
        if max_steps_per_s <= 0 {
            return Err(KinematicsError::NonPositiveValue {
                what: "max_steps_per_s",
                value: f64::from(max_steps_per_s),
            });
        }
        Ok(Self {
            ticks_per_rad: crate::ticks_per_rad(ticks_per_rev),
            max_steps_per_s,
            negate_left,
        })
    }

    /// Encoder steps per radian of wheel rotation. Positive and finite by construction.
    pub fn ticks_per_rad(&self) -> f64 {
        self.ticks_per_rad
    }

    /// Per-wheel cap on commanded speed, steps/s. Strictly positive by construction.
    pub fn max_steps_per_s(&self) -> i32 {
        self.max_steps_per_s
    }

    /// Whether the left servo's positive direction opposes the body's.
    pub fn negate_left(&self) -> bool {
        self.negate_left
    }

    /// Body twist to goal speeds in SERVO sign, `[right, left]`, steps/s.
    ///
    /// `vy` is dropped by the model, not here: a differential base cannot translate sideways, and
    /// [`DiffDriveKinematics::wheel_speeds`] says so in its round trip.
    ///
    /// Over the cap, BOTH wheels scale by `cap / max(|l|, |r|)`. A per-wheel clamp slows only the
    /// outer wheel: (0.15 m/s, 0.3 rad/s) on r 0.05, L 0.40 asks a 0.50 m radius and would drive
    /// 1.64 m. A non-finite component is a broken producer and commands a stop.
    pub fn command(&self, kin: &DiffDriveKinematics, twist: Twist2) -> [i32; 2] {
        if !(twist.vx.is_finite() && twist.vy.is_finite() && twist.wz.is_finite()) {
            return [0, 0];
        }
        let [left, right] = kin.wheel_speeds(twist).map(|w| w * self.ticks_per_rad);
        let (cap, peak) = (f64::from(self.max_steps_per_s), left.abs().max(right.abs()));
        let scale = if peak > cap { cap / peak } else { 1.0 };
        // Finite inputs can still overflow to inf: scale is then 0 and inf * 0 is NaN, which `as`
        // maps to 0. `as` also saturates, and the clamp bounds rounding past the cap.
        let steps = |s: f64| {
            ((s * scale).round() as i32).clamp(-self.max_steps_per_s, self.max_steps_per_s)
        };
        let left = if self.negate_left {
            steps(left).wrapping_neg()
        } else {
            steps(left)
        };
        [steps(right), left]
    }

    /// Telemetry in servo sign back to BODY sign, both wheels forward-positive — the inverse of
    /// [`command`](Self::command)'s sign handling.
    ///
    /// SIGN ONLY: the `[right, left]` order is preserved. A caller that needs the integrator's
    /// `[left, right]` swaps where it builds the payload.
    pub fn body_right_left(&self, servo: [i32; 2]) -> [i32; 2] {
        let [right, left] = servo;
        let left = if self.negate_left {
            left.wrapping_neg()
        } else {
            left
        };
        [right, left]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kin() -> DiffDriveKinematics {
        test_kinematics()
    }

    #[test]
    fn equal_wheel_speeds_drive_straight() {
        let t = kin().body_twist([2.0, 2.0]);
        let want = test_geometry().wheel_radius_m * 2.0;
        assert!((t.vx - want).abs() < 1e-12, "vx = r*omega = {}", t.vx);
        assert_eq!(t.wz, 0.0, "equal wheels cannot turn");
        assert_eq!(t.vy, 0.0);
    }

    /// The reason this model exists: no combination of wheel speeds produces sideways motion.
    #[test]
    fn no_wheel_speeds_produce_sideways_motion() {
        for (l, r) in [(0.0, 0.0), (1.0, -1.0), (-3.0, 7.5), (100.0, 0.1)] {
            assert_eq!(
                kin().body_twist([l, r]).vy,
                0.0,
                "vy must be structurally 0"
            );
        }
    }

    /// Opposite speeds spin in place: no translation, yaw only.
    #[test]
    fn opposite_wheel_speeds_spin_in_place() {
        let t = kin().body_twist([-2.0, 2.0]);
        assert!(t.vx.abs() < 1e-12, "spin must not translate, vx = {}", t.vx);
        // wz = r*(omega_r - omega_l)/L
        let g = test_geometry();
        let want = g.wheel_radius_m * 4.0 / g.track_width_m;
        assert!((t.wz - want).abs() < 1e-12, "wz = {} want {want}", t.wz);
    }

    /// A positive (CCW) yaw turns LEFT, so the RIGHT wheel must run faster. Backwards, every
    /// magnitude still looks right and the robot turns the wrong way.
    #[test]
    fn positive_yaw_runs_the_right_wheel_faster() {
        let [l, r] = kin().wheel_speeds(Twist2::new(0.0, 0.0, 1.0));
        assert!(
            r > l,
            "ccw yaw must run the right wheel faster: l = {l}, r = {r}"
        );
        assert!((l + r).abs() < 1e-12, "a pure spin must not translate");
    }

    #[test]
    fn forward_inverse_round_trips() {
        let want = Twist2::new(0.4, 0.0, 0.7);
        let got = kin().body_twist(kin().wheel_speeds(want));
        assert!((got.vx - want.vx).abs() < 1e-12);
        assert!((got.wz - want.wz).abs() < 1e-12);
    }

    /// A commanded sideways component is dropped, not smuggled into vx or wz.
    #[test]
    fn commanded_sideways_motion_is_dropped_not_smuggled() {
        let got = kin().body_twist(kin().wheel_speeds(Twist2::new(0.4, 0.9, 0.7)));
        assert_eq!(got.vy, 0.0);
        assert!((got.vx - 0.4).abs() < 1e-12, "vx must be untouched by vy");
        assert!((got.wz - 0.7).abs() < 1e-12, "wz must be untouched by vy");
    }

    #[test]
    fn degenerate_geometry_is_refused() {
        let good = test_geometry();
        for bad in [
            DiffDriveGeometry {
                wheel_radius_m: 0.0,
                ..good
            },
            DiffDriveGeometry {
                track_width_m: 0.0,
                ..good
            },
            DiffDriveGeometry {
                wheel_radius_m: f64::NAN,
                ..good
            },
        ] {
            assert!(
                DiffDriveKinematics::new(bad).is_err(),
                "{bad:?} must be refused"
            );
        }
    }
}

#[cfg(test)]
mod servo_convention_tests {
    use super::*;

    /// A mirrored wiring: 4096 steps per turn, a 1500 steps/s cap, left negated. The numbers are
    /// written out rather than imported: this crate knows nothing about any servo driver, and that
    /// is the property being preserved.
    fn conv() -> ServoConvention {
        ServoConvention::new(4096, 1500, true).expect("a valid wiring")
    }

    fn kin() -> DiffDriveKinematics {
        DiffDriveKinematics::new(test_geometry()).expect("geometry")
    }

    /// The sign path end to end: body twist -> servo command (left negated) -> a servo that
    /// integrates its own command -> telemetry -> body ticks (left negated back) -> the
    /// diff-drive forward map, which must recover the twist's signs.
    #[test]
    fn sign_path_negates_left_in_and_back_out() {
        let (c, k) = (conv(), kin());
        // Forward: right servo +, left servo -, equal magnitude.
        let fwd = c.command(&k, Twist2::new(0.1, 0.0, 0.0));
        assert!(fwd[0] > 0, "right servo drives forward with +cmd: {fwd:?}");
        assert_eq!(
            fwd[1], -fwd[0],
            "left servo needs -cmd for forward: {fwd:?}"
        );
        let expected = (0.1 / test_geometry().wheel_radius_m * c.ticks_per_rad).round() as i32;
        assert_eq!(fwd[0], expected);

        // A servo that has run that command for one second, in its own sign.
        let body = c.body_right_left([fwd[0], fwd[1]]);
        assert_eq!(
            body,
            [fwd[0], fwd[0]],
            "both wheels forward-positive once back in body sign"
        );

        // Through the model the integrator uses, which documents `[left, right]` — so the
        // caller swaps out of the servo order `[right, left]` here.
        let omega = [f64::from(body[1]), f64::from(body[0])].map(|t| t / c.ticks_per_rad);
        let t = k.body_twist(omega);
        assert!((t.vx - 0.1).abs() < 1e-3, "vx {}", t.vx);
        assert!(t.wz.abs() < 1e-9, "wz {}", t.wz);

        // CCW yaw: right wheel forward, left back in BODY sign, and the sign survives the trip.
        let body = c.body_right_left(c.command(&k, Twist2::new(0.0, 0.0, 1.0)));
        assert!(
            body[0] > 0 && body[1] < 0,
            "CCW = right forward, left back in [right, left]: {body:?}"
        );
        let omega = [f64::from(body[1]), f64::from(body[0])].map(|t| t / c.ticks_per_rad);
        let t = k.body_twist(omega);
        assert!(t.wz > 0.0, "CCW in, CCW out: {}", t.wz);
        assert!(t.vx.abs() < 1e-9);
    }

    /// The cap lands AFTER the inverse kinematics, so a turn at full stick cannot exceed it on
    /// the outer wheel.
    #[test]
    fn command_clamps_per_wheel_after_ik() {
        let (c, k) = (conv(), kin());
        let cap = c.max_steps_per_s;
        // Far above the cap on both wheels.
        assert_eq!(c.command(&k, Twist2::new(10.0, 0.0, 0.0)), [cap, -cap]);
        // Reverse, and NaN degrades to a stop rather than a panic or a saturated write.
        assert_eq!(c.command(&k, Twist2::new(-10.0, 0.0, 0.0)), [-cap, cap]);
        assert_eq!(c.command(&k, Twist2::new(f64::NAN, 0.0, 0.0)), [0, 0]);
    }

    /// A second geometry (r 0.05, L 0.40, cap 1500). (0.15 m/s, 0.3 rad/s) asks
    /// left 1173.4, right 2738.0 steps/s; scaled together that is 643 and 1500, the same 0.50 m
    /// radius. A per-wheel clamp would give 1173 and 1500, a 1.64 m radius.
    #[test]
    fn command_over_the_cap_scales_both_wheels_and_keeps_the_radius() {
        let c = conv();
        let k = DiffDriveKinematics::new(DiffDriveGeometry {
            wheel_radius_m: 0.05,
            track_width_m: 0.40,
        })
        .expect("a valid geometry");
        assert_eq!(c.command(&k, Twist2::new(0.15, 0.0, 0.3)), [1500, -643]);
        // A tighter arc: (0.1, 0.3) asks 521.5 and 2086.1, scaled to 375 and 1500.
        assert_eq!(c.command(&k, Twist2::new(0.1, 0.0, 0.3)), [1500, -375]);
    }

    /// Under the cap nothing is scaled: (0.05, 0.3) on the second geometry asks left -130.4 and
    /// right 1434.2 steps/s, which round to -130 and 1434.
    #[test]
    fn command_under_the_cap_is_unscaled() {
        let c = conv();
        let k = DiffDriveKinematics::new(DiffDriveGeometry {
            wheel_radius_m: 0.05,
            track_width_m: 0.40,
        })
        .expect("a valid geometry");
        assert_eq!(c.command(&k, Twist2::new(0.05, 0.0, 0.3)), [1434, 130]);
        assert_eq!(c.command(&k, Twist2::new(0.05, 0.0, 0.0)), [652, -652]);
    }

    /// Any non-finite component stops both wheels. Clamped per wheel, a lone +inf would drive both
    /// wheels at the cap and a mixed +-inf would put one on the cap and the other at 0 (inf - inf).
    #[test]
    fn command_with_a_non_finite_component_is_a_stop() {
        let (c, k) = (conv(), kin());
        for t in [
            Twist2::new(f64::INFINITY, 0.0, f64::NEG_INFINITY),
            Twist2::new(f64::INFINITY, 0.0, 0.0),
            Twist2::new(0.1, 0.0, f64::NAN),
            Twist2::new(0.1, f64::NAN, 0.0),
        ] {
            assert_eq!(c.command(&k, t), [0, 0], "{t:?}");
        }
    }

    /// A zero resolution puts infinite joint angles on the wire; a negative cap makes
    /// `clamp(-max, max)` an inverted range, which PANICS.
    #[test]
    fn new_refuses_a_zero_resolution_and_a_non_positive_cap() {
        assert!(ServoConvention::new(4096, 1500, true).is_ok());

        let e = ServoConvention::new(0, 1500, true).expect_err("zero ticks_per_rev");
        assert!(e.to_string().contains("ticks_per_rev"), "{e}");

        for cap in [0, -5] {
            let e = ServoConvention::new(4096, cap, true).expect_err("cap {cap}");
            assert!(e.to_string().contains("max_steps_per_s"), "{e}");
        }
    }

    /// `ticks_per_rad` is DERIVED, not taken, so one place owns the conversion.
    #[test]
    fn new_derives_ticks_per_rad_from_the_resolution() {
        let c = ServoConvention::new(4096, 1500, true).expect("valid");
        assert!((c.ticks_per_rad() * std::f64::consts::TAU - 4096.0).abs() < 1e-9);
        assert_eq!(c.max_steps_per_s(), 1500);
        assert!(c.negate_left());
    }

    /// `body_right_left` touches sign only: the `[right, left]` order goes in and comes out.
    #[test]
    fn body_right_left_inverts_the_negation_without_reordering() {
        let c = conv();
        assert_eq!(
            c.body_right_left([7, -7]),
            [7, 7],
            "left un-negated in place"
        );
        let straight = ServoConvention::new(4096, 1500, false).expect("a same-wired base");
        assert_eq!(
            straight.body_right_left([7, -7]),
            [7, -7],
            "a base wired the same way both sides is a pass-through"
        );
    }
}
