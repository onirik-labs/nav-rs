//! Wheel odometry with a gyro-aided heading, on synthetic data. A differential base drives open
//! loop: 1 m straight, a 90 degree left turn in place, 1 m straight. Its encoders count 4096 ticks
//! a revolution and are read at 50 Hz; during the turn the wheels slip and over-report their
//! rotation by 10 %. A gyro at 200 Hz sees the true turn rate. The wheels alone end with their
//! heading off by the slip; fused, the heading is the gyro's and the arc length the wheels'.
//!
//! ```sh
//! cargo run --release -p nav-odometry --example wheel_odometry
//! ```

use nav_odometry::{
    DiffDriveGeometry, DiffDriveKinematics, GravityYaw, GravityYawConfig, GyroFuseConfig,
    GyroYawFuser, GyroYawSample, HeadingSource, Kinematics, OdomConfig, Pose2, TickIntegrator,
    Twist2, ticks_per_rad, wrap_pi,
};

/// Host-epoch nanoseconds: the integrator refuses stamps on any other clock.
const T0_NS: u64 = 1_700_000_000_000_000_000;
/// The gyro's period, and every wheel reading is this many gyro periods apart (200 Hz, 50 Hz).
const GYRO_NS: u64 = 5_000_000;
const WHEEL_EVERY: u64 = 4;
const TICKS_PER_REV: u32 = 4096;
/// The wheels' over-report while turning.
const SLIP: f64 = 1.10;
const V: f64 = 0.2;
const W: f64 = 0.5;

/// `(seconds, forward m/s, turn rad/s)`: a still second, the legs, a still second.
fn legs() -> [(f64, f64, f64); 5] {
    [
        (1.0, 0.0, 0.0),
        (1.0 / V, V, 0.0),
        (std::f64::consts::FRAC_PI_2 / W, 0.0, W),
        (1.0 / V, V, 0.0),
        (1.0, 0.0, 0.0),
    ]
}

struct Report {
    truth: Pose2,
    wheels: Pose2,
    fused: Pose2,
    source: HeadingSource,
}

fn run() -> Report {
    let kin = DiffDriveKinematics::new(DiffDriveGeometry {
        wheel_radius_m: 0.05,
        track_width_m: 0.30,
    })
    .expect("both dimensions positive");
    let mut odom = TickIntegrator::<DiffDriveKinematics, 2>::new(kin, OdomConfig::default());
    let mut gyro = GravityYaw::new(GravityYawConfig::default());
    let mut fuser = GyroYawFuser::new(GyroFuseConfig::default());
    let tpr = ticks_per_rad(TICKS_PER_REV);
    let dt = GYRO_NS as f64 * 1e-9;

    let mut truth = Pose2::default();
    let mut wheel_rad = [0.0f64; 2];
    let mut wheels = Pose2::default();
    let mut fused = None;
    let mut step: u64 = 0;
    for (secs, v, w) in legs() {
        let n = (secs / dt).round() as u64;
        // What the encoders see: the true twist, the turn inflated by the slip.
        let rates = kin.wheel_speeds(Twist2::new(v, 0.0, w * SLIP));
        for _ in 0..n {
            let ts_ns = T0_NS + step * GYRO_NS;
            // The gyro, chip z up, sees the true rate; the first sample only baselines.
            gyro.push(ts_ns, [0.0, 0.0, w], [0.0, 0.0, 9.81]);
            if step.is_multiple_of(WHEEL_EVERY) {
                let ticks = wheel_rad.map(|a| (a * tpr).round() as i32);
                let reading = odom.update(ts_ns, ticks).expect("epoch, increasing stamps");
                wheels = reading.pose;
                fuser.gyro(GyroYawSample {
                    ts_ns,
                    cumulative_rad: gyro.cumulative_rad(),
                    session: 1,
                    segment: gyro.segment(),
                });
                fused = Some(fuser.wheel(&reading));
            }
            // The world moves on: the true pose, and each wheel's angle.
            truth = truth.shifted(v * dt, 0.0, w * dt);
            for (a, r) in wheel_rad.iter_mut().zip(rates) {
                *a += r * dt;
            }
            step += 1;
        }
    }
    let fused = fused.expect("readings ran");
    Report {
        truth,
        wheels,
        fused: fused.odom.pose,
        source: fused.source,
    }
}

fn show(name: &str, p: Pose2) {
    println!(
        "{name}: x {:.3} m, y {:.3} m, heading {:.2} deg",
        p.x_m,
        p.y_m,
        p.theta_rad.to_degrees()
    );
}

/// How far `p`'s heading is from the truth's, degrees.
fn off_deg(p: Pose2, truth: Pose2) -> f64 {
    wrap_pi(p.theta_rad - truth.theta_rad).abs().to_degrees()
}

fn check(r: &Report) {
    assert!(
        off_deg(r.fused, r.truth) < 1.0,
        "fused heading {:.2} deg off",
        off_deg(r.fused, r.truth)
    );
    assert!(
        off_deg(r.wheels, r.truth) > 5.0,
        "the slip did not show in the wheels"
    );
    assert_eq!(r.source, HeadingSource::Gyro);
}

fn main() {
    let r = run();
    show("truth", r.truth);
    show("wheels only", r.wheels);
    show("wheels + gyro", r.fused);
    println!(
        "heading error: wheels only {:.2} deg, fused {:.2} deg; source {:?}",
        off_deg(r.wheels, r.truth),
        off_deg(r.fused, r.truth),
        r.source
    );
    check(&r);
}

#[cfg(test)]
mod tests {
    #[test]
    fn smoke() {
        super::check(&super::run());
    }
}
