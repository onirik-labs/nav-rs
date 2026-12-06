//! The public paths consumers write, as `use` lines: it compiles, or a change broke a path.

#![allow(unused_imports)]

use nav_odometry::odom::{CovParams, IntegratorState};
use nav_odometry::{
    AnyIntegrator, AnyIntegratorState, DiffDriveGeometry, DiffDriveKinematics, EPOCH_FLOOR_NS,
    FusedOdom, FuserState, GravityYaw, GravityYawConfig, GyroFuseConfig, GyroYawFuser,
    GyroYawSample, HeadingSource, Kinematics, KinematicsError, Kiwi3Geometry, Kiwi3Kinematics,
    Model, OdomConfig, OdomError, Pose2, ServoConvention, TickIntegrator, Twist2, WheelOdom,
    WheelsWhy, planar_covariance_6x6, ticks_per_rad, wrap_pi,
};

/// The pose and twist are `nav_core`'s own, so odometry and navigation share one type.
#[test]
fn the_public_paths_resolve_and_the_pose_is_nav_cores() {
    let p: nav_core::Pose2 = nav_odometry::Pose2::default();
    let t: nav_core::Twist2 = Twist2::new(0.2, 0.0, 0.0);
    assert_eq!(p.stepped(t, 1.0).x_m, 0.2);
    assert!((ticks_per_rad(4096) * std::f64::consts::TAU - 4096.0).abs() < 1e-9);
    assert_eq!(wrap_pi(0.5), 0.5);
}
