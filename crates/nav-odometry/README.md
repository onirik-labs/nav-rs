# nav-odometry

Wheel ticks to a pose: planar wheel kinematics and dead reckoning for differential and
three-omniwheel (Kiwi-3) bases, with a covariance, and a gyro to take the heading from.

It is maths only: no transport, no message types, no hardware. Reading the encoders and the IMU and
publishing the estimate are the caller's job, so everything here can be read and tested without a
robot attached. The output is a `nav_rs::Pose2`, the same type the navigation stack reads.

## Status

Not published to crates.io. nav-rs takes poses in and sends twists out, and this crate sits on
both sides of that line:

- The estimation half (`TickIntegrator`, `GyroYawFuser`, `GravityYaw`: ticks and a gyro to a pose
  with a covariance) is state estimation, not navigation. It is meant to move upstream into
  [kornia-slam](https://github.com/kornia/kornia-slam) as an odometry source.
- The kinematics and servo half (`DiffDriveKinematics`, `Kiwi3Kinematics`, `ServoConvention`: a
  twist to wheel commands and back) belongs with a robot's base-driver layer.

## Install

Use a git dependency, and take `nav-rs` from the same git source:

```toml
[dependencies]
nav-odometry = { git = "https://github.com/onirik-labs/nav-rs" }
nav-rs = { git = "https://github.com/onirik-labs/nav-rs" }
```

A crates.io `nav-rs` beside it is a different crate to Cargo: its `Pose2` is not
`nav_odometry::Pose2`, and passing one where the other is expected does not compile.

## Example

The two things a caller gets wrong: stamps are host-epoch nanoseconds, and the first reading only
sets the baseline.

```rust
use nav_odometry::{DiffDriveGeometry, DiffDriveKinematics, OdomConfig, TickIntegrator};

let kin = DiffDriveKinematics::new(DiffDriveGeometry {
    wheel_radius_m: 0.05,
    track_width_m: 0.40,
})
.expect("both dimensions positive");
let mut odom: TickIntegrator<DiffDriveKinematics, 2> =
    TickIntegrator::new(kin, OdomConfig::default());

// A host-epoch stamp. A monotonic uptime clock is refused, on this first reading too:
// see `EPOCH_FLOOR_NS`.
let t0 = 1_700_000_000_000_000_000;

// The first reading sets the baseline every later delta is measured from; it moves
// nothing and reports no motion.
let first = odom.update(t0, [0, 0]).expect("baseline");
assert_eq!(first.pose.x_m, 0.0);
assert!(!first.moving);

// One second later both wheels have turned a quarter revolution (1024 of 4096 ticks), so
// the base has driven straight ahead by r * pi/2.
let step = odom.update(t0 + 1_000_000_000, [1024, 1024]).expect("step");
assert!(step.moving);
assert!((step.pose.x_m - 0.05 * std::f64::consts::FRAC_PI_2).abs() < 1e-12);
assert_eq!(step.pose.y_m, 0.0, "a differential base cannot move sideways");
assert_eq!(step.pose.theta_rad, 0.0, "equal wheels cannot turn");
```

`examples/wheel_odometry.rs` runs a longer drive.

## What is inside

| Item | What it is |
|---|---|
| `Kinematics` | the trait of a wheel model: wheel rates in rad/s to a body twist, and back |
| `DiffDriveKinematics`, `DiffDriveGeometry`, `ServoConvention` | a two-wheel differential base; channel order is left, then right |
| `Kiwi3Kinematics`, `Kiwi3Geometry` | a three-omniwheel base; channel order is the order of `Kiwi3Geometry::wheel_angles_rad` |
| `TickIntegrator` | differences cumulative tick readings into exact SE(2) steps, so a dropped reading loses time resolution but never distance; returns a `WheelOdom` (pose, twist, covariance, distance, `moving`) |
| `AnyIntegrator` | a `TickIntegrator` whose wheel model is chosen at run time |
| `OdomConfig`, `CovParams` | encoder resolution, the motion deadband, and the covariance growth per metre and per radian |
| `GravityYaw` | a gyro's yaw about gravity: the up direction is the low-passed accelerometer, so the chip's mounting does not matter |
| `GyroYawFuser` | wheel odometry whose heading increments are the gyro's and whose translation is the wheels' arc length; `HeadingSource` says where each heading came from, and the gyro bias is learned while the base stands still |

## Conventions

The crate documentation states them in full; in short:

- Body frame: x forward, y left, z up; yaw rate counter-clockwise positive. Angular rates are rad/s
  only: a source that speaks degrees converts at its own boundary.
- Wheel channels are in the order the model documents, and nothing between a tick source and the
  model may reorder them: a swap is a base whose odometry turns the wrong way.
- Timestamps are nanoseconds since the Unix epoch. A stamp below `EPOCH_FLOOR_NS` (process uptime,
  a mock clock from zero) is refused, and stamps must strictly increase.
- A gyro sample carries a session and a segment: a new session or segment is a break in
  continuity, and the fuser never differences a heading across one.
- The Kiwi-3 reference geometry is a starting point: check its wheel angles against your own base
  before you read real encoders. Kiwi lateral motion is poorly observed (the rollers freewheel), so
  the covariance is anisotropic and grows with distance.
- Double precision throughout: dead-reckoning error accumulates and never washes out.

## Features

None.

## More

- The workspace README at the repository root: the whole stack and its quick starts.
- `docs/architecture.md`: where odometry sits beside the navigation stack.
- Licence: Apache-2.0.
