# nav-core

The vocabulary the nav-rs crates share: an SE(2) pose, a body twist, the exact exponential step
between them, angle wrapping, a row-major grid with its placement in the navigation frame, and the
byte encoding of a grid cell.

It holds data types and the arithmetic on them, nothing else: no planning, no map building, no
I/O. Its one dependency is `glam`, in double precision, so wheel dead reckoning (`nav-odometry`)
and the navigation stack (`nav-rs`) can both sit on it.

## Install

Not on crates.io yet: use a path or git dependency.

```toml
[dependencies]
nav-core = { path = "../nav-rs/crates/nav-core" }
```

## Example

A counter-clockwise quarter arc of radius 1 m, in one exact step, lands on `(1, 1, pi/2)`, where
an Euler increment would not:

```rust
use nav_core::{Pose2, Twist2};

let quarter_turn = std::f64::consts::FRAC_PI_2;
// 0.2 m/s forward while yawing at 0.2 rad/s: radius = vx / wz = 1 m.
let p = Pose2::default().stepped(Twist2::new(0.2, 0.0, 0.2), quarter_turn / 0.2);
assert!((p.x_m - 1.0).abs() < 1e-12);
assert!((p.y_m - 1.0).abs() < 1e-12);
assert!((p.theta_rad - quarter_turn).abs() < 1e-12);
```

## What is inside

| Item | What it is |
|---|---|
| `Pose2` | `x_m`, `y_m` in metres and `theta_rad` wrapped to `(-pi, pi]`, in the odom frame. `shifted` applies a body-frame displacement (rotation by the heading before the step); `stepped` is one exact step of a constant twist |
| `Twist2` | `vx` forward and `vy` left in m/s, `wz` in rad/s counter-clockwise. `body_displacement(dt)` gives the step in the body frame at the start of the interval |
| `wrap_pi` | wraps an angle to `(-pi, pi]` |
| `Grid` | a row-major grid of any `Copy` cell type: `origin_x`, `origin_y` (the lower-left corner of cell `(0, 0)`), `res` (metres per cell), `width`, `height`, `data`. `cell_of(x, y)`, `center(ix, iy)`, `at(ix, iy)`, `at_xy(x, y)` |
| `cells` | the signed log-odds bytes a grid carries: `GRID_UNKNOWN`, `GRID_LOGIT_CLAMP`, `CLEARED_LOGIT`, and `is_occupied` |

## Conventions

- Body frame: x forward, y left, yaw counter-clockwise. Angles are radians.
- The step is the SE(2) exponential, not Euler: an arc integrated this way closes, and N steps of a
  constant twist equal one step of the whole interval, so the step count does not matter.
- Grid cell `(ix, iy)` is `data[iy * width + ix]`; `(0, 0)` is the lower-left cell, the
  convention of an occupancy grid message. A point on a cell edge belongs to the cell above it.
- `cells::GRID_UNKNOWN` (never observed) is distinct from logit 0 (observed, could not tell). A
  cell is occupied when its logit is above 0. Stored logits stay within plus or minus
  `GRID_LOGIT_CLAMP` (126), so -127 is a dead value between the most-free logit and the unknown
  sentinel (-128). These numbers are frozen: map writers encode cells with them.

## Features

| Feature | Default | Effect |
|---|---|---|
| `serde` | off | `Serialize` and `Deserialize` on `Pose2`, `Twist2` and `Grid`. Additive. |

## More

- The workspace README at the repository root: the whole stack and its quick starts.
- `docs/architecture.md`: the data flow and where each crate sits in it.
- Licence: Apache-2.0.
