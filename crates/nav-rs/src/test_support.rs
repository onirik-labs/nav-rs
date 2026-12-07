//! Fixtures the unit tests share. Test-only: compiled under `cfg(test)`, never part of the API.

use crate::follow::{DiffDriveBase, Limits};
use crate::{Grid, Pose2};

/// An occupied cell and a cell seen free, as the synthetic worlds write them.
pub(crate) use crate::sim::{FLOOR_LOGIT as SEEN_FREE, WALL_LOGIT as OCC};

/// A differential base at the default [`Limits`].
pub(crate) fn base() -> DiffDriveBase {
    DiffDriveBase {
        limits: Limits::default(),
    }
}

/// A 6 x 4 m floor at 0.05 m, origin (0, 0), all of it seen free, no walls.
pub(crate) fn floor() -> Grid<i8> {
    Grid::new(0.0, 0.0, 0.05, 120, 80, SEEN_FREE)
}

/// A pose at `(x_m, y_m)`, heading `deg` degrees.
pub(crate) fn pose(x_m: f64, y_m: f64, deg: f64) -> Pose2 {
    Pose2 {
        x_m,
        y_m,
        theta_rad: deg.to_radians(),
    }
}
