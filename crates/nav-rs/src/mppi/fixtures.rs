//! Fixtures the MPPI tests share: the unbudgeted parameters, an obstacle crop, and one
//! rollout's cost alone. Test-only.

use std::time::Duration;

use crate::costmap::{CostParams, costmap};
use crate::follow::{DiffTwist, Limits};
use crate::{Grid, Pose2};

use super::rollout::{Job, Lanes};
use super::{MppiParams, Target};

pub(super) const DT: f64 = 0.05;

/// The defaults with no budget, so a solve scores every sample whatever the machine's load.
pub(super) fn exact() -> MppiParams {
    MppiParams {
        budget: Duration::MAX,
        ..MppiParams::default()
    }
}

/// A 10 x 10 m seen-free crop at 0.05 m around the origin, with seen-occupied boxes
/// `(x0, y0, x1, y1)`, inflated at the sim's 0.42 m footprint.
pub(super) fn crop_with(boxes: &[(f64, f64, f64, f64)]) -> Grid<u8> {
    let mut g = Grid::new(-5.0, -5.0, 0.05, 200, 200, -10i8);
    for &(x0, y0, x1, y1) in boxes {
        for iy in 0..200 {
            for ix in 0..200 {
                let (x, y) = g.center(ix, iy);
                if (x0..=x1).contains(&x) && (y0..=y1).contains(&y) {
                    g.data[iy * 200 + ix] = 54;
                }
            }
        }
    }
    costmap(&g, &CostParams::default())
}

/// One rollout's cost, alone: [`Lanes::cost`].
pub(super) fn rollout_cost(
    pose: Pose2,
    current: DiffTwist,
    seq: &[DiffTwist],
    target: &Target,
    crop: Option<&Grid<u8>>,
    p: &MppiParams,
) -> f64 {
    let mut lanes = Lanes::default();
    lanes.propagate(pose, |_, t| seq[t], seq.len(), p.dt_s, crop);
    let job = Job {
        solve: 0,
        p,
        lim: &Limits::default(),
        pose,
        current,
        mean: &[],
        target,
        crop,
    };
    lanes.cost(0, seq, &job)
}
