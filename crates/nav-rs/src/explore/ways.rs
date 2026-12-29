//! What the [`Explorer`](super::Explorer) asks a planner for: [`Ways`], and [`seen_part`] of one.

use crate::footprint::Footprint;
use crate::guard::{arc_hit, spare};
use crate::planner::both_ways;
use crate::{Grid, Pose2};

/// A way to a place over floor nobody has seen, as far as it can be driven now.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Ahead {
    /// This caller looks for none.
    NotAsked,
    /// None, whatever the unseen floor may be: what has been seen shuts the place off.
    NoWay,
    /// There is one, and nothing of it can be driven from here.
    Here,
    /// There is one, and it can be driven up to here.
    To(Pose2),
    /// None, and this is as near as the base gets, by the way that it would take were it narrower. Where
    /// it does not stand still from one map to the next, see [`CurveHold`](crate::planner::CurveHold). There
    /// it is where the base stands, and not [`Ahead::Here`].
    Nearest(Pose2),
}

/// The caller's planner. Any `FnMut(Pose2, Pose2) -> Option<Vec<(f64, f64)>>` is one that finds
/// ways over known floor only.
pub trait Ways {
    /// A path from one pose to another over known floor. The heading of `to` may be NaN: any.
    fn route(&mut self, from: Pose2, to: Pose2) -> Option<Vec<(f64, f64)>>;

    /// Toward `to` with unseen floor taken for floor, and the pose up to which only floor that has
    /// been seen lies under the base: [`seen_part`].
    fn ahead(&mut self, _from: Pose2, _to: Pose2) -> Ahead {
        Ahead::NotAsked
    }

    /// The spot nearest to `to` that a path over known floor leads to. Without an answer the explorer takes
    /// that of [`Ahead::Nearest`], if it has one.
    fn nearest(&mut self, _from: Pose2, _to: Pose2) -> Option<Pose2> {
        None
    }
}

impl<F: FnMut(Pose2, Pose2) -> Option<Vec<(f64, f64)>>> Ways for F {
    fn route(&mut self, from: Pose2, to: Pose2) -> Option<Vec<(f64, f64)>> {
        self(from, to)
    }
}

/// How far a base with `yaw_rad` at the start of `path` gets along it, turning on the spot at its
/// corners, before its outline covers a cell `cost` holds occupied: the pose `short_m` before that,
/// or the end of the path. `None` where that is the start. Mark the unseen occupied in `cost`, and
/// this is the part of a way that has been seen.
pub fn seen_part(
    path: &[(f64, f64)],
    yaw_rad: f64,
    cost: &Grid<u8>,
    footprint: &Footprint,
    short_m: f64,
) -> Option<Pose2> {
    let step = cost.res / 2.0;
    let turns = spare(*footprint, cost);
    let mut yaw = yaw_rad;
    // Each pose looked at, and how far along the path it lies.
    let mut clear: Vec<(f64, Pose2)> = Vec::new();
    let mut gone_m = 0.0;
    let mut whole = true;
    'path: for w in path.windows(2) {
        let (a, b) = (w[0], w[1]);
        let len = (b.0 - a.0).hypot(b.1 - a.1);
        if len == 0.0 {
            continue;
        }
        let to = (b.1 - a.1).atan2(b.0 - a.0);
        let turn = |by: f64| arc_hit(&turns, cost, a.0, a.1, yaw, by, by).is_none();
        if !both_ways(yaw, to).into_iter().any(turn) {
            whole = false;
            break;
        }
        yaw = to;
        let n = (len / step).ceil().max(1.0) as usize;
        for k in 1..=n {
            let t = k as f64 / n as f64;
            let at = Pose2 {
                x_m: a.0 + t * (b.0 - a.0),
                y_m: a.1 + t * (b.1 - a.1),
                theta_rad: yaw,
            };
            if footprint.first_hit(cost, at.x_m, at.y_m, yaw).is_some() {
                whole = false;
                break 'path;
            }
            clear.push((gone_m + t * len, at));
        }
        gone_m += len;
    }
    let far_m = clear.last()?.0;
    let upto_m = if whole { far_m } else { far_m - short_m };
    let last = clear.iter().rfind(|(m, _)| *m <= upto_m + 1e-9)?;
    Some(last.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::costmap::{CostParams, costmap};
    use crate::explore::OCCUPIED_CELL;
    use crate::footprint::REFERENCE_BOX;
    use crate::test_support::floor;

    /// Straight on it goes until its nose is at what is not seen, less what it is to keep off; round
    /// a corner only where the turn has been seen too.
    #[test]
    fn the_seen_part_of_a_way_ends_before_the_outline_leaves_it() {
        let mut g = floor();
        for i in 0..g.data.len() {
            if g.center(i % g.width, i / g.width).0 > 4.0 {
                g.data[i] = OCCUPIED_CELL;
            }
        }
        let params = CostParams {
            footprint: REFERENCE_BOX,
            ..CostParams::default()
        };
        let cost = costmap(&g, &params);
        let Footprint::Rect { x_max_m, .. } = REFERENCE_BOX else {
            unreachable!()
        };
        let part = |path: &[(f64, f64)], short| seen_part(path, 0.0, &cost, &REFERENCE_BOX, short);
        let on = [(1.0, 2.0), (5.5, 2.0)];
        let end = part(&on, 0.0).unwrap();
        assert!((end.x_m + x_max_m - 4.0).abs() < 0.06, "{end:?}");
        assert!((end.x_m - part(&on, 0.5).unwrap().x_m - 0.5).abs() < 0.03);
        // All of it seen: nothing is kept off.
        let near = part(&[(1.0, 2.0), (2.0, 2.0)], 0.5).unwrap();
        assert!((near.x_m - 2.0).abs() < 1e-9);
        // No room to turn at the edge: it stops where it would have to.
        let round = [(1.0, 2.0), (end.x_m, 2.0), (end.x_m, 3.0)];
        let stop = part(&round, 0.0).unwrap();
        assert!((stop.y_m, stop.theta_rad) == (2.0, 0.0), "{stop:?}");
        assert_eq!(part(&[(end.x_m, 2.0), (5.5, 2.0)], 0.1), None);
    }
}
