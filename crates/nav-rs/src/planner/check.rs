//! Path checks: whether a path keeps the footprint off obstacles, where it is first blocked, and
//! the segment sampling the planner shares with them.

use crate::Grid;
use crate::costmap::centre_blocked;
use crate::footprint::{Footprint, Pressed};

use super::clear;

/// Whether every sample of `a -> b` keeps the outline, at `theta`, off occupied cells except as
/// `pressed` allows ([`Footprint::keeps_off`]): how a base already on something may leave it, or
/// slide along a wall at its side. Always true for a circle (its centre rule is the cost grid's).
pub(super) fn escape_ok(
    cost: &Grid<u8>,
    fp: &Footprint,
    pressed: &Pressed,
    a: (f64, f64),
    b: (f64, f64),
    theta: f64,
) -> bool {
    if fp.is_circle() {
        return true;
    }
    let n = segment_samples(a, b, cost.res);
    (0..=n).all(|k| {
        let t = k as f64 / n as f64;
        let (x, y) = (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
        fp.keeps_off(pressed, cost, x, y, theta)
    })
}

/// Whether the outline at `(x, y, theta)` covers an occupied cell; never for a circle.
pub(super) fn box_hits(cost: &Grid<u8>, fp: &Footprint, x: f64, y: f64, theta: f64) -> bool {
    !fp.is_circle() && fp.first_hit(cost, x, y, theta).is_some()
}

/// Quarter-cell steps along a straight segment, at least one.
pub(super) fn segment_samples(a: (f64, f64), b: (f64, f64), res: f64) -> usize {
    let len = (b.0 - a.0).hypot(b.1 - a.1);
    ((len / (res * 0.25)).ceil() as usize).max(1)
}

/// The cells a straight segment crosses, sampled at a quarter cell.
pub(super) fn segment_cells(
    cost: &Grid<u8>,
    a: (f64, f64),
    b: (f64, f64),
) -> impl Iterator<Item = Option<u8>> + '_ {
    let n = segment_samples(a, b, cost.res);
    (0..=n).map(move |k| {
        let t = k as f64 / n as f64;
        cost.at_xy(a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
    })
}

/// Whether `path` keeps the footprint off obstacles in `cost`, judged from its first clear
/// vertex: a robot inside the inscribed ring, or whose outline overlaps an obstacle, starts on
/// an escaping path (see [`plan`]), which only has to keep its centre off obstacles until then.
/// Off the grid counts as clear: a crop only judges what it covers.
///
/// [`plan`]: super::plan
pub fn plan_valid(path: &[(f64, f64)], cost: &Grid<u8>, fp: &Footprint) -> bool {
    first_blocked(path, cost, fp).is_none()
}

/// The heading of segment `i` of `path`, or of the last one for the final vertex.
fn heading_at(path: &[(f64, f64)], i: usize) -> f64 {
    let i = i.min(path.len().saturating_sub(2));
    let (a, b) = (path[i], path[i + 1]);
    (b.1 - a.1).atan2(b.0 - a.0)
}

/// Where [`plan_valid`] first finds `path` blocked: the first quarter-cell sample on an obstacle
/// (before the first clear vertex) or, after it, on an inscribed cell or with the outline at the
/// segment's heading on an occupied one; `None` for a valid path.
pub fn first_blocked(path: &[(f64, f64)], cost: &Grid<u8>, fp: &Footprint) -> Option<(f64, f64)> {
    if path.len() < 2 {
        return None;
    }
    let first_clear = path
        .iter()
        .enumerate()
        .position(|(i, p)| {
            cost.at_xy(p.0, p.1).is_none_or(clear)
                && !box_hits(cost, fp, p.0, p.1, heading_at(path, i))
        })
        .unwrap_or(path.len() - 1);
    // What the base is on at the start, facing its first segment: the lead may stay on those
    // cells, no deeper, and slide along a wall in contact (`plan`'s escape, sample for sample).
    let pressed = if fp.is_circle() {
        Pressed::default()
    } else {
        fp.pressed(cost, path[0].0, path[0].1, heading_at(path, 0))
    };
    path.windows(2).enumerate().find_map(|(i, w)| {
        let (a, b) = (w[0], w[1]);
        let theta = (b.1 - a.1).atan2(b.0 - a.0);
        let ok = |p: (f64, f64), c: u8| {
            if i < first_clear {
                !centre_blocked(c) && escape_ok(cost, fp, &pressed, p, p, theta)
            } else {
                clear(c) && !box_hits(cost, fp, p.0, p.1, theta)
            }
        };
        let n = segment_samples(a, b, cost.res);
        (0..=n).find_map(|k| {
            let t = k as f64 / n as f64;
            let p = (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
            cost.at_xy(p.0, p.1).is_some_and(|c| !ok(p, c)).then_some(p)
        })
    })
}

/// Whether the outline clears every quarter-cell sample of `a -> b` at the segment's heading.
pub(super) fn segment_box_clear(
    cost: &Grid<u8>,
    fp: &Footprint,
    a: (f64, f64),
    b: (f64, f64),
) -> bool {
    if fp.is_circle() {
        return true;
    }
    let theta = (b.1 - a.1).atan2(b.0 - a.0);
    let n = segment_samples(a, b, cost.res);
    (0..=n).all(|k| {
        let t = k as f64 / n as f64;
        !box_hits(
            cost,
            fp,
            a.0 + t * (b.0 - a.0),
            a.1 + t * (b.1 - a.1),
            theta,
        )
    })
}

/// Total length of a polyline, metres.
pub fn path_length(path: &[(f64, f64)]) -> f64 {
    path.windows(2)
        .map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::super::fixtures::*;
    use super::super::{PlanOpts, plan, simplify};
    use super::*;

    use crate::costmap::costmap;
    use crate::test_support::OCC;

    #[test]
    fn an_obstacle_dropped_on_a_plan_invalidates_it() {
        let g = room();
        let c = costmap(&g, &params());
        let p = plan(&c, (0.5, 1.0), (3.5, 1.0), &PlanOpts::default()).unwrap();
        assert!(plan_valid(&p, &c, &FP));
        let mut g2 = g.clone();
        g2.data[20 * 80 + 40] = OCC;
        let c2 = costmap(&g2, &params());
        assert!(!plan_valid(&p, &c2, &FP));
        // Simplified, the same: the straight line crosses the drop.
        assert!(!plan_valid(&simplify(&p, &c, &FP), &c2, &FP));
    }

    /// The box is checked at the heading of travel: a 0.5 m gap the robot could cross nose
    /// first is not one it can pass along sideways, and a path laid across it is blocked.
    #[test]
    fn the_box_blocks_a_path_whose_heading_puts_its_side_on_a_wall() {
        let g = corridor();
        let bx = crate::footprint::REFERENCE_BOX;
        let c = costmap(&g, &box_params());
        // Down the corridor's middle: clear. Shifted 0.08 m toward a wall: the side (0.315) is
        // on the wall cells 0.295 m away.
        assert!(plan_valid(&[(1.2, 1.0), (2.8, 1.0)], &c, &bx));
        let off = [(0.5, 1.0), (1.2, 1.08), (2.8, 1.08)];
        assert!(first_blocked(&off, &c, &bx).is_some());
        // A circle of the same inscribed radius sees nothing there.
        let tiny = Footprint::Circle { radius_m: 0.1107 };
        assert!(plan_valid(&off, &c, &tiny));
    }
}
