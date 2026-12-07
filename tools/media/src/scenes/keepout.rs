//! `keepout.png`: one plan through a wall's near door, and the same request with a keep-out zone
//! over that door, which sends the plan round through the far one.

use nav_rs::costmap::{CostParams, costmap};
use nav_rs::follow::FollowParams;
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::planner::{PlanOpts, Turns, path_length, plan_valid, plan_with_zones};
use nav_rs::sim::room;
use nav_rs::zones::ZoneLayer;

use super::{Asset, label};
use crate::canvas::{Canvas, View};
use crate::encode::write_png;
use crate::layers::{self, pose};
use crate::palette::{ADMIT, FLOOR, GUTTER, ZONE, ZONE_EDGE};

const VIEW: View = View::new(-3.2, -1.4, 3.2, 3.8);
const GAP: usize = 8;
/// Dashes of the margin outline, pixels on and off.
const DASH: (usize, usize) = (6, 4);

/// `points` (a convex ring, either winding) moved out by `d` along each edge's normal, corners
/// mitred.
fn grown(points: &[[f64; 2]], d: f64) -> Vec<(f64, f64)> {
    let n = points.len();
    let area: f64 = (0..n)
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    let out = if area > 0.0 { 1.0 } else { -1.0 };
    // Each edge as a point on its moved line and a unit direction.
    let edges: Vec<((f64, f64), (f64, f64))> = (0..n)
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let len = dx.hypot(dy);
            let (ux, uy) = (dx / len, dy / len);
            ((a[0] + out * d * uy, a[1] - out * d * ux), (ux, uy))
        })
        .collect();
    (0..n)
        .map(|i| {
            let (p1, d1) = edges[(i + n - 1) % n];
            let (p2, d2) = edges[i];
            let cross = d1.0 * d2.1 - d1.1 * d2.0;
            let t = ((p2.0 - p1.0) * d2.1 - (p2.1 - p1.1) * d2.0) / cross;
            (p1.0 + t * d1.0, p1.1 + t * d1.1)
        })
        .collect()
}

pub fn render() -> Asset {
    let world = room(
        8.0,
        0.05,
        &[
            (-0.1, -4.0, 0.1, -0.6),
            (-0.1, 0.6, 0.1, 2.2),
            (-0.1, 3.4, 0.1, 4.0),
        ],
    );
    let cost_params = CostParams {
        footprint: REFERENCE_BOX,
        ..CostParams::default()
    };
    let opts = PlanOpts {
        footprint: REFERENCE_BOX,
        ..PlanOpts::default()
    };
    let turns = Turns::rpp(&FollowParams::default(), 0.3, 0.0, 0.0);
    let (start, goal) = ((-2.5, 0.0), (2.5, 0.0));
    let zone = vec![[-0.8, -0.5], [0.8, -0.5], [0.8, 0.5], [-0.8, 0.5]];
    let zones = ZoneLayer::new(vec![zone.clone()], 0.10, 1).expect("a valid zone");

    let plain = plan_with_zones(&world, &cost_params, start, goal, &opts, &turns, None)
        .expect("keepout: no plan without the zone");
    let zoned = plan_with_zones(
        &world,
        &cost_params,
        start,
        goal,
        &opts,
        &turns,
        Some(&zones),
    )
    .expect("keepout: no plan with the zone");
    let mut painted = world.clone();
    zones.paint(&mut painted);
    let zoned_cost = costmap(&painted, &cost_params);
    let (plain_m, zoned_m) = (path_length(&plain), path_length(&zoned));
    assert!(
        zoned_m > plain_m + 2.0,
        "keepout: the zoned plan is not the long way round ({plain_m:.2} m, {zoned_m:.2} m)"
    );
    assert!(
        plan_valid(&zoned, &zoned_cost, &REFERENCE_BOX),
        "keepout: the zoned plan is not valid on the painted costmap"
    );

    let panel = |cost: &nav_rs::Grid<u8>, path: &[(f64, f64)], zoned: bool, text: &str| {
        let mut c = Canvas::new(VIEW, 3, FLOOR);
        layers::cost(&mut c, cost);
        if zoned {
            let inside = zones.bare().rasterise(&world);
            c.cells(&inside, None, |b| b.then_some(ZONE));
            let ring: Vec<(f64, f64)> = zone.iter().map(|p| (p[0], p[1])).collect();
            c.polygon(&ring, 2, ZONE_EDGE);
            c.dashed_polygon(&grown(&zone, zones.margin_m()), DASH, ZONE_EDGE);
        }
        layers::plan(&mut c, path);
        layers::outline(&mut c, pose(start.0, start.1, 0.0), 2, ADMIT);
        layers::goal(&mut c, pose(goal.0, goal.1, 0.0));
        label(&mut c, text);
        c
    };
    let left = panel(&costmap(&world, &cost_params), &plain, false, "NO ZONE");
    let right = panel(&zoned_cost, &zoned, true, "KEEP-OUT ZONE");
    let (w, h) = (2 * left.width + GAP, left.height);
    let mut c = Canvas::blank(w, h, GUTTER);
    c.paste(&left, 0, 0);
    c.paste(&right, left.width + GAP, 0);
    Asset {
        file: "keepout.png",
        bytes: write_png(w, h, &c.px),
        width: w,
        height: h,
        frames: 1,
        note: format!(
            "without the zone {} points, {plain_m:.2} m; with it {} points, {zoned_m:.2} m",
            plain.len(),
            zoned.len()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::grown;

    #[test]
    fn a_square_grows_on_every_side_in_either_winding() {
        let ccw = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let mut cw = ccw;
        cw.reverse();
        for ring in [ccw, cw] {
            for (x, y) in grown(&ring, 0.5) {
                assert!((x.abs() - 0.5).abs() < 1e-9 || (x - 1.5).abs() < 1e-9);
                assert!((y.abs() - 0.5).abs() < 1e-9 || (y - 1.5).abs() < 1e-9);
            }
        }
    }
}
