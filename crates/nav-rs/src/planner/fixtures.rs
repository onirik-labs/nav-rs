//! Fixtures the planner's tests share: rooms, corridors, footprints, turn models and keep-out
//! zones. Test-only.

use crate::Grid;
use crate::costmap::{CostParams, costmap};
use crate::follow::FollowParams;
use crate::footprint::{Footprint, Points};
use crate::test_support::OCC;

use super::{PlanOpts, Turns};

/// A circle footprint, for the tests that do not exercise the outline check.
pub(super) const FP: Footprint = Footprint::Circle { radius_m: 0.20 };

/// A 4 m x 2 m room at 0.05 m with walls all round.
pub(super) fn room() -> Grid<i8> {
    let (w, h) = (80, 40);
    let mut g = Grid::new(0.0, 0.0, 0.05, w, h, -10i8);
    for x in 0..w {
        g.data[x] = OCC;
        g.data[(h - 1) * w + x] = OCC;
    }
    for y in 0..h {
        g.data[y * w] = OCC;
        g.data[y * w + w - 1] = OCC;
    }
    g
}

pub(super) fn params() -> CostParams {
    CostParams {
        footprint: FP,
        inflation_radius_m: 0.40,
        cost_scaling: 4.0,
        unknown_cost: 60,
        ..CostParams::default()
    }
}

pub(super) fn wall_x(g: &mut Grid<i8>, x: usize, ys: std::ops::Range<usize>) {
    for y in ys {
        g.data[y * g.width + x] = OCC;
    }
}

/// A 0.7 m corridor across the room: wall cells' centres 0.375 m either side of y = 1.0, on
/// x 1.0 .. 3.0. The box (half-width 0.315 padded) fits; the 0.42 m circle (0.84 m) does not.
pub(super) fn corridor() -> Grid<i8> {
    let mut g = room();
    for y in (0..13).chain(27..40) {
        for x in 20..60 {
            g.data[y * 80 + x] = OCC;
        }
    }
    g
}

pub(super) fn box_params() -> CostParams {
    CostParams {
        footprint: crate::footprint::REFERENCE_BOX,
        inflation_radius_m: 0.8,
        cost_scaling: 4.0,
        ..CostParams::default()
    }
}

/// [`corridor`]'s, in a room 6 m long: the corridor's east mouth opens on 3 m of floor.
pub(super) fn long_corridor() -> Grid<i8> {
    let (w, h) = (120, 40);
    let mut g = Grid::new(0.0, 0.0, 0.05, w, h, -10i8);
    for x in 0..w {
        g.data[x] = OCC;
        g.data[(h - 1) * w + x] = OCC;
    }
    for y in 0..h {
        g.data[y * w] = OCC;
        g.data[y * w + w - 1] = OCC;
    }
    for y in (0..13).chain(27..40) {
        for x in 20..60 {
            g.data[y * w + x] = OCC;
        }
    }
    g
}

pub(super) fn turns(start_yaw: f64, goal_yaw: f64) -> Turns {
    Turns::rpp(
        &FollowParams::default(),
        crate::follow::Limits::default().v_max,
        start_yaw,
        goal_yaw,
    )
}

pub(super) fn box_opts() -> PlanOpts {
    PlanOpts {
        footprint: crate::footprint::REFERENCE_BOX,
        ..PlanOpts::default()
    }
}

pub(super) fn still(start_yaw: f64, goal_yaw: f64) -> Turns {
    Turns::rpp(&FollowParams::default(), 0.2, start_yaw, goal_yaw)
}

pub(super) fn zones(polygons: Vec<Vec<[f64; 2]>>) -> crate::zones::ZoneLayer {
    crate::zones::ZoneLayer::new(polygons, crate::zones::DEFAULT_MARGIN_M, 3).unwrap()
}

/// A 1 m square at x 3..4, y 1.5..2.5.
pub(super) fn square() -> Vec<[f64; 2]> {
    vec![[3.0, 1.5], [4.0, 1.5], [4.0, 2.5], [3.0, 2.5]]
}

/// Longer behind its turn centre than ahead of it, and 7 cm slimmer than the door of
/// [`tight_door`].
pub(crate) const TIGHT: Footprint = Footprint::Rect {
    x_min_m: -0.53,
    x_max_m: 0.25,
    y_min_m: -0.33,
    y_max_m: 0.33,
};

/// A wall 0.1 m thick across the way at x 0.6, seen every 5 mm, with a door from y -0.365 to
/// 0.365, and `more` seen beside it. Cells at the jambs have their centre up to 2 cm inside the
/// door, so that 2.5 cm off its middle [`TIGHT`] passes by the points alone.
pub(crate) fn tight_door(more: &[(f64, f64)]) -> (Grid<u8>, Points) {
    let mut seen = more.to_vec();
    for side in [-1.0, 1.0] {
        for k in 0..200 {
            let y = side * (0.365 + 0.005 * f64::from(k));
            seen.extend([(0.6, y), (0.7, y)]);
        }
        seen.extend((0..=20).map(|k| (0.6 + 0.005 * f64::from(k), side * 0.365)));
    }
    let mut g = Grid::new(-2.0, -2.03, 0.05, 80, 80, -10i8);
    for &(x, y) in &seen {
        let (ix, iy) = g.cell_of(x, y).expect("on the grid");
        g.data[iy * 80 + ix] = 54;
    }
    let cost = CostParams {
        footprint: TIGHT,
        ..CostParams::default()
    };
    (costmap(&g, &cost), Points::new(&g, seen))
}
