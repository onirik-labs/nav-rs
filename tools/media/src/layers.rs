//! What every scene draws the same way.

use nav_core::cells::{GRID_UNKNOWN, is_occupied};
use nav_rs::controller::LocalController;
use nav_rs::follow::{Base, DiffDriveBase, Limits};
use nav_rs::footprint::{Footprint, REFERENCE_BOX};
use nav_rs::guard::Verdict;
use nav_rs::{Grid, Pose2};

use crate::canvas::Canvas;
use crate::palette::{
    ADMIT, BEST, GOAL, PLAN, ROLLOUT, ROLLOUT_HIT, SLOWED, STOPPED, TRAIL, UNKNOWN, WALL, shade,
};

/// Every MPPI rollout drawn is this many apart in sample order.
pub const ROLLOUT_EVERY: usize = 5;

/// The costmap in the palette's bands; off the grid is unknown.
pub fn cost(c: &mut Canvas, cost: &Grid<u8>) {
    c.cells(cost, Some(UNKNOWN), |v| Some(shade(v)));
}

/// A logit grid's unknown and occupied cells over whatever is below.
pub fn logits(c: &mut Canvas, g: &Grid<i8>) {
    c.cells(g, Some(UNKNOWN), |v| {
        if v == GRID_UNKNOWN {
            Some(UNKNOWN)
        } else if is_occupied(v) {
            Some(WALL)
        } else {
            None
        }
    });
}

pub fn plan(c: &mut Canvas, path: &[(f64, f64)]) {
    c.polyline(path, 2, PLAN);
}

pub fn trail(c: &mut Canvas, points: &[(f64, f64)]) {
    c.polyline(points, 1, TRAIL);
}

/// The outline's colour for a tick's verdict.
pub fn verdict_colour(v: Verdict) -> u8 {
    match v {
        Verdict::Admit => ADMIT,
        Verdict::Slowed | Verdict::Limited => SLOWED,
        Verdict::Stopped(_) => STOPPED,
        _ => STOPPED,
    }
}

/// [`REFERENCE_BOX`]'s corners at `q`, in order round the box.
pub fn corners(q: Pose2) -> [(f64, f64); 4] {
    let Footprint::Rect {
        x_min_m,
        x_max_m,
        y_min_m,
        y_max_m,
    } = REFERENCE_BOX
    else {
        unreachable!("the reference footprint is a box")
    };
    let (s, co) = q.theta_rad.sin_cos();
    let at = |x: f64, y: f64| (q.x_m + co * x - s * y, q.y_m + s * x + co * y);
    [
        at(x_min_m, y_min_m),
        at(x_max_m, y_min_m),
        at(x_max_m, y_max_m),
        at(x_min_m, y_max_m),
    ]
}

/// The base's outline at `q`, `width` px, with a line from the turn centre to the middle of the
/// front edge.
pub fn outline(c: &mut Canvas, q: Pose2, width: u32, colour: u8) {
    let p = corners(q);
    c.polygon(&p, width, colour);
    let front = ((p[1].0 + p[2].0) / 2.0, (p[1].1 + p[2].1) / 2.0);
    c.line((q.x_m, q.y_m), front, width, colour);
}

/// The goal: a filled disc and a tick along its heading.
pub fn goal(c: &mut Canvas, q: Pose2) {
    c.disc((q.x_m, q.y_m), 5, GOAL);
    let (x, y) = c.to_px(q.x_m, q.y_m);
    let (s, co) = q.theta_rad.sin_cos();
    let tip = (
        x + (10.0 * co).round() as i64,
        y - (10.0 * s).round() as i64,
    );
    c.line_px((x, y), tip, 2, GOAL);
}

/// MPPI's last solve from `from`: every [`ROLLOUT_EVERY`]th rollout, free or in collision, then
/// the best one. Nothing under RPP.
pub fn rollouts(c: &mut Canvas, controller: &LocalController, from: Pose2, limits: Limits) {
    let LocalController::Mppi(m) = controller else {
        return;
    };
    let base = DiffDriveBase { limits };
    let dt = m.mppi.params.dt_s;
    for (controls, cost) in m.mppi.rollouts().step_by(ROLLOUT_EVERY) {
        let colour = if cost.is_finite() {
            ROLLOUT
        } else {
            ROLLOUT_HIT
        };
        let mut q = from;
        for &u in controls {
            let next = base.step(q, u, dt);
            c.line((q.x_m, q.y_m), (next.x_m, next.y_m), 1, colour);
            q = next;
        }
    }
    let mut best = vec![(from.x_m, from.y_m)];
    best.extend(m.mppi.best_rollout().iter().map(|q| (q.x_m, q.y_m)));
    c.polyline(&best, 2, BEST);
}

/// A pose at `(x, y)` metres and `deg` degrees.
pub fn pose(x: f64, y: f64, deg: f64) -> Pose2 {
    Pose2 {
        x_m: x,
        y_m: y,
        theta_rad: deg.to_radians(),
    }
}

/// A trail point.
pub fn xy(q: Pose2) -> (f64, f64) {
    (q.x_m, q.y_m)
}
