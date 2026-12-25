//! Grid queries on the log-odds grid, as pure functions: observed-free tests, the nearest free
//! point, the nearest occupied cell, frontiers (where observed free floor meets space nobody has
//! seen) and the metres of a path over unknown space. Nothing here touches a bus or a clock.
//!
//! On top of them, exploration: [`Known`] is the floor a base may drive on, a [`Strategy`] says
//! where to look next, and the [`Explorer`] runs it to an end within a budget.
//!
//! A cell is read as the costmap reads it under its default threshold: [`GRID_UNKNOWN`] is never
//! seen, a logit above zero occupied ([`is_occupied`]), anything else observed free
//! ([`is_free`]). Off the grid is as unknown as [`GRID_UNKNOWN`].

use crate::cells::{CLEARED_LOGIT, GRID_UNKNOWN, is_occupied};

use crate::{Grid, Pose2};

mod explorer;
mod floor;
mod strategy;
mod ways;

pub use explorer::{End, Explorer, ExplorerParams, Step};
pub use floor::{FloorCell, Known, Sight};
pub use strategy::{Cone, Frontiers, Offer, Strategy, Toward, Views};
pub use ways::{Ahead, Ways, seen_part};

/// What [`decode`] writes for an occupied cell and for a free one: the weakest logit of each.
pub const OCCUPIED_CELL: i8 = 1;
pub const FREE_CELL: i8 = CLEARED_LOGIT;
/// Frontier groups kept (largest first) and how far from a centroid its goal may be, metres.
pub const MAX_FRONTIERS: usize = 12;
pub const FRONTIER_REACH_M: f64 = 1.5;

/// Whether a stored logit says observed free: seen, and not above 50/50.
pub fn is_free(c: i8) -> bool {
    c != GRID_UNKNOWN && !is_occupied(c)
}

/// A `nav_msgs/OccupancyGrid`'s cells into a logit grid: `-1` is unknown, above 50 occupied
/// ([`OCCUPIED_CELL`]), the rest free ([`FREE_CELL`]). The costmap reads the same three classes.
pub fn decode(
    w: u32,
    h: u32,
    res: f32,
    origin: (f64, f64),
    data: &[i8],
) -> Result<Grid<i8>, String> {
    let (width, height) = (w as usize, h as usize);
    if width == 0 || height == 0 || data.len() != width * height {
        return Err(format!(
            "malformed grid: {width}x{height} cells but {} values",
            data.len()
        ));
    }
    let res = f64::from(res);
    if !(res.is_finite() && res > 0.0) {
        return Err(format!("malformed grid: resolution {res}"));
    }
    let data = data
        .iter()
        .map(|&v| match v {
            -1 => GRID_UNKNOWN,
            51..=127 => OCCUPIED_CELL,
            _ => FREE_CELL,
        })
        .collect();
    Ok(Grid {
        origin_x: origin.0,
        origin_y: origin.1,
        res,
        width,
        height,
        data,
    })
}

/// The centre of cell `(ix, iy)`, which may be off the grid.
fn centre(g: &Grid<i8>, ix: i64, iy: i64) -> (f64, f64) {
    (
        g.origin_x + (ix as f64 + 0.5) * g.res,
        g.origin_y + (iy as f64 + 0.5) * g.res,
    )
}

/// Cell `(ix, iy)`'s value, `None` off the grid.
fn cell(g: &Grid<i8>, ix: i64, iy: i64) -> Option<i8> {
    (ix >= 0 && iy >= 0 && (ix as usize) < g.width && (iy as usize) < g.height)
        .then(|| g.at(ix as usize, iy as usize))
}

/// Whether every cell within `radius` of `(x, y)` is observed free. Off the grid, unknown and
/// occupied all fail, as they are lethal to the costmap under `UnknownPolicy::Forbid`.
pub fn known_free(g: &Grid<i8>, x: f64, y: f64, radius: f64) -> bool {
    let n = (radius / g.res).ceil() as i64;
    let Some((cx, cy)) = g.cell_of(x, y) else {
        return false;
    };
    for dy in -n..=n {
        for dx in -n..=n {
            let (ix, iy) = (cx as i64 + dx, cy as i64 + dy);
            let (px, py) = centre(g, ix, iy);
            if (px - x).hypot(py - y) > radius + g.res * 0.5 {
                continue;
            }
            if !cell(g, ix, iy).is_some_and(is_free) {
                return false;
            }
        }
    }
    true
}

/// For every cell what [`known_free`] says at its centre, at the cost of a few calls of it.
fn roomy(g: &Grid<i8>, radius: f64) -> Vec<bool> {
    let (w, h) = (g.width as i64, g.height as i64);
    let n = ((radius / g.res).ceil() as i64).min(w.max(h));
    let disc: Vec<(i64, i64)> = (-n..=n)
        .flat_map(|dy| (-n..=n).map(move |dx| (dx, dy)))
        .filter(|&(dx, dy)| (dx as f64).hypot(dy as f64) * g.res <= radius + g.res * 0.5)
        .collect();
    let free = |x: i64, y: i64| cell(g, x, y).is_some_and(is_free);
    let mut out: Vec<bool> = g.data.iter().map(|&c| is_free(c)).collect();
    for y in -1..=h {
        for x in -1..=w {
            // The nearest such cell to a free one always has a free cell at one of its sides.
            let rim = !free(x, y)
                && (free(x - 1, y) || free(x + 1, y) || free(x, y - 1) || free(x, y + 1));
            for &(dx, dy) in disc.iter().filter(|_| rim) {
                let (ix, iy) = (x + dx, y + dy);
                if ix >= 0 && iy >= 0 && ix < w && iy < h {
                    out[(iy * w + ix) as usize] = false;
                }
            }
        }
    }
    out
}

/// The nearest point to `(x, y)` that is [`known_free`] at `radius`, searched in a box out to
/// `reach` metres. `(x, y)` may be off the grid; the box never grows past `width + height` cells
/// each way, which from any cell on the grid covers all of it.
pub fn nearest_free(g: &Grid<i8>, x: f64, y: f64, radius: f64, reach: f64) -> Option<(f64, f64)> {
    nearest_where(g, x, y, reach, |ix, iy| {
        let (px, py) = g.center(ix, iy);
        known_free(g, px, py, radius)
    })
}

/// The centre of the nearest cell to `(x, y)` within `reach` that passes `ok`.
fn nearest_where(
    g: &Grid<i8>,
    x: f64,
    y: f64,
    reach: f64,
    ok: impl Fn(usize, usize) -> bool,
) -> Option<(f64, f64)> {
    let fx = ((x - g.origin_x) / g.res).floor();
    let fy = ((y - g.origin_y) / g.res).floor();
    let n = (reach / g.res).ceil();
    if !(fx.is_finite() && fy.is_finite() && n >= 0.0) {
        return None;
    }
    // The cells within `n` of the centre's cell that are on the grid: a query off the grid
    // still sees every cell its reach covers, and no cell off the grid is visited.
    let on_grid = |c: f64, len: usize| {
        let (lo, hi) = ((c - n).max(0.0), (c + n).min(len as f64 - 1.0));
        (lo <= hi).then_some((lo as i64, hi as i64))
    };
    let ((x0, x1), (y0, y1)) = (on_grid(fx, g.width)?, on_grid(fy, g.height)?);
    let mut best: Option<(f64, (f64, f64))> = None;
    for iy in y0..=y1 {
        for ix in x0..=x1 {
            let p = centre(g, ix, iy);
            let d = (p.0 - x).hypot(p.1 - y);
            if d > reach || best.as_ref().is_some_and(|(b, _)| d >= *b) {
                continue;
            }
            if ok(ix as usize, iy as usize) {
                best = Some((d, p));
            }
        }
    }
    best.map(|(_, p)| p)
}

/// The nearest occupied cell within `radius` of `(x, y)`, if any. Unknown does not count.
pub fn occupied_within(g: &Grid<i8>, x: f64, y: f64, radius: f64) -> Option<(f64, f64)> {
    let (cx, cy) = g.cell_of(x, y)?;
    let n = (radius / g.res).ceil() as i64;
    let mut best: Option<(f64, (f64, f64))> = None;
    for dy in -n..=n {
        for dx in -n..=n {
            let (ix, iy) = (cx as i64 + dx, cy as i64 + dy);
            if !cell(g, ix, iy).is_some_and(is_occupied) {
                continue;
            }
            let p = centre(g, ix, iy);
            let d = (p.0 - x).hypot(p.1 - y);
            if d <= radius + g.res * 0.5 && best.is_none_or(|(b, _)| d < b) {
                best = Some((d, p));
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Frontiers seen from `from`: free cells beside unknown (4-neighbour), grouped 8-connected,
/// groups under `min_cells` dropped (speckle), the largest [`MAX_FRONTIERS`] with a goal kept.
/// Each gets a goal [`nearest_free`] at `clearance` within [`FRONTIER_REACH_M`] of its centroid
/// (a cell on the edge itself never passes clearance); a group with none is dropped. Nearest
/// goal first.
pub fn frontiers(g: &Grid<i8>, from: Pose2, clearance: f64, min_cells: usize) -> Vec<Frontier> {
    let free = |x, y| nearest_free(g, x, y, clearance, FRONTIER_REACH_M);
    let mut out: Vec<Frontier> = largest_first(g, from, min_cells, free)
        .take(MAX_FRONTIERS)
        .collect();
    out.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    out
}

/// Whether cell `(ix, iy)` is free and beside unknown (4-neighbour). Off the grid is past the map's
/// window, not a frontier: it would ring every border.
fn on_edge(g: &Grid<i8>, ix: i64, iy: i64) -> bool {
    cell(g, ix, iy).is_some_and(is_free)
        && [(1, 0), (-1, 0), (0, 1), (0, -1)]
            .iter()
            .any(|(dx, dy)| cell(g, ix + dx, iy + dy) == Some(GRID_UNKNOWN))
}

/// Whether a cell in the square out to `reach` metres each way of `(x, y)` is [`on_edge`]. False
/// from off the grid.
fn edge_within(g: &Grid<i8>, x: f64, y: f64, reach: f64) -> bool {
    let Some((cx, cy)) = g.cell_of(x, y) else {
        return false;
    };
    let (cx, cy) = (cx as i64, cy as i64);
    let n = ((reach / g.res) as i64).min(g.width.max(g.height) as i64);
    (cy - n..=cy + n).any(|iy| (cx - n..=cx + n).any(|ix| on_edge(g, ix, iy)))
}

/// Every frontier [`frontiers`] picks from, largest first. `free` is the spot to look from
/// nearest a point.
fn largest_first(
    g: &Grid<i8>,
    from: Pose2,
    min_cells: usize,
    free: impl Fn(f64, f64) -> Option<(f64, f64)>,
) -> impl Iterator<Item = Frontier> {
    let (w, h) = (g.width, g.height);
    let edge: Vec<bool> = (0..w * h)
        .map(|i| on_edge(g, (i % w) as i64, (i / w) as i64))
        .collect();
    let mut seen = vec![false; w * h];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for start in 0..w * h {
        if !edge[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let (mut stack, mut group) = (vec![start], Vec::new());
        while let Some(i) = stack.pop() {
            group.push(i);
            let (ix, iy) = ((i % w) as i64, (i / w) as i64);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (ix + dx, iy + dy);
                    if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if edge[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        if group.len() >= min_cells {
            groups.push(group);
        }
    }
    groups.sort_by_key(|group| std::cmp::Reverse(group.len()));
    groups.into_iter().filter_map(move |group| {
        let n = group.len() as f64;
        let (sx, sy) = group.iter().fold((0.0, 0.0), |(sx, sy), &i| {
            let p = g.center(i % w, i / w);
            (sx + p.0, sy + p.1)
        });
        let (x, y) = (sx / n, sy / n);
        let (gx, gy) = free(x, y)?;
        let from_base = |p: &(f64, f64)| (p.0 - from.x_m).hypot(p.1 - from.y_m);
        let nearest = group
            .iter()
            .map(|&i| g.center(i % w, i / w))
            .min_by(|a, b| from_base(a).total_cmp(&from_base(b)))?;
        Some(Frontier {
            x,
            y,
            cells: group.len(),
            goal: facing((gx, gy), (x, y)),
            distance_m: (gx - from.x_m).hypot(gy - from.y_m),
            nearest,
        })
    })
}

/// A pose at `at` that looks at `to`.
fn facing(at: (f64, f64), to: (f64, f64)) -> Pose2 {
    Pose2 {
        x_m: at.0,
        y_m: at.1,
        theta_rad: (to.1 - at.1).atan2(to.0 - at.0),
    }
}

/// Metres of `path` (a polyline) that run over unknown or off-grid space, sampled at half a cell.
pub fn unknown_m(g: &Grid<i8>, path: &[(f64, f64)]) -> f64 {
    // Each segment is cut into equal pieces of at most half a cell, a piece counted whole
    // when its midpoint is unknown.
    let step = g.res / 2.0;
    let mut total = 0.0;
    for seg in path.windows(2) {
        let (a, b) = (seg[0], seg[1]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = dx.hypot(dy);
        let n = (len / step).ceil().max(1.0) as usize;
        let ds = len / n as f64;
        for i in 0..n {
            let t = (i as f64 + 0.5) / n as f64;
            let v = g.at_xy(a.0 + t * dx, a.1 + t * dy);
            if v.is_none_or(|c| c == GRID_UNKNOWN) {
                total += ds;
            }
        }
    }
    total
}

/// Where observed free floor meets space nobody has seen, and the goal to look past it from.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Frontier {
    /// Centroid of the frontier cells, nav's frame.
    pub x: f64,
    pub y: f64,
    /// Frontier cells in the cluster: how much unknown edge one visit can open.
    pub cells: usize,
    /// A known-free point with clearance near the centroid, facing it.
    pub goal: Pose2,
    /// From the base to the goal, straight line.
    pub distance_m: f64,
    /// The frontier cell nearest the base (the first of equals in scan order).
    pub nearest: (f64, f64),
}

/// A goal beside the frontier's nearest cell instead of its centroid: the nearest spot with
/// `clearance` observed free within [`FRONTIER_REACH_M`] of [`Frontier::nearest`], facing it.
pub fn approach_goal(g: &Grid<i8>, f: &Frontier, clearance: f64) -> Option<Pose2> {
    let (nx, ny) = f.nearest;
    nearest_free(g, nx, ny, clearance, FRONTIER_REACH_M).map(|at| facing(at, f.nearest))
}

/// Goals worth setting, nearest frontier first: each frontier's own goal, or its
/// [`approach_goal`] when the own goal is within `reached_m` of `from` or of a point in `skip`; a
/// frontier with neither is left out. `skip` is where earlier goals ended without one new cell.
///
/// At a short sight a frontier's own goal (the free spot nearest its centroid) can be where the
/// base already stands: set again, it is reached at once and opens nothing. This picks the spot
/// beside the frontier's nearest edge instead, or moves on.
pub fn next_goals(
    g: &Grid<i8>,
    from: Pose2,
    clearance: f64,
    min_cells: usize,
    reached_m: f64,
    skip: &[(f64, f64)],
) -> Vec<Pose2> {
    let worth = |p: Pose2| {
        (p.x_m - from.x_m).hypot(p.y_m - from.y_m) > reached_m
            && !skip
                .iter()
                .any(|s| (s.0 - p.x_m).hypot(s.1 - p.y_m) <= reached_m)
    };
    let mut out = Vec::new();
    for f in frontiers(g, from, clearance, min_cells) {
        if worth(f.goal) {
            out.push(f.goal);
        } else if let Some(a) = approach_goal(g, &f, clearance)
            && worth(a)
        {
            out.push(a);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::path_length;
    use crate::test_support::pose;

    /// A 40x40 grid of 0.1 m cells over (-2, -2)..(2, 2): free, a wall column at x ~ 1.0, and an
    /// unknown patch in the corner x, y > 1.4.
    fn world() -> Grid<i8> {
        let mut data = vec![0i8; 40 * 40];
        for iy in 0..40 {
            data[iy * 40 + 30] = 100;
        }
        for iy in 35..40 {
            for ix in 35..40 {
                data[iy * 40 + ix] = -1;
            }
        }
        decode(40, 40, 0.1, (-2.0, -2.0), &data).unwrap()
    }

    #[test]
    fn the_wire_decodes_unknown_occupied_and_free() {
        let g = decode(3, 1, 0.05, (0.0, 0.0), &[-1, 51, 50]).unwrap();
        assert_eq!(g.data, vec![GRID_UNKNOWN, OCCUPIED_CELL, FREE_CELL]);
        let g = decode(4, 1, 0.05, (0.0, 0.0), &[0, 100, 127, -128]).unwrap();
        assert_eq!(
            g.data,
            vec![FREE_CELL, OCCUPIED_CELL, OCCUPIED_CELL, FREE_CELL]
        );
        assert!(decode(2, 2, 0.05, (0.0, 0.0), &[0; 3]).is_err());
        assert!(decode(2, 1, 0.0, (0.0, 0.0), &[0; 2]).is_err());
    }

    #[test]
    fn known_free_fails_on_unknown_occupied_and_off_grid() {
        let g = world();
        assert!(known_free(&g, 0.0, 0.0, 0.42));
        assert!(!known_free(&g, 1.0, 0.0, 0.42), "wall");
        assert!(!known_free(&g, 1.8, 1.8, 0.1), "unknown");
        assert!(!known_free(&g, 1.5, 0.0, 0.42), "wall within the radius");
        assert!(
            !known_free(&g, -1.9, 0.0, 0.42),
            "footprint leaves the grid"
        );
        assert!(!known_free(&g, 9.0, 0.0, 0.1), "off the grid");
        assert!(nearest_free(&g, 1.0, 0.0, 0.42, 1.5).is_some_and(|(x, _)| x < 0.6));
        // Half a cell off the west edge, the free cells just inside are within reach.
        assert!(nearest_free(&g, -2.05, 0.0, 0.1, 0.5).is_some_and(|(x, _)| x > -2.0));
        // Far more cells off the grid than it has, with the grid within reach.
        assert!(nearest_free(&g, -17.0, 0.0, 0.1, 15.5).is_some_and(|(x, _)| x > -2.0));
        assert_eq!(nearest_free(&g, -17.0, 0.0, 0.1, 14.5), None);
    }

    #[test]
    fn roomy_says_of_every_cell_what_known_free_says_at_its_centre() {
        let g = world();
        for radius in [0.0, 0.1, 0.42] {
            for (i, &r) in roomy(&g, radius).iter().enumerate() {
                let (x, y) = g.center(i % g.width, i / g.width);
                assert_eq!(r, known_free(&g, x, y, radius), "{radius} at ({x}, {y})");
            }
        }
    }

    #[test]
    fn a_path_through_unknown_counts_its_unknown_metres() {
        let g = world();
        assert_eq!(unknown_m(&g, &[(0.0, 0.0), (0.0, 1.0)]), 0.0);
        let u = unknown_m(&g, &[(1.6, 0.0), (1.6, 1.9)]);
        assert!((0.35..0.5).contains(&u), "{u}");
        assert!(
            unknown_m(&g, &[(0.0, 0.0), (9.0, 0.0)]) > 6.9,
            "off-grid is unknown"
        );
    }

    /// 30x30 at 0.1 m from (0, 0): free left of x = 1.5, unknown right of it, one unknown
    /// speckle cell at (0.35, 0.35).
    fn half_seen() -> Grid<i8> {
        let mut data = vec![0i8; 30 * 30];
        for iy in 0..30 {
            for ix in 15..30 {
                data[iy * 30 + ix] = -1;
            }
        }
        data[3 * 30 + 3] = -1;
        decode(30, 30, 0.1, (0.0, 0.0), &data).unwrap()
    }

    #[test]
    fn a_frontier_is_the_seen_edge_with_a_clear_goal_facing_it_and_speckle_is_not() {
        let g = half_seen();
        let f = frontiers(&g, pose(0.5, 1.5, 0.0), 0.42, 5);
        assert_eq!(
            f.len(),
            1,
            "the speckle's 4 edge cells are under min_cells: {f:?}"
        );
        let f = &f[0];
        assert_eq!(f.cells, 30, "the column x = 1.45, not the grid's border");
        assert!(
            (f.x - 1.45).abs() < 1e-6 && (f.y - 1.5).abs() < 1e-6,
            "{f:?}"
        );
        assert!(
            known_free(&g, f.goal.x_m, f.goal.y_m, 0.42),
            "the goal passes clearance"
        );
        assert!(
            f.goal.x_m < 1.06 && f.goal.x_m > 0.8,
            "as near the edge as clearance allows: {f:?}"
        );
        assert!(
            f.goal.theta_rad.to_degrees().abs() < 10.0,
            "facing +x, the unknown: {f:?}"
        );
        assert_eq!(
            frontiers(&g, pose(0.5, 1.5, 0.0), 0.42, 4).len(),
            2,
            "the speckle at min_cells 4"
        );
    }

    #[test]
    fn the_nearest_cell_is_a_cell_of_the_group_and_the_nearest_of_them() {
        let g = half_seen();
        let from = pose(0.5, 0.4, 0.0);
        let f = frontiers(&g, from, 0.42, 5);
        let (nx, ny) = f[0].nearest;
        assert!(
            (nx - 1.45).abs() < 1e-6 && (ny - 0.35).abs() < 1e-6,
            "{f:?}"
        );
        let (ix, iy) = g.cell_of(nx, ny).unwrap();
        assert!(is_free(g.at(ix, iy)));
        assert_eq!(g.at(ix + 1, iy), GRID_UNKNOWN);
        // No cell of the column is nearer.
        for iy in 0..30 {
            let (x, y) = g.center(14, iy);
            assert!((x - 0.5).hypot(y - 0.4) >= (nx - 0.5).hypot(ny - 0.4));
        }
    }

    #[test]
    fn standing_on_a_frontier_goal_gives_the_approach_goal_and_skips_are_kept_off() {
        let g = half_seen();
        let f = frontiers(&g, pose(0.5, 0.4, 0.0), 0.42, 5)[0];
        let reached_m = 0.25;
        // The own goal ended with nothing new: the approach goal instead, beside the edge cell
        // nearest the base.
        let ended = [(f.goal.x_m, f.goal.y_m)];
        let goals = next_goals(&g, pose(0.5, 0.4, 0.0), 0.42, 5, reached_m, &ended);
        let a = approach_goal(&g, &f, 0.42).unwrap();
        assert_eq!(goals, vec![a]);
        assert!((a.x_m - f.goal.x_m).hypot(a.y_m - f.goal.y_m) > reached_m);
        // Standing on the own goal it is not set again. Here the edge cell nearest the base is
        // straight ahead, so the approach goal is that same spot and nothing is set.
        let on = f.goal;
        assert!(next_goals(&g, on, 0.42, 5, reached_m, &[]).is_empty());
        assert!(known_free(&g, a.x_m, a.y_m, 0.42));
        // Facing the nearest cell.
        let (nx, ny) = f.nearest;
        assert!((a.theta_rad - (ny - a.y_m).atan2(nx - a.x_m)).abs() < 1e-12);
        // Both kept off by a skip: no goal.
        let skip = [(f.goal.x_m, f.goal.y_m), (a.x_m, a.y_m)];
        assert!(next_goals(&g, pose(0.5, 0.4, 0.0), 0.42, 5, reached_m, &skip).is_empty());
        // From anywhere, never a goal within reached_m of the base or of a skip point.
        for (k, from) in [
            pose(0.4, 0.4, 0.0),
            pose(0.9, 1.5, 1.0),
            pose(1.0, 2.6, -2.0),
        ]
        .into_iter()
        .enumerate()
        {
            let skip = [(f.goal.x_m, f.goal.y_m + 0.1 * k as f64)];
            for goal in next_goals(&g, from, 0.42, 4, reached_m, &skip) {
                assert!((goal.x_m - from.x_m).hypot(goal.y_m - from.y_m) > reached_m);
                assert!((goal.x_m - skip[0].0).hypot(goal.y_m - skip[0].1) > reached_m);
            }
        }
    }

    #[test]
    fn standing_on_the_own_goal_of_a_ring_frontier_gives_the_approach_goal() {
        // A 1.5 m disc of seen floor in unknown space: the frontier rings it, its centroid and
        // its own goal are the disc's centre, where the base stands.
        let mut g = Grid::new(0.0, 0.0, 0.1, 60, 60, GRID_UNKNOWN);
        for iy in 0..60 {
            for ix in 0..60 {
                let (x, y) = g.center(ix, iy);
                if (x - 3.0).hypot(y - 3.0) <= 1.5 {
                    g.data[iy * 60 + ix] = FREE_CELL;
                }
            }
        }
        let base = pose(3.0, 3.0, 0.0);
        let f = frontiers(&g, base, 0.42, 5);
        assert_eq!(f.len(), 1, "{f:?}");
        let own = f[0].goal;
        assert!((own.x_m - 3.0).hypot(own.y_m - 3.0) <= 0.25, "{own:?}");
        let a = approach_goal(&g, &f[0], 0.42).expect("a spot near the ring");
        assert!((a.x_m - 3.0).hypot(a.y_m - 3.0) > 0.25, "{a:?}");
        assert_eq!(next_goals(&g, base, 0.42, 5, 0.25, &[]), vec![a]);
    }

    #[test]
    fn a_polyline_has_the_sum_of_its_segment_lengths() {
        assert_eq!(path_length(&[]), 0.0);
        assert!((path_length(&[(0.0, 0.0), (3.0, 4.0), (3.0, 5.0)]) - 6.0).abs() < 1e-12);
    }

    #[test]
    fn the_nearest_occupied_cell_is_found_within_the_radius_only() {
        let g = world();
        let (x, _) = occupied_within(&g, 0.8, 0.0, 0.3).expect("the wall column");
        assert!((x - 1.05).abs() < 1e-6, "{x}");
        assert!(occupied_within(&g, 0.0, 0.0, 0.3).is_none());
    }

    /// The queries read a cell's class, not [`decode`]'s two values: a grid of real logits (free
    /// -10, occupied 54, as the simulator's worlds are) answers as its decoded twin does.
    #[test]
    fn the_queries_read_any_logit_by_its_class() {
        let decoded = half_seen();
        let mut logits = decoded.clone();
        for c in &mut logits.data {
            *c = match *c {
                GRID_UNKNOWN => GRID_UNKNOWN,
                c if is_occupied(c) => 54,
                _ => -10,
            };
        }
        logits.data[10 * 30 + 5] = 54;
        let mut decoded = decoded;
        decoded.data[10 * 30 + 5] = OCCUPIED_CELL;
        assert_eq!(
            frontiers(&logits, pose(0.5, 1.5, 0.0), 0.42, 5),
            frontiers(&decoded, pose(0.5, 1.5, 0.0), 0.42, 5)
        );
        assert!(!frontiers(&logits, pose(0.5, 1.5, 0.0), 0.42, 5).is_empty());
        assert!(known_free(&logits, 0.6, 2.4, 0.3));
        assert!(!known_free(&logits, 0.55, 1.05, 0.3), "the occupied cell");
        let (x, y) = occupied_within(&logits, 0.75, 1.05, 0.3).expect("the occupied cell");
        assert!(
            (x - 0.55).abs() < 1e-6 && (y - 1.05).abs() < 1e-6,
            "{x} {y}"
        );
        assert_eq!(
            nearest_free(&logits, 0.55, 1.05, 0.2, 1.0),
            nearest_free(&decoded, 0.55, 1.05, 0.2, 1.0)
        );
        assert!(unknown_m(&logits, &[(1.0, 1.0), (2.0, 1.0)]) > 0.45);
    }
}
