//! Grid queries on the log-odds grid, as pure functions: observed-free tests, the nearest free
//! point, the nearest occupied cell, frontiers (where observed free floor meets space nobody has
//! seen) and the metres of a path over unknown space. Nothing here touches a bus or a clock.
//!
//! A cell is read as the costmap reads it under its default threshold: [`GRID_UNKNOWN`] is never
//! seen, a logit above zero occupied ([`is_occupied`]), anything else observed free
//! ([`is_free`]). Off the grid is as unknown as [`GRID_UNKNOWN`].

use nav_core::cells::{CLEARED_LOGIT, GRID_UNKNOWN, is_occupied};

use crate::{Grid, Pose2};

/// What [`decode`] writes for an occupied cell and for a free one: the weakest logit of each.
pub const OCCUPIED: i8 = 1;
pub const FREE: i8 = CLEARED_LOGIT;
/// Frontier groups kept (largest first) and how far from a centroid its goal may be, metres.
pub const MAX_FRONTIERS: usize = 12;
pub const FRONTIER_REACH_M: f64 = 1.5;

/// Whether a stored logit says observed free: seen, and not above 50/50.
pub fn is_free(c: i8) -> bool {
    c != GRID_UNKNOWN && !is_occupied(c)
}

/// A `nav_msgs/OccupancyGrid`'s cells into a logit grid: `-1` is unknown, above 50 occupied
/// ([`OCCUPIED`]), the rest free ([`FREE`]). The costmap reads the same three classes.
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
            51..=127 => OCCUPIED,
            _ => FREE,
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

/// The nearest point to `(x, y)` that is [`known_free`] at `radius`, searched in a box out to
/// `reach` metres.
pub fn nearest_free(g: &Grid<i8>, x: f64, y: f64, radius: f64, reach: f64) -> Option<(f64, f64)> {
    let mut best: Option<(f64, (f64, f64))> = None;
    let n = (reach / g.res).ceil() as i64;
    let (cx, cy) = g.cell_of(x, y)?;
    for dy in -n..=n {
        for dx in -n..=n {
            let (ix, iy) = (cx as i64 + dx, cy as i64 + dy);
            if cell(g, ix, iy).is_none() {
                continue;
            }
            let p = centre(g, ix, iy);
            let d = (p.0 - x).hypot(p.1 - y);
            if d > reach || best.as_ref().is_some_and(|(b, _)| d >= *b) {
                continue;
            }
            if known_free(g, p.0, p.1, radius) {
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
    let (w, h) = (g.width, g.height);
    // Off the grid is past the map's window, not a frontier: it would ring every border.
    let unknown = |ix: i64, iy: i64| cell(g, ix, iy) == Some(GRID_UNKNOWN);
    let edge: Vec<bool> = (0..w * h)
        .map(|i| {
            let (ix, iy) = ((i % w) as i64, (i / w) as i64);
            is_free(g.data[i])
                && [(1, 0), (-1, 0), (0, 1), (0, -1)]
                    .iter()
                    .any(|(dx, dy)| unknown(ix + dx, iy + dy))
        })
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
    let mut out: Vec<Frontier> = groups
        .iter()
        .filter_map(|group| {
            let n = group.len() as f64;
            let (sx, sy) = group.iter().fold((0.0, 0.0), |(sx, sy), &i| {
                let p = g.center(i % w, i / w);
                (sx + p.0, sy + p.1)
            });
            let (x, y) = (sx / n, sy / n);
            let (gx, gy) = nearest_free(g, x, y, clearance, FRONTIER_REACH_M)?;
            Some(Frontier {
                x,
                y,
                cells: group.len(),
                goal: Pose2 {
                    x_m: gx,
                    y_m: gy,
                    theta_rad: (y - gy).atan2(x - gx),
                },
                distance_m: (gx - from.x_m).hypot(gy - from.y_m),
            })
        })
        .take(MAX_FRONTIERS)
        .collect();
    out.sort_by(|a, b| a.distance_m.total_cmp(&b.distance_m));
    out
}

/// Metres of `path` (a polyline) that run over unknown or off-grid space, sampled at half a cell.
pub fn unknown_m(g: &Grid<i8>, path: &[(f64, f64)]) -> f64 {
    unknown_along(g, path, g.res / 2.0)
}

/// Metres of `path` over unknown or off-grid cells of `g`: each segment cut into equal pieces no
/// longer than `step`, a piece counted whole when its midpoint is unknown.
pub(crate) fn unknown_along(g: &Grid<i8>, path: &[(f64, f64)], step: f64) -> f64 {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::path_length;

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
        assert_eq!(g.data, vec![GRID_UNKNOWN, OCCUPIED, FREE]);
        let g = decode(4, 1, 0.05, (0.0, 0.0), &[0, 100, 127, -128]).unwrap();
        assert_eq!(g.data, vec![FREE, OCCUPIED, OCCUPIED, FREE]);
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

    fn pose(x_m: f64, y_m: f64) -> Pose2 {
        Pose2 {
            x_m,
            y_m,
            theta_rad: 0.0,
        }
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
        let f = frontiers(&g, pose(0.5, 1.5), 0.42, 5);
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
            frontiers(&g, pose(0.5, 1.5), 0.42, 4).len(),
            2,
            "the speckle at min_cells 4"
        );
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
        decoded.data[10 * 30 + 5] = OCCUPIED;
        assert_eq!(
            frontiers(&logits, pose(0.5, 1.5), 0.42, 5),
            frontiers(&decoded, pose(0.5, 1.5), 0.42, 5)
        );
        assert!(!frontiers(&logits, pose(0.5, 1.5), 0.42, 5).is_empty());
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
