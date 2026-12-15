//! Speckle filter (nav2 `DenoiseLayer`): small occupied groups in free space are sensor noise, and
//! once inflated for the footprint one such cell can block the start or the goal. [`SpeckFilter`] adds
//! persistence: a group with a cell occupied in `hits` of the last `window` grids is kept, so a
//! real thin obstacle (a chair leg) reaches the guard after `hits` grids even while it flickers;
//! "in a row" would let a leg that blinked once a window stay out for good. It filters what the
//! planner, the path check and the guard read past the near field (the caller builds the crops).

use std::collections::HashSet;

use crate::cells::{GRID_UNKNOWN, is_occupied};

use crate::Grid;
use crate::costmap::FREE_LOGIT;

/// Set every 8-connected occupied group of fewer than `min_group_cells` cells to [`FREE_LOGIT`]
/// (seen free, never unknown), but only when most of the group's 8-neighbour ring is observed
/// free; otherwise it may be a real obstacle at the edge of what is known.
/// `min_group_cells <= 1` returns `logits` unchanged.
pub fn denoise(logits: &Grid<i8>, min_group_cells: usize) -> Grid<i8> {
    denoise_keeping(logits, min_group_cells, |_| false)
}

/// [`denoise`], except a group with any cell for which `keep(index)` holds stays.
pub fn denoise_keeping(
    logits: &Grid<i8>,
    min_group_cells: usize,
    keep: impl Fn(usize) -> bool,
) -> Grid<i8> {
    let mut out = logits.clone();
    if min_group_cells <= 1 {
        return out;
    }
    let (w, h) = (logits.width, logits.height);
    let mut seen = vec![false; w * h];
    for start in 0..w * h {
        if seen[start] || !is_occupied(logits.data[start]) {
            continue;
        }
        let mut group = vec![start];
        seen[start] = true;
        let mut i = 0;
        while i < group.len() {
            let (x, y) = ((group[i] % w) as isize, (group[i] / w) as isize);
            i += 1;
            for (nx, ny) in neighbours(x, y, w, h) {
                let n = ny * w + nx;
                if !seen[n] && is_occupied(logits.data[n]) {
                    seen[n] = true;
                    group.push(n);
                }
            }
        }
        if group.len() >= min_group_cells || group.iter().any(|&c| keep(c)) {
            continue;
        }
        let members: HashSet<usize> = group.iter().copied().collect();
        let mut ring = HashSet::new();
        for &c in &group {
            for (nx, ny) in neighbours((c % w) as isize, (c / w) as isize, w, h) {
                let n = ny * w + nx;
                if !members.contains(&n) {
                    ring.insert(n);
                }
            }
        }
        let free = ring
            .iter()
            .filter(|&&n| logits.data[n] != GRID_UNKNOWN && logits.data[n] <= 0)
            .count();
        if free * 2 > ring.len() {
            for &c in &group {
                out.data[c] = FREE_LOGIT;
            }
        }
    }
    out
}

/// [`denoise`] with memory: per cell, which of the last `window` grids had it occupied (a bit
/// each, newest lowest), keyed by ABSOLUTE cell so a window recentre keeps it. A speck seen once
/// in a window is glare; one seen `hits` times is an obstacle.
#[derive(Clone, Debug, Default)]
pub struct SpeckFilter {
    min_group_cells: usize,
    hits: u32,
    window: u32,
    /// Absolute cell of `streak`'s (0, 0), its size and resolution.
    origin: (i64, i64),
    size: (usize, usize),
    res: f64,
    streak: Vec<u8>,
}

/// The longest window a cell's history byte holds.
pub const SPECK_WINDOW_MAX: u32 = 8;

impl SpeckFilter {
    /// `min_group_cells <= 1` filters nothing; `hits` 0 keeps no speck for persisting. `hits` is
    /// clamped to [`SPECK_WINDOW_MAX`], the most a cell's history holds, and `window` to
    /// `hits..=SPECK_WINDOW_MAX`.
    pub fn new(min_group_cells: usize, hits: u32, window: u32) -> Self {
        let hits = hits.min(SPECK_WINDOW_MAX);
        Self {
            min_group_cells,
            hits,
            window: window.clamp(hits.max(1), SPECK_WINDOW_MAX),
            ..Self::default()
        }
    }

    pub fn min_group_cells(&self) -> usize {
        self.min_group_cells
    }

    /// Record `raw`'s occupied cells, then denoise it keeping every group with a cell occupied in
    /// `hits` of the last `window` grids (this one included).
    pub fn update(&mut self, raw: &Grid<i8>) -> Grid<i8> {
        if self.min_group_cells <= 1 {
            return raw.clone();
        }
        self.rekey(raw);
        let mask = ((1u32 << self.window) - 1) as u8;
        for (s, &c) in self.streak.iter_mut().zip(&raw.data) {
            *s = ((*s << 1) | u8::from(is_occupied(c))) & mask;
        }
        let (streak, k) = (&self.streak, self.hits);
        denoise_keeping(raw, self.min_group_cells, |i| {
            k > 0 && streak[i].count_ones() >= k
        })
    }

    /// Move the counts onto `raw`'s window: the overlap keeps them, the rest starts at 0.
    fn rekey(&mut self, raw: &Grid<i8>) {
        let origin = (
            (raw.origin_x / raw.res).round() as i64,
            (raw.origin_y / raw.res).round() as i64,
        );
        let size = (raw.width, raw.height);
        if (origin, size) == (self.origin, self.size) && raw.res == self.res {
            return;
        }
        let mut next = vec![0u8; raw.width * raw.height];
        if raw.res == self.res {
            for y in 0..raw.height {
                for x in 0..raw.width {
                    let ox = origin.0 + x as i64 - self.origin.0;
                    let oy = origin.1 + y as i64 - self.origin.1;
                    if ox >= 0
                        && oy >= 0
                        && (ox as usize) < self.size.0
                        && (oy as usize) < self.size.1
                    {
                        next[y * raw.width + x] =
                            self.streak[oy as usize * self.size.0 + ox as usize];
                    }
                }
            }
        }
        (self.origin, self.size, self.res, self.streak) = (origin, size, raw.res, next);
    }
}

/// `filtered` with `raw`'s cells back wherever the cell centre is within `r_m` of `(x, y)`: the
/// near field, where a speck the filter is still waiting on could be under the base before its
/// second sighting. Same window placement assumed (`SpeckFilter::update`'s output); a mismatch
/// returns `raw` whole, the safe side.
pub fn with_raw_near(filtered: &Grid<i8>, raw: &Grid<i8>, x: f64, y: f64, r_m: f64) -> Grid<i8> {
    let same = filtered.width == raw.width
        && filtered.height == raw.height
        && filtered.res == raw.res
        && filtered.origin_x == raw.origin_x
        && filtered.origin_y == raw.origin_y;
    if !same {
        return raw.clone();
    }
    let mut out = filtered.clone();
    let n = (r_m / raw.res).ceil() as isize + 1;
    let cx = ((x - raw.origin_x) / raw.res).floor() as isize;
    let cy = ((y - raw.origin_y) / raw.res).floor() as isize;
    for iy in (cy - n).max(0)..(cy + n + 1).min(raw.height as isize) {
        for ix in (cx - n).max(0)..(cx + n + 1).min(raw.width as isize) {
            let (px, py) = raw.center(ix as usize, iy as usize);
            if (px - x).hypot(py - y) <= r_m {
                let i = iy as usize * raw.width + ix as usize;
                out.data[i] = raw.data[i];
            }
        }
    }
    out
}

fn neighbours(x: isize, y: isize, w: usize, h: usize) -> impl Iterator<Item = (usize, usize)> {
    (-1..=1isize)
        .flat_map(move |dy| (-1..=1isize).map(move |dx| (dx, dy)))
        .filter(|&d| d != (0, 0))
        .map(move |(dx, dy)| (x + dx, y + dy))
        .filter(move |&(nx, ny)| nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize)
        .map(|(nx, ny)| (nx as usize, ny as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::costmap::{CostParams, UnknownPolicy, costmap};
    use crate::test_support::OCC;

    fn free(w: usize, h: usize) -> Grid<i8> {
        Grid::new(0.0, 0.0, 0.05, w, h, -10)
    }

    #[test]
    fn a_one_cell_speckle_in_free_space_is_removed() {
        let mut g = free(9, 9);
        g.data[4 * 9 + 4] = OCC;
        let d = denoise(&g, 2);
        assert_eq!(d.data[4 * 9 + 4], FREE_LOGIT);
        assert!(d.data.iter().all(|&c| c <= 0));
        // And min_group_cells <= 1 is a no-op.
        assert_eq!(denoise(&g, 1), g);
        assert_eq!(denoise(&g, 0), g);
    }

    #[test]
    fn a_two_cell_group_survives_min_group_cells_2() {
        let mut g = free(9, 9);
        g.data[4 * 9 + 4] = OCC;
        g.data[4 * 9 + 5] = OCC;
        assert_eq!(denoise(&g, 2), g);
        // A diagonal pair is 8-connected, so also one group of two.
        let mut d = free(9, 9);
        d.data[3 * 9 + 3] = OCC;
        d.data[4 * 9 + 4] = OCC;
        assert_eq!(denoise(&d, 2), d);
        // At min 3 the pair goes.
        assert!(denoise(&g, 3).data.iter().all(|&c| c <= 0));
    }

    #[test]
    fn a_speckle_bordering_unknown_is_kept() {
        let mut g = free(9, 9);
        g.data[4 * 9 + 4] = OCC;
        // 5 of the 8 ring cells unknown: no free majority.
        for (x, y) in [(3, 3), (4, 3), (5, 3), (3, 4), (5, 4)] {
            g.data[y * 9 + x] = GRID_UNKNOWN;
        }
        assert_eq!(denoise(&g, 2), g);
    }

    #[test]
    fn denoise_never_emits_unknown_and_leaves_big_walls() {
        let mut g = free(12, 12);
        g.data[0] = GRID_UNKNOWN;
        g.data[5 * 12 + 5] = OCC;
        for x in 2..9 {
            g.data[9 * 12 + x] = OCC;
        }
        let d = denoise(&g, 3);
        assert_eq!(d.data[0], GRID_UNKNOWN);
        for (a, b) in g.data.iter().zip(&d.data) {
            assert!(*b != GRID_UNKNOWN || *a == GRID_UNKNOWN);
        }
        assert_eq!(d.data[5 * 12 + 5], FREE_LOGIT);
        assert!((2..9).all(|x| d.data[9 * 12 + x] == OCC));
    }

    #[test]
    fn a_denoised_speckle_no_longer_inflates() {
        let mut g = free(40, 40);
        g.data[20 * 40 + 20] = OCC;
        let p = CostParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..CostParams::default()
        };
        assert_eq!(
            costmap(&g, &p).data[20 * 40 + 21],
            crate::costmap::INSCRIBED
        );
        assert_eq!(costmap(&denoise(&g, 2), &p).data[20 * 40 + 21], 0);
    }

    /// The flicker cases, at 2 of 4: a speck seen once per window
    /// is dropped, one that flickers on every other grid (a thin leg at the grid's confirm edge)
    /// is kept from its second sighting, a steady one from its second grid, a two-cell leg at once.
    #[test]
    fn a_speck_is_kept_once_seen_twice_in_four_grids_and_a_two_cell_leg_at_once() {
        let mut g = free(12, 12);
        g.data[5 * 12 + 5] = OCC;
        let run = |pattern: &[bool]| {
            let mut f = SpeckFilter::new(2, 2, 4);
            pattern
                .iter()
                .map(|&on| {
                    let mut gk = g.clone();
                    if !on {
                        gk.data[5 * 12 + 5] = -10;
                    }
                    f.update(&gk).data[5 * 12 + 5] == OCC
                })
                .collect::<Vec<_>>()
        };
        // Once every 4 grids: glare, never kept.
        let once = [true, false, false, false, true, false, false, false];
        assert!(run(&once).iter().all(|&k| !k));
        // Every other grid: "3 in a row" would never keep it; 2 of 4 keeps it from its second
        // sighting.
        let blink = [true, false, true, false, true, false];
        assert_eq!(run(&blink), [false, false, true, false, true, false]);
        // Steady: from its second grid.
        assert_eq!(run(&[true; 4]), [false, true, true, true]);
        // A two-cell leg: kept on its first grid.
        let mut leg = free(12, 12);
        leg.data[7 * 12 + 2] = OCC;
        leg.data[8 * 12 + 2] = OCC;
        assert_eq!(SpeckFilter::new(2, 2, 4).update(&leg), leg);
    }

    /// A recentre moves the window under the counts: a steady speck stays counted in absolute
    /// cells, and a speck newly in view starts from zero.
    #[test]
    fn the_persistence_count_survives_a_window_shift() {
        let mut f = SpeckFilter::new(2, 3, 3);
        let mut a = free(12, 12);
        a.data[5 * 12 + 5] = OCC;
        f.update(&a);
        f.update(&a);
        // The window moves 2 cells +x: the same world cell is now column 3.
        let mut b = Grid::new(0.10, 0.0, 0.05, 12, 12, -10i8);
        b.data[5 * 12 + 3] = OCC;
        assert_eq!(f.update(&b).data[5 * 12 + 3], OCC, "third grid in a row");
        // Off, the filter passes the grid as it is.
        assert_eq!(SpeckFilter::new(1, 3, 3).update(&a), a);
        // More hits than a cell's history holds are as many as it holds.
        let (mut over, mut most) = (SpeckFilter::new(2, 9, 4), SpeckFilter::new(2, 8, 8));
        for i in 0..SPECK_WINDOW_MAX + 1 {
            assert_eq!(over.update(&a), most.update(&a), "grid {i}");
        }
    }

    /// A speck the filter drops on its first grid is back within the near field and only there.
    #[test]
    fn the_near_field_carries_the_raw_speck_at_once() {
        let mut raw = free(40, 40);
        let (near, far) = (10 * 40 + 12, 30 * 40 + 30);
        raw.data[near] = OCC;
        raw.data[far] = OCC;
        let filtered = SpeckFilter::new(2, 2, 4).update(&raw);
        assert!(
            filtered.data[near] <= 0 && filtered.data[far] <= 0,
            "first grid: both dropped"
        );
        // Base at (0.5, 0.5): the near speck's centre (0.625, 0.525) is 0.128 m away.
        let g = with_raw_near(&filtered, &raw, 0.5, 0.5, 0.8);
        assert_eq!(g.data[near], OCC);
        assert!(g.data[far] <= 0, "1.49 m away stays filtered");
        // A grid that moved under the filter: the raw grid whole.
        let moved = Grid {
            origin_x: 0.05,
            ..filtered.clone()
        };
        assert_eq!(with_raw_near(&moved, &raw, 0.5, 0.5, 0.8), raw);
    }
}
