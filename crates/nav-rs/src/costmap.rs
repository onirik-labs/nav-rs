//! From `grid`'s log-odds cells to a `u8` cost grid, nav2's scale: [`LETHAL`] on an occupied
//! cell, [`INSCRIBED`] where the robot's centre is within the footprint's INSCRIBED radius of
//! one (a collision whatever the heading), an exponential decay out to the inflation radius, and
//! unknown space traversable at a configurable penalty or [`NO_INFORMATION`].
//!
//! Between the inscribed and circumscribed radii only the oriented outline can tell
//! ([`crate::footprint`]); a [`Footprint::Circle`] has the two equal and needs no such check.

use crate::cells::{CLEARED_LOGIT, GRID_UNKNOWN, is_occupied};

use crate::Grid;
pub use crate::footprint::Footprint;

pub const FREE: u8 = 0;
/// The highest cost a cell can carry and still be one the robot's centre may occupy.
pub const MAX_NON_INSCRIBED: u8 = 252;
/// A centre here puts the footprint on an occupied cell.
pub const INSCRIBED: u8 = 253;
/// An occupied cell: the only cost a footprint check treats as an obstacle.
pub const LETHAL: u8 = 254;
/// A never-observed cell under [`UnknownPolicy::Forbid`] (nav2's `NO_INFORMATION`): the centre
/// may not stand on it, but it is not inflated from and the outline may overlap it.
pub const NO_INFORMATION: u8 = 255;

/// Whether the robot's CENTRE may not stand on a cell of this cost for any reason, an obstacle
/// or forbidden unknown space. Use it, not `== LETHAL`, wherever [`NO_INFORMATION`] may occur.
pub fn centre_blocked(c: u8) -> bool {
    c >= LETHAL
}

/// What the costmap does with never-observed cells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum UnknownPolicy {
    /// Traversable at [`CostParams::unknown_cost`].
    #[default]
    Traverse,
    /// [`LETHAL`]: nav never plans through, or ends in, space no sensor has confirmed.
    Forbid,
}

/// What a cell costs, and how far an obstacle's cost reaches.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct CostParams {
    /// The base outline: its inscribed radius rings an obstacle with [`INSCRIBED`].
    pub footprint: Footprint,
    /// Past this from the nearest obstacle a known cell is [`FREE`].
    pub inflation_radius_m: f64,
    /// Decay of the inflation cost per metre past the footprint (nav2's `cost_scaling_factor`).
    pub cost_scaling: f64,
    /// Never-observed cells under [`UnknownPolicy::Traverse`]: a plan pays this to cross them.
    pub unknown_cost: u8,
    /// Whether unknown cells are traversable at `unknown_cost` or [`LETHAL`].
    pub unknown_policy: UnknownPolicy,
    /// A seen cell is free only at this logit or below; above it, up to 50/50, it is unknown
    /// (lethal under [`UnknownPolicy::Forbid`]). See [`FREE_LOGIT_MAX`].
    pub free_logit_max: i8,
}

/// [`CostParams::free_logit_max`]'s default, `0`: free is `c <= 0`.
/// It may go no lower than [`CLEARED_LOGIT`] (`-1`), what the base's own footprint is cleared
/// to: stricter, the base would stand on unknown. A stricter threshold also needs the map to
/// clear the footprint at least that far, or the base stands on unknown and real goals lose their
/// path.
pub const FREE_LOGIT_MAX: i8 = 0;

impl Default for CostParams {
    fn default() -> Self {
        Self {
            footprint: Footprint::default(),
            inflation_radius_m: 0.80,
            cost_scaling: 4.0,
            unknown_cost: 60,
            unknown_policy: UnknownPolicy::Traverse,
            free_logit_max: FREE_LOGIT_MAX,
        }
    }
}

impl CostParams {
    /// Refuse a set the costmap cannot honour. Call it wherever a set is loaded.
    pub fn validate(&self) -> Result<(), String> {
        self.footprint.validate()?;
        // Nav2's rule: the cost gradient reaches at least as far as a corner can.
        let r_c = self.footprint.circumscribed_m();
        if !(self.inflation_radius_m >= r_c && self.inflation_radius_m < 5.0) {
            return Err(format!(
                "inflation_radius_m {} must be in [{r_c:.3} (the circumscribed radius), 5)",
                self.inflation_radius_m
            ));
        }
        if !(self.cost_scaling >= 0.0 && self.cost_scaling.is_finite()) {
            return Err(format!("cost_scaling {} must be >= 0", self.cost_scaling));
        }
        if self.unknown_cost > MAX_NON_INSCRIBED {
            return Err(format!(
                "unknown_cost {} must be at most {MAX_NON_INSCRIBED}, or unknown space is a wall",
                self.unknown_cost
            ));
        }
        // The cells a map writer marks free without a ray (under the base) must read free.
        if !(CLEARED_LOGIT..=0).contains(&self.free_logit_max) {
            return Err(format!(
                "free_logit_max {} must be in [{CLEARED_LOGIT}, 0]",
                self.free_logit_max
            ));
        }
        Ok(())
    }

    /// The inflation cost of a cell `d` metres from the nearest obstacle (`d > 0`).
    pub fn inflation_cost(&self, d: f64) -> u8 {
        // An epsilon so a radius that is a whole number of cells includes that ring: 0.05 * 4 is
        // not bit-equal to 0.2 on every path to it.
        const EPS: f64 = 1e-9;
        let r = self.footprint.inscribed_m();
        if d <= r + EPS {
            INSCRIBED
        } else if d <= self.inflation_radius_m + EPS {
            let c = f64::from(MAX_NON_INSCRIBED) * (-self.cost_scaling * (d - r)).exp();
            c.round().clamp(0.0, f64::from(MAX_NON_INSCRIBED)) as u8
        } else {
            FREE
        }
    }

    /// Cells of margin a crop needs so its edge inflates from obstacles just outside it.
    pub fn margin_cells(&self, res: f64) -> usize {
        (self.inflation_radius_m / res).ceil() as usize
    }
}

/// Every offset within the inflation radius, with its cost. Built once per costmap.
fn kernel(params: &CostParams, res: f64) -> Vec<(isize, isize, u8)> {
    let r = params.margin_cells(res) as isize;
    let mut k = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            if dx == 0 && dy == 0 {
                continue;
            }
            let d = res * ((dx * dx + dy * dy) as f64).sqrt();
            let c = params.inflation_cost(d);
            if c > FREE {
                k.push((dx, dy, c));
            }
        }
    }
    k
}

/// The cost grid of `logits` (one `grid` cell per cost cell, same placement).
pub fn costmap(logits: &Grid<i8>, params: &CostParams) -> Grid<u8> {
    let (w, h) = (logits.width, logits.height);
    let mut out = Grid {
        origin_x: logits.origin_x,
        origin_y: logits.origin_y,
        res: logits.res,
        width: w,
        height: h,
        data: logits
            .data
            .iter()
            .map(|&c| {
                if is_occupied(c) {
                    LETHAL
                } else if c == GRID_UNKNOWN || c > params.free_logit_max {
                    // Not inflated from: only the centre is refused the cell itself.
                    match params.unknown_policy {
                        UnknownPolicy::Traverse => params.unknown_cost,
                        UnknownPolicy::Forbid => NO_INFORMATION,
                    }
                } else {
                    FREE
                }
            })
            .collect(),
    };
    let k = kernel(params, logits.res);
    let lethal = |x: isize, y: isize| -> bool {
        x < 0
            || y < 0
            || x >= w as isize
            || y >= h as isize
            || out_is_lethal(&logits.data, w, x as usize, y as usize)
    };
    for y in 0..h {
        for x in 0..w {
            if !out_is_lethal(&logits.data, w, x, y) {
                continue;
            }
            // The nearest obstacle to any free cell is on an obstacle's BOUNDARY (a 4-neighbour
            // step toward the free cell is strictly closer), so interior cells stamp nothing.
            let (xi, yi) = (x as isize, y as isize);
            if lethal(xi - 1, yi) && lethal(xi + 1, yi) && lethal(xi, yi - 1) && lethal(xi, yi + 1)
            {
                continue;
            }
            for &(dx, dy, c) in &k {
                let (nx, ny) = (xi + dx, yi + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let i = ny as usize * w + nx as usize;
                // Neither an obstacle nor forbidden unknown takes inflation over it.
                if out.data[i] < c {
                    out.data[i] = c;
                }
            }
        }
    }
    out
}

fn out_is_lethal(logits: &[i8], w: usize, x: usize, y: usize) -> bool {
    is_occupied(logits[y * w + x])
}

/// Metres from `(x, y)` to the centre of the nearest [`centre_blocked`] cell of `cost` (an obstacle
/// or forbidden unknown), searched out to `reach_m`; `reach_m` when there is none that close.
/// Exact, not cell-quantised, so a move toward an obstacle always reads as a shrinking distance.
pub fn nearest_lethal_m(cost: &Grid<u8>, x: f64, y: f64, reach_m: f64) -> f64 {
    let r = (reach_m / cost.res).ceil() as isize + 1;
    let cx = ((x - cost.origin_x) / cost.res).floor() as isize;
    let cy = ((y - cost.origin_y) / cost.res).floor() as isize;
    let mut best = reach_m;
    for iy in (cy - r).max(0)..(cy + r + 1).min(cost.height as isize) {
        for ix in (cx - r).max(0)..(cx + r + 1).min(cost.width as isize) {
            if !centre_blocked(cost.at(ix as usize, iy as usize)) {
                continue;
            }
            let (px, py) = cost.center(ix as usize, iy as usize);
            best = best.min((px - x).hypot(py - y));
        }
    }
    best
}

/// A `side x side` cost crop around `(cx, cy)`, aligned to `logits`' cells. Inflated from a
/// window `margin_cells` wider on every side, so an obstacle just past the edge still costs.
/// Anything off `logits` is unknown.
pub fn crop_costmap(
    logits: &Grid<i8>,
    cx: f64,
    cy: f64,
    side: usize,
    params: &CostParams,
) -> Grid<u8> {
    let res = logits.res;
    let m = params.margin_cells(res) as isize;
    // The crop's first cell, in `logits`' cell coordinates (may be negative or past the end).
    let ix0 = ((cx - logits.origin_x) / res).floor() as isize - (side / 2) as isize;
    let iy0 = ((cy - logits.origin_y) / res).floor() as isize - (side / 2) as isize;
    let pw = side + 2 * m as usize;
    let mut padded = Grid {
        origin_x: logits.origin_x + (ix0 - m) as f64 * res,
        origin_y: logits.origin_y + (iy0 - m) as f64 * res,
        res,
        width: pw,
        height: pw,
        data: vec![GRID_UNKNOWN; pw * pw],
    };
    for py in 0..pw {
        let sy = iy0 - m + py as isize;
        if sy < 0 || sy >= logits.height as isize {
            continue;
        }
        for px in 0..pw {
            let sx = ix0 - m + px as isize;
            if sx < 0 || sx >= logits.width as isize {
                continue;
            }
            padded.data[py * pw + px] = logits.at(sx as usize, sy as usize);
        }
    }
    let cost = costmap(&padded, params);
    let mut out = Grid::new(
        logits.origin_x + ix0 as f64 * res,
        logits.origin_y + iy0 as f64 * res,
        res,
        side,
        side,
        FREE,
    );
    for y in 0..side {
        let row = (y + m as usize) * pw + m as usize;
        out.data[y * side..(y + 1) * side].copy_from_slice(&cost.data[row..row + side]);
    }
    out
}

/// A disc on the floor in `odom`: a person's keep-out.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Circle {
    pub x: f64,
    pub y: f64,
    pub r: f64,
}

impl Circle {
    /// A finite centre and a finite, positive radius: any other disc contains no point.
    pub fn is_valid(&self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.r.is_finite() && self.r > 0.0
    }

    pub fn contains(&self, x: f64, y: f64) -> bool {
        (x - self.x).hypot(y - self.y) < self.r
    }
}

/// Set every cell whose centre lies inside one of `circles` to `v`. On `grid`'s logits with an
/// occupied value BEFORE inflating, so the robot's radius rings the keep-out like any obstacle.
pub fn paint_keepouts<T: Copy>(g: &mut Grid<T>, circles: &[Circle], v: T) {
    for c in circles {
        let r = (c.r / g.res).ceil() as isize + 1;
        let cx = ((c.x - g.origin_x) / g.res).floor() as isize;
        let cy = ((c.y - g.origin_y) / g.res).floor() as isize;
        for iy in (cy - r).max(0)..(cy + r + 1).min(g.height as isize) {
            for ix in (cx - r).max(0)..(cx + r + 1).min(g.width as isize) {
                let (px, py) = g.center(ix as usize, iy as usize);
                if c.contains(px, py) {
                    g.data[iy as usize * g.width + ix as usize] = v;
                }
            }
        }
    }
}

/// A seen-free logit: written over an object's cells (`mask_box`) to lift it out of the grid.
pub const FREE_LOGIT: i8 = -63;

/// Set every cell whose centre lies in the axis-aligned box `[x0, y0, x1, y1]` to `v`: an object
/// lifted out of (or put back into) the logits before inflating.
pub fn mask_box<T: Copy>(g: &mut Grid<T>, aabb: [f64; 4], v: T) {
    let [x0, y0, x1, y1] = aabb;
    // Only the box's cells and one of slack are tested: a contact move masks ~20 boxes per crop.
    let res = g.res;
    let span = move |lo: f64, hi: f64, origin: f64, n: usize| {
        let i = |x: f64| ((x - origin) / res).floor() as isize;
        (i(lo) - 1).max(0) as usize..((i(hi) + 2).max(0) as usize).min(n)
    };
    for iy in span(y0, y1, g.origin_y, g.height) {
        let (_, py) = g.center(0, iy);
        if py < y0 || py > y1 {
            continue;
        }
        for ix in span(x0, x1, g.origin_x, g.width) {
            let (px, _) = g.center(ix, iy);
            if px >= x0 && px <= x1 {
                g.data[iy * g.width + ix] = v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bounded scan sets exactly the cells a full scan's centre test does, edges and
    /// off-grid boxes included.
    #[test]
    fn mask_box_sets_what_a_full_scan_would() {
        let full = |g: &mut Grid<u8>, [x0, y0, x1, y1]: [f64; 4]| {
            for iy in 0..g.height {
                for ix in 0..g.width {
                    let (px, py) = g.center(ix, iy);
                    if px >= x0 && px <= x1 && py >= y0 && py <= y1 {
                        g.data[iy * g.width + ix] = 1;
                    }
                }
            }
        };
        for b in [
            [0.5, 0.5, 1.0, 0.75],
            [0.025, 0.025, 0.075, 0.075],
            [-3.0, -3.0, 0.3, 0.2],
            [1.7, 0.1, 9.0, 1.33],
            [0.42, 0.42, 0.42, 0.42],
        ] {
            let mut a = Grid::new(-0.3, -0.2, 0.05, 40, 30, 0u8);
            let mut e = a.clone();
            mask_box(&mut a, b, 1);
            full(&mut e, b);
            assert_eq!(a.data, e.data, "{b:?}");
        }
    }

    use crate::test_support::{OCC, SEEN_FREE};

    fn params() -> CostParams {
        CostParams {
            footprint: Footprint::Circle { radius_m: 0.20 },
            inflation_radius_m: 0.40,
            cost_scaling: 4.0,
            unknown_cost: 60,
            ..CostParams::default()
        }
    }

    fn free_grid(n: usize) -> Grid<i8> {
        Grid::new(0.0, 0.0, 0.05, n, n, SEEN_FREE)
    }

    /// One obstacle cell; the rings are spelled out in cells, not derived from the code.
    #[test]
    fn the_inscribed_and_inflation_radii_land_on_the_cells_they_name() {
        let mut g = free_grid(41);
        g.data[20 * 41 + 20] = OCC;
        let c = costmap(&g, &params());
        assert_eq!(c.at(20, 20), LETHAL);
        // 4 cells = 0.20 m: the last inscribed ring along an axis.
        assert_eq!(c.at(24, 20), INSCRIBED);
        assert_eq!(c.at(20, 16), INSCRIBED);
        // sqrt(13) cells = 0.180 m inside; sqrt(18) = 0.212 m outside.
        assert_eq!(c.at(23, 22), INSCRIBED);
        assert!(c.at(23, 23) < INSCRIBED && c.at(23, 23) > FREE);
        // 5 cells = 0.25 m: 252 * exp(-4 * 0.05) = 206.3.
        assert_eq!(c.at(25, 20), 206);
        // 8 cells = 0.40 m: the last inflated ring, 252 * exp(-0.8) = 113.2.
        assert_eq!(c.at(28, 20), 113);
        // 9 cells = 0.45 m: free.
        assert_eq!(c.at(29, 20), FREE);
        assert_eq!(c.at(0, 0), FREE);
    }

    #[test]
    fn unknown_space_costs_its_penalty_and_takes_inflation_above_it() {
        let mut g = Grid::new(0.0, 0.0, 0.05, 41, 41, GRID_UNKNOWN);
        g.data[20 * 41 + 20] = OCC;
        let c = costmap(&g, &params());
        assert_eq!(c.at(0, 0), 60);
        assert_eq!(c.at(25, 20), 206);
        assert_eq!(c.at(24, 20), INSCRIBED);
    }

    /// A solid block's interior is skipped; its inflation must still be complete.
    #[test]
    fn a_solid_block_inflates_from_its_boundary() {
        let mut g = free_grid(60);
        for y in 20..40 {
            for x in 20..40 {
                g.data[y * 60 + x] = OCC;
            }
        }
        let c = costmap(&g, &params());
        assert_eq!(c.at(30, 30), LETHAL);
        assert_eq!(c.at(43, 30), INSCRIBED);
        assert_eq!(c.at(44, 30), 206);
        assert_eq!(c.at(48, 30), FREE);
        assert_eq!(c.at(30, 16), INSCRIBED);
        assert_eq!(c.at(30, 15), 206);
    }

    #[test]
    fn a_crop_inflates_from_an_obstacle_just_outside_it() {
        let mut g = free_grid(100);
        // Obstacle at cell (60, 50); crop of 20 around (2.5, 2.5) = cells 40..60.
        g.data[50 * 100 + 60] = OCC;
        let crop = crop_costmap(&g, 2.5, 2.5, 20, &params());
        assert_eq!(crop.width, 20);
        assert!((crop.origin_x - 2.0).abs() < 1e-9 && (crop.origin_y - 2.0).abs() < 1e-9);
        // Crop cell (19, 10) is source (59, 50): one cell from the obstacle.
        assert_eq!(crop.at(19, 10), INSCRIBED);
        assert_eq!(crop.at(0, 0), FREE);
        // Off the source grid is unknown.
        let edge = crop_costmap(&g, 0.0, 0.0, 20, &params());
        assert_eq!(edge.at(0, 0), 60);
        assert_eq!(edge.at(15, 15), FREE);
    }

    #[test]
    fn the_nearest_lethal_distance_is_to_the_cell_centre_and_capped_at_the_reach() {
        let mut g = free_grid(41);
        g.data[20 * 41 + 30] = OCC;
        let c = costmap(&g, &params());
        // Cell (30, 20)'s centre is (1.525, 1.025).
        assert!((nearest_lethal_m(&c, 1.025, 1.025, 1.0) - 0.5).abs() < 1e-9);
        assert!((nearest_lethal_m(&c, 1.525, 1.325, 1.0) - 0.3).abs() < 1e-9);
        assert_eq!(nearest_lethal_m(&c, 0.1, 0.1, 0.4), 0.4);
    }

    /// A person's keep-out painted into the logits is an obstacle the planner rings with the
    /// robot's radius: no path cell comes within `r + robot_radius` of the person.
    #[test]
    fn a_person_keepout_is_lethal_to_the_planner() {
        use crate::planner::{PlanOpts, plan};
        let mut g = free_grid(100);
        let person = Circle {
            x: 2.5,
            y: 2.3,
            r: 0.6,
        };
        paint_keepouts(&mut g, &[person], OCC);
        let p = params();
        let c = costmap(&g, &p);
        assert_eq!(c.at_xy(2.5, 2.3), Some(LETHAL));
        assert_eq!(c.at_xy(2.5 + 0.5, 2.3), Some(LETHAL));
        let path = plan(&c, (0.5, 2.5), (4.5, 2.5), &PlanOpts::default()).expect("round it");
        // Every path vertex keeps the footprint off the painted disc.
        for q in &path {
            let d = (q.0 - person.x).hypot(q.1 - person.y);
            assert!(
                d > person.r + p.footprint.inscribed_m() - 0.05,
                "{q:?} at {d}"
            );
        }
        // Unpainted, the straight line passes 0.2 m from the person's centre.
        let bare = plan(
            &costmap(&free_grid(100), &p),
            (0.5, 2.5),
            (4.5, 2.5),
            &PlanOpts::default(),
        )
        .unwrap();
        assert!(
            bare.iter()
                .any(|q| (q.0 - person.x).hypot(q.1 - person.y) < 0.5)
        );
    }

    #[test]
    fn a_masked_box_is_cleared_and_only_inside_its_bounds() {
        let mut g = free_grid(40);
        for v in g.data.iter_mut() {
            *v = OCC;
        }
        mask_box(&mut g, [0.5, 0.5, 1.0, 0.75], SEEN_FREE);
        assert_eq!(g.at_xy(0.525, 0.525), Some(SEEN_FREE));
        assert_eq!(g.at_xy(0.975, 0.725), Some(SEEN_FREE));
        assert_eq!(g.at_xy(1.025, 0.725), Some(OCC));
        assert_eq!(g.at_xy(0.525, 0.775), Some(OCC));
    }

    #[test]
    fn a_params_set_that_walls_off_unknown_space_is_refused() {
        assert!(CostParams::default().validate().is_ok());
        let bad = CostParams {
            unknown_cost: INSCRIBED,
            ..CostParams::default()
        };
        assert!(bad.validate().is_err());
        let small = CostParams {
            inflation_radius_m: 0.1,
            ..CostParams::default()
        };
        assert!(small.validate().is_err());
        for (t, ok) in [
            (-26, false),
            (CLEARED_LOGIT - 1, false),
            (CLEARED_LOGIT, true),
            (0, true),
            (1, false),
        ] {
            let p = CostParams {
                free_logit_max: t,
                ..CostParams::default()
            };
            assert_eq!(p.validate().is_ok(), ok, "{t}");
        }
    }

    /// `free_logit_max` is the last free logit: a cell at it is free, one above it unknown. At the
    /// default 0 is free and 1 occupied.
    #[test]
    fn free_logit_max_is_the_last_free_logit() {
        let at = |t: i8, c: i8| {
            let g = Grid::new(0.0, 0.0, 0.05, 30, 30, c);
            let p = CostParams {
                unknown_policy: UnknownPolicy::Forbid,
                free_logit_max: t,
                ..params()
            };
            costmap(&g, &p).data[15 * 30 + 15]
        };
        assert_eq!(at(CLEARED_LOGIT, CLEARED_LOGIT), FREE);
        assert_eq!(at(CLEARED_LOGIT, 0), NO_INFORMATION);
        assert_eq!(at(FREE_LOGIT_MAX, 0), FREE);
        assert_eq!(at(FREE_LOGIT_MAX, -1), FREE);
        assert_eq!(at(FREE_LOGIT_MAX, 1), LETHAL);
    }

    /// The base's own footprint, as a map writer clears it, reads free at every valid threshold:
    /// under forbid anything else is the base standing on unknown (at -26 the guard would stop the
    /// base with Collision on its own cleared cells).
    #[test]
    fn the_cleared_footprint_is_free_at_every_valid_threshold() {
        // A map writer clearing the footprint writes exactly `CLEARED_LOGIT`; the writer itself is
        // not part of this crate.
        let cleared = CLEARED_LOGIT;
        let at_forbid = |c: i8, t: i8| {
            let p = CostParams {
                unknown_policy: UnknownPolicy::Forbid,
                free_logit_max: t,
                ..params()
            };
            costmap(&Grid::new(0.0, 0.0, 0.05, 30, 30, c), &p).data[15 * 30 + 15]
        };
        for t in CLEARED_LOGIT..=0 {
            assert_eq!(at_forbid(cleared, t), FREE, "{t}");
        }
        assert_eq!(at_forbid(cleared, CLEARED_LOGIT - 1), NO_INFORMATION);
    }

    #[test]
    fn forbid_makes_unknown_no_information_and_traverse_does_not() {
        let mut g = Grid::new(0.0, 0.0, 0.05, 10, 10, SEEN_FREE);
        g.data[55] = GRID_UNKNOWN;
        let t = costmap(&g, &params());
        assert_eq!(t.data[55], 60);
        let f = costmap(
            &g,
            &CostParams {
                unknown_policy: UnknownPolicy::Forbid,
                ..params()
            },
        );
        assert_eq!(f.data[55], NO_INFORMATION);
        assert!(centre_blocked(f.data[55]) && centre_blocked(LETHAL));
        assert!(!centre_blocked(INSCRIBED));
    }

    /// Nav2's inflation on the box: [`INSCRIBED`] only out to the 0.1107 m rear-edge radius, the
    /// gradient from there, so a cell 0.15 m from a wall is no longer a wall for the centre.
    #[test]
    fn a_box_inflates_lethal_to_its_inscribed_radius_only() {
        let mut g = free_grid(41);
        g.data[20 * 41 + 20] = OCC;
        let p = CostParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..CostParams::default()
        };
        assert!(p.validate().is_ok());
        let c = costmap(&g, &p);
        // 2 cells = 0.10 m: inscribed. 3 cells = 0.15 m: 252 * exp(-4 * 0.0393) = 215.
        assert_eq!(c.at(22, 20), INSCRIBED);
        assert_eq!(c.at(23, 20), 215);
        // An inflation radius short of the 0.471 m corner is refused.
        let short = CostParams {
            inflation_radius_m: 0.45,
            ..p
        };
        assert!(short.validate().is_err());
    }
}
