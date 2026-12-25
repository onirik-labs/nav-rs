//! The base's footprint, Nav2's way: an oriented box checked cell by cell along a path and in
//! the guard's sweep, its inscribed circle for the costmap's lethal ring and its circumscribed
//! circle for a turn in place. A [`Footprint::Circle`] is the one-radius model.

use crate::Grid;
use crate::costmap::LETHAL;

/// What a footprint check found in the way: the occupied cell's centre.
pub type Hit = (f64, f64);

/// An occupied cell: its index into `cost.data` and its centre, or a point seen in it
/// ([`Points`]).
pub(crate) type Cell = (usize, f64, f64);

/// The base outline in its own frame (x forward, y left, origin on the axle midpoint, the turn
/// centre), padding included.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Footprint {
    Circle {
        radius_m: f64,
    },
    Rect {
        x_min_m: f64,
        x_max_m: f64,
        y_min_m: f64,
        y_max_m: f64,
    },
}

/// A reference outline, unpadded, that the tests, the bench and the examples share: x -0.0757 to
/// +0.3157 (mostly ahead of the turn centre), y -0.28 to +0.28. A real base supplies its own.
/// [`REFERENCE_BOX`] adds [`REFERENCE_PADDING_M`].
pub const REFERENCE_BOX_M: [f64; 4] = [-0.0757, 0.3157, -0.28, 0.28];

/// Half a 0.05 m cell's diagonal: a check tests occupied cell CENTRES, so a cell overlapping the
/// bare box at any heading is still inside the padded one.
pub const REFERENCE_PADDING_M: f64 = 0.035;

/// [`REFERENCE_BOX_M`] padded: what the checks use. Inscribed 0.1107 m (the rear edge, 0.11 m behind
/// the axle), circumscribed 0.4714 m (a front corner, (0.3507, 0.315)).
pub const REFERENCE_BOX: Footprint = Footprint::Rect {
    x_min_m: REFERENCE_BOX_M[0] - REFERENCE_PADDING_M,
    x_max_m: REFERENCE_BOX_M[1] + REFERENCE_PADDING_M,
    y_min_m: REFERENCE_BOX_M[2] - REFERENCE_PADDING_M,
    y_max_m: REFERENCE_BOX_M[3] + REFERENCE_PADDING_M,
};

impl Default for Footprint {
    /// A 0.42 m circle, the footprint `CostParams::default()` uses.
    fn default() -> Self {
        Footprint::Circle { radius_m: 0.42 }
    }
}

impl Footprint {
    /// Refuse an outline the checks cannot use: the turn centre must be inside it.
    pub fn validate(&self) -> Result<(), String> {
        match *self {
            Footprint::Circle { radius_m } => (radius_m > 0.0 && radius_m.is_finite())
                .then_some(())
                .ok_or_else(|| format!("footprint radius {radius_m} must be > 0")),
            Footprint::Rect {
                x_min_m,
                x_max_m,
                y_min_m,
                y_max_m,
            } => {
                let ok = [x_min_m, x_max_m, y_min_m, y_max_m]
                    .iter()
                    .all(|v| v.is_finite() && v.abs() < 3.0)
                    && x_min_m < 0.0
                    && x_max_m > 0.0
                    && y_min_m < 0.0
                    && y_max_m > 0.0;
                ok.then_some(()).ok_or_else(|| {
                    format!(
                        "footprint box x [{x_min_m}, {x_max_m}] y [{y_min_m}, {y_max_m}] must \
                         hold the turn centre (0, 0) strictly inside, every side under 3 m"
                    )
                })
            }
        }
    }

    /// Whether the outline is a circle round the turn centre: then a turn in place sweeps nothing
    /// new and the costmap's inscribed ring is the whole check.
    pub fn is_circle(&self) -> bool {
        matches!(self, Footprint::Circle { .. })
    }

    /// The largest circle round the turn centre inside the outline: the costmap's lethal ring.
    pub fn inscribed_m(&self) -> f64 {
        match *self {
            Footprint::Circle { radius_m } => radius_m,
            Footprint::Rect {
                x_min_m,
                x_max_m,
                y_min_m,
                y_max_m,
            } => (-x_min_m).min(x_max_m).min(-y_min_m).min(y_max_m),
        }
    }

    /// The smallest circle round the turn centre holding the outline: what a turn in place sweeps.
    pub fn circumscribed_m(&self) -> f64 {
        match *self {
            Footprint::Circle { radius_m } => radius_m,
            Footprint::Rect {
                x_min_m,
                x_max_m,
                y_min_m,
                y_max_m,
            } => (x_min_m.abs().max(x_max_m)).hypot(y_min_m.abs().max(y_max_m)),
        }
    }

    /// Whether a point in the base frame is inside the outline.
    pub fn contains_local(&self, x: f64, y: f64) -> bool {
        match *self {
            Footprint::Circle { radius_m } => x.hypot(y) <= radius_m,
            Footprint::Rect {
                x_min_m,
                x_max_m,
                y_min_m,
                y_max_m,
            } => x >= x_min_m && x <= x_max_m && y >= y_min_m && y <= y_max_m,
        }
    }

    /// Whether a point in the base frame is inside the outline grown by `grow` on every side (a
    /// circle: its radius plus `grow`). With `grow` 0 it is [`Footprint::contains_local`].
    pub(crate) fn contains_grown(&self, x: f64, y: f64, grow: f64) -> bool {
        match *self {
            Footprint::Circle { radius_m } => x.hypot(y) <= radius_m + grow,
            Footprint::Rect {
                x_min_m,
                x_max_m,
                y_min_m,
                y_max_m,
            } => {
                x >= x_min_m - grow
                    && x <= x_max_m + grow
                    && y >= y_min_m - grow
                    && y <= y_max_m + grow
            }
        }
    }

    /// The `cells` whose centre is inside the outline at `(x, y, theta)` grown by `grow`, as
    /// `(cell, base-frame x, base-frame y)`.
    pub(crate) fn held<'a>(
        &'a self,
        cells: &'a [Cell],
        x: f64,
        y: f64,
        theta: f64,
        grow: f64,
    ) -> impl Iterator<Item = (Cell, f64, f64)> + 'a {
        let (s, c) = theta.sin_cos();
        cells.iter().filter_map(move |&cell| {
            let (dx, dy) = (cell.1 - x, cell.2 - y);
            let (lx, ly) = (c * dx + s * dy, -s * dx + c * dy);
            self.contains_grown(lx, ly, grow).then_some((cell, lx, ly))
        })
    }

    /// Whether any of `cells` is inside the outline at `(x, y, theta)` grown by `grow`.
    pub(crate) fn holds_any(&self, cells: &[Cell], x: f64, y: f64, theta: f64, grow: f64) -> bool {
        self.held(cells, x, y, theta, grow).next().is_some()
    }

    /// The first [`LETHAL`] (occupied) cell of `cost` whose centre is inside the outline at
    /// `(x, y, theta)`. Never-observed cells are not obstacles here: under `Forbid` they stop the
    /// CENTRE only (their own cost), or a ring the sensors never saw beside the base would hold
    /// it after every restart.
    pub fn first_hit(&self, cost: &Grid<u8>, x: f64, y: f64, theta: f64) -> Option<Hit> {
        let r = self.circumscribed_m();
        let (s, c) = theta.sin_cos();
        let n = (r / cost.res).ceil() as isize + 1;
        let cx = ((x - cost.origin_x) / cost.res).floor() as isize;
        let cy = ((y - cost.origin_y) / cost.res).floor() as isize;
        for iy in (cy - n).max(0)..(cy + n + 1).min(cost.height as isize) {
            for ix in (cx - n).max(0)..(cx + n + 1).min(cost.width as isize) {
                if cost.at(ix as usize, iy as usize) != LETHAL {
                    continue;
                }
                let (px, py) = cost.center(ix as usize, iy as usize);
                let (dx, dy) = (px - x, py - y);
                // Into the base frame: the heading's inverse rotation.
                if self.contains_local(c * dx + s * dy, -s * dx + c * dy) {
                    return Some((px, py));
                }
            }
        }
        None
    }

    /// Every [`LETHAL`] cell whose centre is inside the outline at `(x, y, theta)`, as `(index into
    /// cost.data, depth)`: how far the centre is inside, metres to the nearest side (a circle:
    /// to its rim). What a base already on something may not deepen.
    pub fn hits(&self, cost: &Grid<u8>, x: f64, y: f64, theta: f64) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        let r = self.circumscribed_m();
        let (s, c) = theta.sin_cos();
        let n = (r / cost.res).ceil() as isize + 1;
        let cx = ((x - cost.origin_x) / cost.res).floor() as isize;
        let cy = ((y - cost.origin_y) / cost.res).floor() as isize;
        for iy in (cy - n).max(0)..(cy + n + 1).min(cost.height as isize) {
            for ix in (cx - n).max(0)..(cx + n + 1).min(cost.width as isize) {
                let (ix, iy) = (ix as usize, iy as usize);
                if cost.at(ix, iy) != LETHAL {
                    continue;
                }
                let (px, py) = cost.center(ix, iy);
                let (dx, dy) = (px - x, py - y);
                let (lx, ly) = (c * dx + s * dy, -s * dx + c * dy);
                if let Some(d) = self.depth_local(lx, ly) {
                    out.push((iy * cost.width + ix, d));
                }
            }
        }
        out
    }

    /// How far inside the outline a base-frame point is, `None` outside.
    fn depth_local(&self, x: f64, y: f64) -> Option<f64> {
        if !self.contains_local(x, y) {
            return None;
        }
        Some(match *self {
            Footprint::Circle { radius_m } => radius_m - x.hypot(y),
            Footprint::Rect {
                x_min_m,
                x_max_m,
                y_min_m,
                y_max_m,
            } => (x - x_min_m)
                .min(x_max_m - x)
                .min(y - y_min_m)
                .min(y_max_m - y),
        })
    }

    /// Every [`LETHAL`] cell under the outline at `(x, y, theta)`: its index into `cost.data`, its
    /// depth (to the nearest side) and, for a box, its depth to each side (x min, x max, y min,
    /// y max).
    fn sided_hits(
        &self,
        cost: &Grid<u8>,
        x: f64,
        y: f64,
        theta: f64,
    ) -> Vec<(usize, f64, Option<[f64; 4]>)> {
        let (s, c) = theta.sin_cos();
        self.hits(cost, x, y, theta)
            .into_iter()
            .map(|(i, d)| {
                let (px, py) = cost.center(i % cost.width, i / cost.width);
                let (dx, dy) = (px - x, py - y);
                (i, d, self.side_depths(c * dx + s * dy, -s * dx + c * dy))
            })
            .collect()
    }

    /// A base-frame point's depth past each side of a box: x min, x max, y min, y max.
    fn side_depths(&self, x: f64, y: f64) -> Option<[f64; 4]> {
        match *self {
            Footprint::Circle { .. } => None,
            Footprint::Rect {
                x_min_m,
                x_max_m,
                y_min_m,
                y_max_m,
            } => Some([x - x_min_m, x_max_m - x, y - y_min_m, y_max_m - y]),
        }
    }

    /// What the base at `(x, y, theta)` is already on: see [`Footprint::keeps_off`].
    pub fn pressed(&self, cost: &Grid<u8>, x: f64, y: f64, theta: f64) -> Pressed {
        let cells = self.sided_hits(cost, x, y, theta);
        debug_assert!(cells.windows(2).all(|w| w[0].0 < w[1].0), "index order");
        let mut band_m = [0.0f64; 2];
        // A contact a slide may follow: at least CONTACT_RUN cells nearest the left (or right)
        // side, adjacent along it, and no deeper than the padding plus a cell. A lone speck, or a
        // spurious strip deep under the base, sets none: honouring either would also let a real
        // post that far under the box through.
        let cap = REFERENCE_PADDING_M + cost.res;
        for (k, side) in [2, 3].into_iter().enumerate() {
            let mut along: Vec<(f64, f64)> = cells
                .iter()
                .filter_map(|(_, d, sides)| {
                    let sd = (*sides)?;
                    ((sd[side] - d).abs() < 1e-12 && *d <= cap).then_some((sd[0], *d))
                })
                .collect();
            along.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut run = 0;
            let mut deepest = 0.0f64;
            for (n, &(at, d)) in along.iter().enumerate() {
                let joined = n > 0 && at - along[n - 1].0 <= CONTACT_STEP_CELLS * cost.res;
                (run, deepest) = if joined {
                    (run + 1, deepest.max(d))
                } else {
                    (1, d)
                };
                if run >= CONTACT_RUN {
                    band_m[k] = band_m[k].max(deepest);
                }
            }
        }
        Pressed {
            cells,
            band_m,
            theta,
        }
    }

    /// Whether the outline at `(x, y, theta)` stays off every occupied cell except as `pressed`
    /// (taken where the motion starts) allows: a cell already under it goes no deeper, and a new
    /// one may come under it only along the left or right side where a contact runs, no deeper past that side
    /// than the deepest contact there. So a base may slide along a wall at its side but never
    /// close on it, and nothing may come under its nose or far side.
    pub fn keeps_off(
        &self,
        pressed: &Pressed,
        cost: &Grid<u8>,
        x: f64,
        y: f64,
        theta: f64,
    ) -> bool {
        // A new cell only on a pure slide: turned, the nose swings sideways onto whatever stands
        // just outside the contact side, and that is closing on it.
        let sliding = crate::wrap(theta - pressed.theta).abs() < SLIDE_YAW_EPS_RAD;
        self.sided_hits(cost, x, y, theta)
            .into_iter()
            .all(|hit| self.allows(pressed, sliding, hit))
    }

    /// [`Footprint::keeps_off`] judged on `cells` alone: every occupied cell under the outline at
    /// `(x, y, theta)` must be among them.
    pub(crate) fn keeps_off_among(
        &self,
        pressed: &Pressed,
        cells: &[Cell],
        x: f64,
        y: f64,
        theta: f64,
    ) -> bool {
        let sliding = crate::wrap(theta - pressed.theta).abs() < SLIDE_YAW_EPS_RAD;
        self.held(cells, x, y, theta, 0.0).all(|((i, ..), lx, ly)| {
            let d = self.depth_local(lx, ly).unwrap_or(0.0);
            self.allows(pressed, sliding, (i, d, self.side_depths(lx, ly)))
        })
    }

    /// Whether one cell under the outline, `(index, depth, side depths)`, is one `pressed` allows:
    /// see [`Footprint::keeps_off`].
    fn allows(
        &self,
        pressed: &Pressed,
        sliding: bool,
        (i, d, sides): (usize, f64, Option<[f64; 4]>),
    ) -> bool {
        // `pressed.cells` is in index order (`hits` reads row by row): one lookup per cell.
        let start = pressed
            .cells
            .binary_search_by_key(&i, |s| s.0)
            .ok()
            .map(|k| &pressed.cells[k]);
        // Past the left or right side a cell under the box may not deepen, even while its depth
        // to the nearest side shrinks (a rear corner cell on an arc closes on the wall).
        let no_deeper_past_bands = |s: &(usize, f64, Option<[f64; 4]>)| match (sides, s.2) {
            (Some(sd), Some(s0)) => [2, 3]
                .into_iter()
                .all(|side| sd[side] <= s0[side] + DEEPEN_EPS_M),
            _ => true,
        };
        if start.is_some_and(|s| d <= s.1 + DEEPEN_EPS_M && no_deeper_past_bands(s)) {
            return true;
        }
        let Some(sd) = sides else { return false };
        (start.is_some() || sliding)
            && [2, 3].into_iter().enumerate().any(|(k, side)| {
                let band = pressed.band_m[k];
                band > 0.0
                    && sd[side] <= band + DEEPEN_EPS_M
                    && start
                        .is_none_or(|s| s.2.is_some_and(|s0| sd[side] <= s0[side] + DEEPEN_EPS_M))
            })
    }

    /// The first occupied cell within the circumscribed circle at `(x, y)`: what a turn in place
    /// could swing a corner into.
    pub fn turn_hit(&self, cost: &Grid<u8>, x: f64, y: f64) -> Option<Hit> {
        lethal_within(cost, x, y, self.circumscribed_m())
    }

    /// The outline with `by_m` more on every side.
    pub(crate) fn grown(self, by_m: f64) -> Self {
        match self {
            Self::Rect {
                x_min_m,
                x_max_m,
                y_min_m,
                y_max_m,
            } => Self::Rect {
                x_min_m: x_min_m - by_m,
                x_max_m: x_max_m + by_m,
                y_min_m: y_min_m - by_m,
                y_max_m: y_max_m + by_m,
            },
            Self::Circle { radius_m } => Self::Circle {
                radius_m: radius_m + by_m,
            },
        }
    }

    /// The first occupied cell the outline covers turning in place at `(x, y)` from `from`
    /// through `by` radians (signed), sampled so a corner moves at most a quarter cell between
    /// headings: inside the padding ([`REFERENCE_PADDING_M`]). The arc only, not the full circle.
    pub fn sweep_hit(&self, cost: &Grid<u8>, x: f64, y: f64, from: f64, by: f64) -> Option<Hit> {
        self.sweep_headings(cost.res, from, by)
            .find_map(|th| self.first_hit(cost, x, y, th))
    }

    /// [`Footprint::sweep_hit`] judged on `cells`, of a grid of `res` metres a cell.
    pub(crate) fn sweep_holds(
        &self,
        cells: &[Cell],
        res: f64,
        (x, y): (f64, f64),
        from: f64,
        by: f64,
    ) -> bool {
        self.sweep_headings(res, from, by)
            .any(|th| self.holds_any(cells, x, y, th, 0.0))
    }

    fn sweep_headings(&self, res: f64, from: f64, by: f64) -> impl Iterator<Item = f64> + use<> {
        let n = (by.abs() * self.circumscribed_m() / (SWEEP_STEP_CELLS * res))
            .ceil()
            .max(1.0) as usize;
        (0..=n).map(move |k| from + by * k as f64 / n as f64)
    }

    /// Add the points of `seen` under the outline at `(x, y, theta)`, where `pressed` was taken,
    /// to it: none may go deeper. Returned as cells numbered from `first`, past every cell's index.
    pub(crate) fn press_points(
        &self,
        pressed: &mut Pressed,
        seen: &Points,
        first: usize,
        (x, y, theta): (f64, f64, f64),
    ) -> Vec<Cell> {
        self.held(&seen.at, x, y, theta, 0.0)
            .enumerate()
            .map(|(k, ((_, px, py), lx, ly))| {
                let d = self.depth_local(lx, ly).unwrap_or(0.0);
                let sides = self.side_depths(lx, ly);
                pressed.cells.push((first + k, d, sides));
                (first + k, px, py)
            })
            .collect()
    }
}

/// No point of the outline moves more than this part of a cell between two checked poses: inside
/// the padding ([`REFERENCE_PADDING_M`]).
pub(crate) const SWEEP_STEP_CELLS: f64 = 0.25;
/// A cell already under the outline may not go deeper than this: float noise only.
const DEEPEN_EPS_M: f64 = 1e-4;
/// A contact a slide may follow is at least this many cells along the left or right side...
const CONTACT_RUN: usize = 3;
/// ...each within this many cells of the next along it (a wall at 45 deg steps 1.41 cells).
const CONTACT_STEP_CELLS: f64 = 1.5;
/// A motion turned less than this from where it started is a slide along a contact side.
const SLIDE_YAW_EPS_RAD: f64 = 1e-3;

/// The cells a base is already on where a motion starts, and how deep a contact run under its
/// right and left sides reaches (0 none). Built by [`Footprint::pressed`]; its cells are in index
/// order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pressed {
    cells: Vec<(usize, f64, Option<[f64; 4]>)>,
    band_m: [f64; 2],
    /// The heading it was taken at: new cells come under only on a slide at it.
    theta: f64,
}

impl Pressed {
    /// Nothing under the outline.
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

/// What the range sensors see now, bucketed by the cells of one cost grid. A [`LETHAL`] cell that
/// holds such points is judged at them, not at its centre, which may be 0.7 of a cell off what
/// stands in it. A point in any other cell blocks too: the grid has not caught up with it.
///
/// Leave no sensor out that marks the grid: what it alone sees in a cell where another one has a
/// point is not judged. And leave no point out: a cell is judged only where it was seen.
#[derive(Clone, Debug, PartialEq)]
pub struct Points {
    /// Per cell, where its points start in `at` and how many they are.
    cells: Grid<(usize, usize)>,
    /// By cell; those off the grid last, under [`OFF_GRID`].
    at: Vec<Cell>,
}

/// The index of a point in no cell.
const OFF_GRID: usize = usize::MAX;

impl Points {
    /// The points `seen`, in the frame of `cost`, by its cells. One that is not finite, a ray with
    /// no return, is no point.
    pub fn new<T: Copy>(cost: &Grid<T>, seen: impl IntoIterator<Item = (f64, f64)>) -> Self {
        let mut cells = Grid::new(
            cost.origin_x,
            cost.origin_y,
            cost.res,
            cost.width,
            cost.height,
            (0, 0),
        );
        let mut at: Vec<Cell> = seen
            .into_iter()
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .map(|(x, y)| {
                let cell = cells.cell_of(x, y);
                (
                    cell.map_or(OFF_GRID, |(ix, iy)| iy * cells.width + ix),
                    x,
                    y,
                )
            })
            .collect();
        at.sort_by_key(|p| p.0);
        for (k, p) in at.iter().enumerate() {
            if let Some((first, n)) = cells.data.get_mut(p.0) {
                if *n == 0 {
                    *first = k;
                }
                *n += 1;
            }
        }
        Self { cells, at }
    }

    /// Whether they are bucketed by the cells of `cost`.
    pub fn fits<T>(&self, cost: &Grid<T>) -> bool {
        let c = &self.cells;
        (c.origin_x, c.origin_y, c.res) == (cost.origin_x, cost.origin_y, cost.res)
            && (c.width, c.height) == (cost.width, cost.height)
    }

    fn in_cell(&self, i: usize) -> &[Cell] {
        let (first, n) = self.cells.data[i];
        &self.at[first..first + n]
    }

    /// The points on no cell of the grid.
    pub(crate) fn off_grid(&self) -> &[Cell] {
        &self.at[self.at.partition_point(|p| p.0 != OFF_GRID)..]
    }

    /// The points that no [`LETHAL`] cell of `cost` stands for.
    pub(crate) fn unmarked<'a>(&'a self, cost: &'a Grid<u8>) -> impl Iterator<Item = Cell> + 'a {
        let marked = |i: usize| cost.data.get(i) == Some(&LETHAL);
        self.at.iter().copied().filter(move |p| !marked(p.0))
    }

    /// `cost` with every cell that holds a point occupied.
    pub(crate) fn marked(&self, cost: &Grid<u8>) -> Grid<u8> {
        let mut out = cost.clone();
        for p in &self.at {
            if let Some(c) = out.data.get_mut(p.0) {
                *c = LETHAL;
            }
        }
        out
    }
}

/// [`lethal_in`], with the points of `seen`, which must fit `cost`, in place of the centre of a cell
/// that holds any, whatever its cost, and those off the grid.
pub(crate) fn obstacles_in(cost: &Grid<u8>, seen: Option<&Points>, bounds: [f64; 4]) -> Vec<Cell> {
    let Some(seen) = seen else {
        return lethal_in(cost, bounds);
    };
    let mut out = Vec::new();
    for_cells_in(cost, bounds, |ix, iy| {
        let i = iy * cost.width + ix;
        let points = seen.in_cell(i);
        if points.is_empty() && cost.data[i] == LETHAL {
            let (px, py) = cost.center(ix, iy);
            out.push((i, px, py));
        }
        out.extend_from_slice(points);
    });
    out.extend_from_slice(seen.off_grid());
    out
}

/// Every [`LETHAL`] cell of `cost` whose column spans `x0..=x1` and row `y0..=y1` (by the cell
/// each bound falls in), row by row, clipped to the grid. A NaN or infinite bound reads to the
/// grid's edge.
pub(crate) fn lethal_in(cost: &Grid<u8>, bounds: [f64; 4]) -> Vec<Cell> {
    let mut out = Vec::new();
    for_cells_in(cost, bounds, |ix, iy| {
        if cost.at(ix, iy) == LETHAL {
            let (px, py) = cost.center(ix, iy);
            out.push((iy * cost.width + ix, px, py));
        }
    });
    out
}

/// Call `f` with each cell of `cost` in the bounds of [`lethal_in`], row by row.
fn for_cells_in(cost: &Grid<u8>, [x0, x1, y0, y1]: [f64; 4], mut f: impl FnMut(usize, usize)) {
    // Clamped in f64 before the cast: a bound far off the grid saturates, a NaN one reads it all.
    let span = |lo: f64, hi: f64, origin: f64, n: usize| {
        let n = n as f64;
        let first = ((lo - origin) / cost.res).floor();
        let last = ((hi - origin) / cost.res).floor() + 1.0;
        let first = if first.is_nan() {
            0.0
        } else {
            first.clamp(0.0, n)
        };
        let last = if last.is_nan() { n } else { last.clamp(0.0, n) };
        first as usize..last as usize
    };
    for iy in span(y0, y1, cost.origin_y, cost.height) {
        for ix in span(x0, x1, cost.origin_x, cost.width) {
            f(ix, iy);
        }
    }
}

/// The first [`LETHAL`] cell whose centre is within `r` of `(x, y)`.
pub fn lethal_within(cost: &Grid<u8>, x: f64, y: f64, r: f64) -> Option<Hit> {
    let n = (r / cost.res).ceil() as isize + 1;
    let cx = ((x - cost.origin_x) / cost.res).floor() as isize;
    let cy = ((y - cost.origin_y) / cost.res).floor() as isize;
    for iy in (cy - n).max(0)..(cy + n + 1).min(cost.height as isize) {
        for ix in (cx - n).max(0)..(cx + n + 1).min(cost.width as isize) {
            if cost.at(ix as usize, iy as usize) != LETHAL {
                continue;
            }
            let (px, py) = cost.center(ix as usize, iy as usize);
            if (px - x).hypot(py - y) <= r {
                return Some((px, py));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sweep includes its final heading: a cell the box first covers at `to` is hit, though
    /// the arc is short enough to be one step.
    #[test]
    fn a_sweep_covers_its_last_heading() {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, 0u8);
        let (ix, iy) = g.cell_of(0.2, 0.4).unwrap();
        g.data[iy * 80 + ix] = LETHAL;
        let first = (0..1000)
            .map(|k| k as f64 * 1e-3)
            .find(|&th| REFERENCE_BOX.first_hit(&g, 0.0, 0.0, th).is_some())
            .expect("the corner reaches it");
        let from = first - 0.02;
        assert!(REFERENCE_BOX.first_hit(&g, 0.0, 0.0, from).is_none());
        assert!(REFERENCE_BOX.sweep_hit(&g, 0.0, 0.0, from, 0.02).is_some());
        assert!(REFERENCE_BOX.sweep_hit(&g, 0.0, 0.0, from, -0.02).is_none());
    }

    #[test]
    fn the_reference_box_has_the_radii_its_numbers_give() {
        let f = REFERENCE_BOX;
        assert!(f.validate().is_ok());
        // Rear edge 0.0757 + 0.035 behind the axle; front corner (0.3507, 0.315).
        assert!(
            (f.inscribed_m() - 0.1107).abs() < 1e-9,
            "{}",
            f.inscribed_m()
        );
        assert!(
            (f.circumscribed_m() - 0.471_394).abs() < 1e-5,
            "{}",
            f.circumscribed_m()
        );
        assert!(!f.is_circle());
        let c = Footprint::Circle { radius_m: 0.42 };
        assert_eq!((c.inscribed_m(), c.circumscribed_m()), (0.42, 0.42));
    }

    #[test]
    fn a_box_that_does_not_hold_the_turn_centre_is_refused() {
        let bad = Footprint::Rect {
            x_min_m: 0.05,
            x_max_m: 0.4,
            y_min_m: -0.3,
            y_max_m: 0.3,
        };
        assert!(bad.validate().is_err());
        assert!(Footprint::Circle { radius_m: 0.0 }.validate().is_err());
    }

    /// One occupied cell 0.30 m left of the axle: outside the box facing +x (y half-width 0.315),
    /// inside it facing +y (the rear edge is 0.1107 m, the front 0.3507 m, so 0.30 m ahead is
    /// in), and outside facing -y (0.30 m behind the axle is past the rear edge).
    #[test]
    fn the_box_turns_with_the_heading() {
        let mut g = Grid::new(-1.0, -1.0, 0.05, 40, 40, 0u8);
        let (ix, iy) = g.cell_of(0.0, 0.30).unwrap();
        g.data[iy * 40 + ix] = LETHAL;
        let (px, py) = g.center(ix, iy);
        assert!((px - 0.025).abs() < 1e-9 && (py - 0.325).abs() < 1e-9);
        // The cell centre is (0.025, 0.325): 0.325 > 0.315 facing +x, so outside.
        assert_eq!(REFERENCE_BOX.first_hit(&g, 0.0, 0.0, 0.0), None);
        // Facing +y it is 0.325 ahead (< 0.3507) and 0.025 right: inside.
        assert_eq!(
            REFERENCE_BOX.first_hit(&g, 0.0, 0.0, std::f64::consts::FRAC_PI_2),
            Some((px, py))
        );
        // Facing -y it is 0.325 behind (> 0.1107): outside.
        assert_eq!(
            REFERENCE_BOX.first_hit(&g, 0.0, 0.0, -std::f64::consts::FRAC_PI_2),
            None
        );
        // Every heading's turn sweeps it: 0.326 m < 0.471 m.
        assert_eq!(REFERENCE_BOX.turn_hit(&g, 0.0, 0.0), Some((px, py)));
    }

    /// A 2 x 2 m grid at 0.05 m with [`LETHAL`] cells at these centres.
    fn lethal_at(cells: &[(f64, f64)]) -> Grid<u8> {
        let mut g = Grid::new(-1.0, -1.0, 0.05, 40, 40, 0u8);
        for &(x, y) in cells {
            let (ix, iy) = g.cell_of(x, y).unwrap();
            g.data[iy * 40 + ix] = LETHAL;
        }
        g
    }

    /// A 3-cell wall 0.04 m inside the left side, all ahead of the axle, and a post just outside
    /// that side behind them. Turned 0.15 rad right the wall cells come out shallower and the post
    /// comes under the rear-left 2 mm deep, inside the wall's band: a new cell on a turn, refused.
    #[test]
    fn a_new_cell_on_a_turn_is_refused_whatever_the_band() {
        let wall = [(0.125, 0.275), (0.175, 0.275), (0.225, 0.275)];
        let post = (-0.025, 0.325);
        let g = lethal_at(&[wall[0], wall[1], wall[2], post]);
        let pressed = REFERENCE_BOX.pressed(&g, 0.0, 0.0, 0.0);
        assert!(
            (pressed.band_m[1] - 0.04).abs() < 1e-9,
            "{:?}",
            pressed.band_m
        );
        let alone = lethal_at(&[post]);
        assert_eq!(REFERENCE_BOX.first_hit(&alone, 0.0, 0.0, 0.0), None);
        assert!(REFERENCE_BOX.first_hit(&alone, 0.03, 0.0, -0.15).is_some());
        assert!(!REFERENCE_BOX.keeps_off(&pressed, &g, 0.03, 0.0, -0.15));
        assert!(
            REFERENCE_BOX.keeps_off(&pressed, &g, 0.03, 0.0, 0.0),
            "a straight slide"
        );
        // Judged on a list of the grid's occupied cells, the same.
        let (all, only) = (
            lethal_in(&g, [-1.0, 1.0, -1.0, 1.0]),
            lethal_in(&alone, [-1.0, 1.0, -1.0, 1.0]),
        );
        assert!(!REFERENCE_BOX.holds_any(&only, 0.0, 0.0, 0.0, 0.0));
        assert!(REFERENCE_BOX.holds_any(&only, 0.03, 0.0, -0.15, 0.0));
        assert!(!REFERENCE_BOX.keeps_off_among(&pressed, &all, 0.03, 0.0, -0.15));
        assert!(REFERENCE_BOX.keeps_off_among(&pressed, &all, 0.03, 0.0, 0.0));
        // A box round one cell's centre reads that cell alone.
        let (px, py) = post;
        let (ix, iy) = g.cell_of(px, py).unwrap();
        let (cx, cy) = g.center(ix, iy);
        assert_eq!(
            lethal_in(&g, [cx, cx, cy, cy]),
            vec![(iy * 40 + ix, cx, cy)]
        );
    }

    /// Three cells 0.04 m inside the left side and a fourth ahead of the nose in line with them:
    /// adjacent, they are a wall the base may slide on to the fourth; two cells apart they are
    /// three specks, which set no band, and the fourth may not come under.
    #[test]
    fn a_contact_run_needs_adjacent_cells() {
        for (step, slides) in [(0.05, true), (0.1, false)] {
            let g = lethal_at(&[
                (0.025, 0.275),
                (0.025 + step, 0.275),
                (0.025 + 2.0 * step, 0.275),
                (0.375, 0.275),
            ]);
            let pressed = REFERENCE_BOX.pressed(&g, 0.0, 0.0, 0.0);
            assert_eq!(pressed.band_m[1] > 0.0, slides, "step {step}");
            let ahead = lethal_at(&[(0.375, 0.275)]);
            assert_eq!(REFERENCE_BOX.first_hit(&ahead, 0.0, 0.0, 0.0), None);
            assert!(REFERENCE_BOX.first_hit(&ahead, 0.03, 0.0, 0.0).is_some());
            assert_eq!(
                REFERENCE_BOX.keeps_off(&pressed, &g, 0.03, 0.0, 0.0),
                slides,
                "step {step}"
            );
            let (all, only) = (
                lethal_in(&g, [-1.0, 1.0, -1.0, 1.0]),
                lethal_in(&ahead, [-1.0, 1.0, -1.0, 1.0]),
            );
            assert!(!REFERENCE_BOX.holds_any(&only, 0.0, 0.0, 0.0, 0.0));
            assert!(REFERENCE_BOX.holds_any(&only, 0.03, 0.0, 0.0, 0.0));
            assert_eq!(
                REFERENCE_BOX.keeps_off_among(&pressed, &all, 0.03, 0.0, 0.0),
                slides,
                "step {step}"
            );
        }
    }
}
