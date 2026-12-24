//! What the search reads of the map, each cell worked out when first asked for: the headings the
//! box may hold there, the turns it may make, the steps out of it, and its distance to the goal.

use std::cmp::Reverse;

use crate::costmap::{LETHAL, MAX_NON_INSCRIBED};
use crate::footprint::Footprint;
use crate::guard::TRIM_MARGIN_RAD;
use crate::{Grid, wrap};

use super::super::clear;
use super::drive_clear;
use super::mask::{Bins, Table};

pub(super) const HEADINGS: usize = 16;

/// The step along each heading, in cells, counter-clockwise: a base that drives straight along
/// one lands on a cell's centre.
pub(super) const STEPS: [(isize, isize); HEADINGS] = [
    (1, 0),
    (2, 1),
    (1, 1),
    (1, 2),
    (0, 1),
    (-1, 2),
    (-1, 1),
    (-2, 1),
    (-1, 0),
    (-2, -1),
    (-1, -1),
    (-1, -2),
    (0, -1),
    (1, -2),
    (1, -1),
    (2, -1),
];

/// Never a real answer in [`Cells::free`]: a turn free with no heading free.
const UNREAD: u32 = 1 << HEADINGS;
/// Set in [`Cells::moves`] once a cell's steps are read.
const READ: u32 = 1 << HEADINGS;

pub(super) fn heading_rad(k: usize) -> f64 {
    let (dx, dy) = STEPS[k];
    (dy as f64).atan2(dx as f64)
}

/// The turn from heading `k` to the next one counter-clockwise.
pub(super) fn gap_rad(k: usize) -> f64 {
    wrap(heading_rad((k + 1) % HEADINGS) - heading_rad(k))
}

/// The cells the centre passes between one end of step `k` and the other.
fn between((dx, dy): (isize, isize)) -> [(isize, isize); 2] {
    match (dx.abs(), dy.abs()) {
        (2, _) => [(dx / 2, 0), (dx / 2, dy)],
        (_, 2) => [(0, dy / 2), (dx, dy / 2)],
        // Both cells beside a diagonal, or the far end itself on a side step.
        _ => [(dx, 0), (0, dy)],
    }
}

/// One map and outline, with what was read of them so far.
#[derive(Clone, Debug)]
pub(super) struct Cells {
    pub cost: Grid<u8>,
    pub table: Table,
    /// The outline's, along the heading.
    length_m: f64,
    /// Occupied cells left of and below each corner: whether a cell has any near it.
    occupied: Vec<u32>,
    free: Vec<u32>,
    moves: Vec<u32>,
    /// Per offset of [`Cells::table`], the bits of [`Cells::free`] that an occupied cell there
    /// takes.
    takes: Vec<u32>,
}

impl Cells {
    /// For maps of `res` metres a cell: [`Cells::read`] takes one.
    pub fn new(fp: Footprint, res: f64) -> Self {
        let table = Table::new(fp, res);
        let poses: [Bins; HEADINGS] = std::array::from_fn(|k| Bins::at(heading_rad(k)));
        let turns: [Bins; HEADINGS] =
            std::array::from_fn(|k| Bins::turn(heading_rad(k), gap_rad(k), TRIM_MARGIN_RAD));
        let sets = || poses.iter().chain(&turns).enumerate();
        let takes = |b: &Bins| sets().fold(0, |a, (k, s)| a | u32::from(b.meets(s)) << k);
        Self {
            cost: Grid::default(),
            takes: table.offsets().map(takes).collect(),
            table,
            length_m: match fp {
                Footprint::Circle { radius_m } => 2.0 * radius_m,
                Footprint::Rect {
                    x_min_m, x_max_m, ..
                } => x_max_m - x_min_m,
            },
            occupied: Vec::new(),
            free: Vec::new(),
            moves: Vec::new(),
        }
    }

    /// Take a map of the same cell size, keeping the allocations; `false` when it is the one held.
    pub fn read(&mut self, cost: &Grid<u8>) -> bool {
        if self.cost == *cost {
            return false;
        }
        let mut data = std::mem::take(&mut self.cost.data);
        data.clear();
        data.extend_from_slice(&cost.data);
        self.cost = Grid { data, ..*cost };
        let (w, h) = (cost.width, cost.height);
        self.occupied.clear();
        self.occupied.resize((w + 1) * (h + 1), 0);
        for y in 0..h {
            let mut row = 0;
            for x in 0..w {
                row += u32::from(cost.data[y * w + x] == LETHAL);
                self.occupied[(y + 1) * (w + 1) + x + 1] = self.occupied[y * (w + 1) + x + 1] + row;
            }
        }
        for (v, unread) in [(&mut self.free, UNREAD), (&mut self.moves, 0)] {
            v.clear();
            v.resize(w * h, unread);
        }
        true
    }

    pub fn xy(&self, i: usize) -> (usize, usize) {
        (i % self.cost.width, i / self.cost.width)
    }

    pub fn center(&self, i: usize) -> (f64, f64) {
        let (x, y) = self.xy(i);
        self.cost.center(x, y)
    }

    /// The cell `step` away from `i`, which must be on the grid.
    pub fn along(&self, i: usize, (dx, dy): (isize, isize)) -> usize {
        i.wrapping_add_signed(dy * self.cost.width as isize + dx)
    }

    /// The headings blocked at cell `i`.
    pub fn blocked(&self, i: usize) -> Bins {
        let (x, y) = self.xy(i);
        self.table.blocked(&self.cost, x, y)
    }

    /// Whether any occupied cell is in the table's reach of cell `i`.
    fn near(&self, i: usize) -> bool {
        let (x, y) = self.xy(i);
        let (n, w) = (self.table.reach(), self.cost.width + 1);
        let (x0, x1) = (x.saturating_sub(n), (x + n + 1).min(self.cost.width));
        let (y0, y1) = (y.saturating_sub(n), (y + n + 1).min(self.cost.height));
        let sum = |x: usize, y: usize| self.occupied[y * w + x];
        sum(x1, y1) + sum(x0, y0) != sum(x0, y1) + sum(x1, y0)
    }

    /// Bit `k`: the box may face heading `k` at cell `i`. Bit `HEADINGS + k`: it may turn there
    /// between heading `k` and the next.
    pub fn free(&mut self, i: usize) -> u32 {
        if self.free[i] == UNREAD {
            let mut taken = 0;
            if self.near(i) {
                let (x, y) = self.xy(i);
                for (row, at) in self.table.rows(&self.cost, x, y) {
                    for (&c, &t) in row.iter().zip(&self.takes[at..]) {
                        taken |= if c == LETHAL { t } else { 0 };
                    }
                }
            }
            self.free[i] = !taken;
        }
        self.free[i]
    }

    /// Bit `k`: the centre may take step `k` from cell `i`, whose own cost is not looked at.
    pub fn moves(&mut self, i: usize) -> u32 {
        if self.moves[i] & READ == 0 {
            let (x, y) = self.xy(i);
            let open = |(dx, dy): (isize, isize)| {
                let (x, y) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                x < self.cost.width && y < self.cost.height && clear(self.cost.at(x, y))
            };
            self.moves[i] = STEPS.iter().enumerate().fold(READ, |a, (k, &s)| {
                a | u32::from(open(s) && between(s).into_iter().all(open)) << k
            });
        }
        self.moves[i]
    }

    /// Whether the base, which may face heading `k` at both ends, may drive step `k` from cell
    /// `i`. Between the two poses a box as long as the step covers nothing that neither does; a
    /// shorter one is looked at on the way too.
    pub fn drives(&mut self, i: usize, k: usize) -> bool {
        if self.moves(i) >> k & 1 == 0 {
            return false;
        }
        let (dx, dy) = STEPS[k];
        let (sx, sy) = (dx as f64 * self.cost.res, dy as f64 * self.cost.res);
        if sx.hypot(sy) <= self.length_m {
            return true;
        }
        let (x, y) = self.center(i);
        drive_clear(&self.cost, &self.table.fp, (x, y), (x + sx, y + sy))
    }
}

/// What a step costs, metres: its length, dearer where the cell it ends on costs more.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Prices {
    /// Per metre, by cost.
    pub rate: [f32; 256],
    /// The steps' lengths.
    len_m: [f32; HEADINGS],
}

impl Prices {
    pub fn new(res: f64, cost_weight: f64) -> Self {
        Self {
            // An inscribed cell, on the way out of a start inside the ring, as the dearest.
            rate: std::array::from_fn(|c| {
                let c = (c as f64).min(f64::from(MAX_NON_INSCRIBED));
                (1.0 + cost_weight * c / f64::from(MAX_NON_INSCRIBED)) as f32
            }),
            len_m: STEPS.map(|(dx, dy)| ((dx as f64).hypot(dy as f64) * res) as f32),
        }
    }

    pub fn step(&self, k: usize, onto: u8) -> f32 {
        self.len_m[k] * self.rate[usize::from(onto)]
    }
}

/// The open list's entry: the lowest `f` first, then the lowest index. Non-negative floats order
/// like their bits.
pub(super) fn entry(f: f32, i: u32) -> Reverse<u64> {
    Reverse(u64::from(f.to_bits()) << 32 | u64::from(i))
}

/// How many lists [`ToGoal`] keeps open at once. A step dearer than they span waits in the last.
const RING: usize = 32;

/// The cheapest way to one cell if turns were free, from every cell asked for: the search's
/// heuristic. It takes the search's steps at the search's prices, the box facing along each, and
/// leaves out the turns between them, so it never says more than the way costs.
#[derive(Clone, Debug, Default)]
pub(super) struct ToGoal {
    to: Option<usize>,
    dist: Vec<f32>,
    /// The cells still open, by distance in steps of a cell's side. No step is shorter, so
    /// those of one list cannot better each other and need no order.
    open: Vec<Vec<u32>>,
    /// The list looked at, counted on past the ring's end.
    at: usize,
    left: usize,
}

impl ToGoal {
    /// The map or the prices changed: what was worked out no longer holds.
    pub fn forget(&mut self) {
        self.to = None;
    }

    #[cfg(test)]
    pub fn target(&self) -> Option<usize> {
        self.to
    }

    pub fn aim(&mut self, cells: &Cells, to: usize) {
        if self.to == Some(to) {
            return;
        }
        self.to = Some(to);
        self.dist.clear();
        self.dist.resize(cells.cost.data.len(), f32::INFINITY);
        self.open.resize_with(RING, Vec::new);
        self.open.iter_mut().for_each(Vec::clear);
        self.dist[to] = 0.0;
        self.open[0].push(to as u32);
        (self.at, self.left) = (0, 1);
    }

    /// From cell `i`, or `None` when no way leads from it.
    pub fn from(&mut self, cells: &mut Cells, prices: &Prices, i: usize) -> Option<f32> {
        let side = cells.cost.res as f32;
        // Settled once every list up to its own is done.
        while self.dist[i] >= self.at as f32 * side {
            if self.left == 0 {
                break;
            }
            let now = self.at % RING;
            let mut list = std::mem::take(&mut self.open[now]);
            self.left -= list.len();
            for j in list.drain(..) {
                let j = j as usize;
                let d = self.dist[j];
                // Bettered since, and done from a list before.
                if d < self.at as f32 * side {
                    continue;
                }
                if d >= (self.at + 1) as f32 * side {
                    self.put(j, d / side);
                    continue;
                }
                let moves = cells.moves(j);
                let faced = cells.free(j);
                let onto = cells.cost.data[j];
                for (k, &(dx, dy)) in STEPS.iter().enumerate() {
                    // A step into `j` along `k` starts where the opposite step out of it ends.
                    if moves >> ((k + HEADINGS / 2) % HEADINGS) & faced >> k & 1 == 0 {
                        continue;
                    }
                    let from = cells.along(j, (-dx, -dy));
                    if cells.free(from) >> k & 1 == 0 {
                        continue;
                    }
                    let d = d + prices.step(k, onto);
                    if d < self.dist[from] {
                        self.dist[from] = d;
                        self.put(from, d / side);
                    }
                }
            }
            self.open[now] = list;
            self.at += 1;
        }
        let d = self.dist[i];
        d.is_finite().then_some(d)
    }

    /// Put a cell this many sides away in its list, never the one in hand: a step is a side long
    /// at least.
    fn put(&mut self, i: usize, sides: f32) {
        let on = (sides as usize).clamp(self.at + 1, self.at + RING - 1);
        self.open[on % RING].push(i as u32);
        self.left += 1;
    }
}
