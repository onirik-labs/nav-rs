//! Which headings an outline may hold at a point: a circle of [`BINS`] bins, a bit set wherever
//! an occupied cell is under the outline at some heading of the bin. One look at the cells
//! round a point answers every heading and every turn there.

use std::f64::consts::TAU;

use crate::costmap::LETHAL;
use crate::footprint::Footprint;
use crate::{Grid, wrap};

const BINS: usize = 256;
pub(super) const BIN_RAD: f64 = TAU / BINS as f64;
/// Rounding room on the outline and on a bin's edge: it only blocks more.
const EPS: f64 = 1e-9;

/// The bin of heading `th`. Bin `b` is centred on `b * BIN_RAD`.
fn bin(th: f64) -> usize {
    (th / BIN_RAD).round().rem_euclid(BINS as f64) as usize % BINS
}

/// A set of heading bins.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Bins([u64; BINS / 64]);

impl Bins {
    const ALL: Self = Self([u64::MAX; BINS / 64]);

    /// The bin holding `th`.
    pub fn at(th: f64) -> Self {
        let mut out = Self::default();
        out.set(bin(th));
        out
    }

    /// Every bin a turn from `from` through `by` radians (signed) passes, run `margin` past both
    /// ends.
    pub fn turn(from: f64, by: f64, margin: f64) -> Self {
        let lo = from.min(from + by) - margin;
        let span = by.abs() + 2.0 * margin;
        // A span short of a whole turn by less than a bin may start and end in the same one.
        if span >= TAU - BIN_RAD {
            return Self::ALL;
        }
        let mut out = Self::default();
        let last = bin(lo + span);
        let mut b = bin(lo);
        out.set(b);
        while b != last {
            b = (b + 1) % BINS;
            out.set(b);
        }
        out
    }

    fn set(&mut self, b: usize) {
        self.0[b / 64] |= 1 << (b % 64);
    }

    fn add(&mut self, o: &Self) {
        for (a, b) in self.0.iter_mut().zip(o.0) {
            *a |= b;
        }
    }

    pub fn meets(&self, o: &Self) -> bool {
        self.0.iter().zip(o.0).any(|(a, b)| a & b != 0)
    }
}

/// The headings at which the box `fp` covers a point `(dx, dy)` off its turn centre.
fn covering(fp: &Footprint, dx: f64, dy: f64) -> Bins {
    let (r, phi) = (dx.hypot(dy), dy.atan2(dx));
    let inside = |th: f64| {
        let (s, c) = (phi - th).sin_cos();
        fp.contains_grown(r * c, r * s, EPS)
    };
    let Footprint::Rect {
        x_min_m,
        x_max_m,
        y_min_m,
        y_max_m,
    } = *fp
    else {
        return if inside(0.0) {
            Bins::ALL
        } else {
            Bins::default()
        };
    };
    // Turning, the point comes under the outline or leaves it only where it crosses a side's
    // line: no crossing is NaN.
    let (a, b) = ((x_min_m / r).acos(), (x_max_m / r).acos());
    let (c, d) = ((y_min_m / r).asin(), (y_max_m / r).asin());
    let half = TAU / 2.0;
    let mut at = [a, -a, b, -b, c, half - c, d, half - d];
    let mut n = 0;
    for i in 0..at.len() {
        let th = phi - at[i];
        if th.is_finite() && inside(th) {
            at[n] = th.rem_euclid(TAU);
            n += 1;
        }
    }
    let at = &mut at[..n];
    at.sort_unstable_by(f64::total_cmp);
    if at.is_empty() {
        return if inside(0.0) {
            Bins::ALL
        } else {
            Bins::default()
        };
    }
    let mut out = Bins::default();
    for i in 0..n {
        let to = if i + 1 < n { at[i + 1] } else { at[0] + TAU };
        // The crossing itself, for an outline that only touches the point.
        let by = if inside((at[i] + to) / 2.0) {
            to - at[i]
        } else {
            0.0
        };
        out.add(&Bins::turn(at[i], by, EPS));
    }
    out
}

/// The headings blocked at any point `(x, y)`: slower than [`Table::blocked`], which knows the
/// cell centres' in advance.
pub(super) fn blocked_at(fp: &Footprint, cost: &Grid<u8>, x: f64, y: f64) -> Bins {
    let r = fp.circumscribed_m();
    let n = (r / cost.res).ceil() as isize + 1;
    let cx = ((x - cost.origin_x) / cost.res).floor() as isize;
    let cy = ((y - cost.origin_y) / cost.res).floor() as isize;
    let mut out = Bins::default();
    for iy in (cy - n).max(0)..(cy + n + 1).min(cost.height as isize) {
        for ix in (cx - n).max(0)..(cx + n + 1).min(cost.width as isize) {
            if cost.at(ix as usize, iy as usize) == LETHAL {
                let (px, py) = cost.center(ix as usize, iy as usize);
                out.add(&covering(fp, px - x, py - y));
            }
        }
    }
    out
}

/// Per offset between two cells of `res`: the headings at which the outline on the one covers
/// the other.
#[derive(Clone, Debug)]
pub(super) struct Table {
    pub fp: Footprint,
    pub res: f64,
    /// The offsets run over `-n..=n` cells both ways, row by row.
    n: usize,
    bins: Vec<Bins>,
}

impl Table {
    pub fn new(fp: Footprint, res: f64) -> Self {
        let n = (fp.circumscribed_m() / res).ceil() as usize;
        let off = |i: usize| (i as f64 - n as f64) * res;
        let side = 2 * n + 1;
        let bins = (0..side * side)
            .map(|i| covering(&fp, off(i % side), off(i / side)))
            .collect();
        Self { fp, res, n, bins }
    }

    /// How many cells away an occupied cell may still be under the outline.
    pub fn reach(&self) -> usize {
        self.n
    }

    /// Per offset, row by row.
    pub fn offsets(&self) -> impl Iterator<Item = &Bins> {
        self.bins.iter()
    }

    /// The rows of `cost` in reach of cell `(ix, iy)`, each with the offset its first cell is at.
    pub fn rows<'a>(
        &self,
        cost: &'a Grid<u8>,
        ix: usize,
        iy: usize,
    ) -> impl Iterator<Item = (&'a [u8], usize)> + use<'a> {
        let n = self.n;
        let (x0, x1) = (ix.saturating_sub(n), (ix + n + 1).min(cost.width));
        (iy.saturating_sub(n)..(iy + n + 1).min(cost.height)).map(move |y| {
            let row = &cost.data[y * cost.width + x0..y * cost.width + x1];
            (row, (y + n - iy) * (2 * n + 1) + (x0 + n - ix))
        })
    }

    /// The headings blocked with the turn centre on cell `(ix, iy)`'s centre, by the rule of
    /// [`Footprint::first_hit`].
    pub fn blocked(&self, cost: &Grid<u8>, ix: usize, iy: usize) -> Bins {
        let mut out = Bins::default();
        for (row, at) in self.rows(cost, ix, iy) {
            for (&c, b) in row.iter().zip(&self.bins[at..]) {
                if c == LETHAL {
                    out.add(b);
                }
            }
        }
        out
    }
}

/// `by`, a turn the short way, and the turn to the same heading the other way round.
pub(crate) fn both_ways(from: f64, to: f64) -> [f64; 2] {
    let by = wrap(to - from);
    [by, by - TAU.copysign(by)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::footprint::REFERENCE_BOX;
    use crate::guard::{TRIM_MARGIN_RAD, arc_hit};
    use crate::sim::Noise;

    /// A box twice as long as it is wide, most of it ahead of the turn centre.
    const LONG: Footprint = Footprint::Rect {
        x_min_m: -0.21,
        x_max_m: 0.52,
        y_min_m: -0.18,
        y_max_m: 0.18,
    };

    fn grown(fp: Footprint, by: f64) -> Footprint {
        let Footprint::Rect {
            x_min_m,
            x_max_m,
            y_min_m,
            y_max_m,
        } = fp
        else {
            panic!("a box");
        };
        Footprint::Rect {
            x_min_m: x_min_m - by,
            x_max_m: x_max_m + by,
            y_min_m: y_min_m - by,
            y_max_m: y_max_m + by,
        }
    }

    /// Random occupied cells round random points, on a cell's centre and off it: a heading or a
    /// turn the bins call free is free by the outline and by the guard's sweep, and one they call
    /// blocked is blocked within a bin's width. Without the margin at both ends of a turn some
    /// are free that the guard would stop.
    #[test]
    fn no_heading_or_turn_is_free_where_the_guard_finds_a_hit() {
        let mut rnd = Noise::new(7);
        let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
        let (mut free, mut blocked, mut bare) = (0, 0, 0);
        for fp in [REFERENCE_BOX, LONG] {
            let grown = grown(fp, 5e-4);
            let table = Table::new(fp, 0.05);
            for _ in 0..1000 {
                let mut g = Grid::new(-1.0, -1.0, 0.05, 40, 40, 0u8);
                for _ in 0..4 {
                    let (x, y) = (draw(-0.6, 0.6), draw(-0.6, 0.6));
                    let (ix, iy) = g.cell_of(x, y).unwrap();
                    g.data[iy * 40 + ix] = LETHAL;
                }
                let (ix, iy) = (draw(16.0, 23.99) as usize, draw(16.0, 23.99) as usize);
                let (cx, cy) = g.center(ix, iy);
                let (px, py) = (cx + draw(-0.02, 0.02), cy + draw(-0.02, 0.02));
                let (from, by) = (draw(-4.0, 4.0), draw(-3.0, 3.0));
                for (x, y, bins) in [
                    (cx, cy, table.blocked(&g, ix, iy)),
                    (px, py, blocked_at(&fp, &g, px, py)),
                ] {
                    if bins.meets(&Bins::at(from)) {
                        blocked += 1;
                        let near = (-100..=100).any(|k| {
                            let th = from + BIN_RAD * f64::from(k) / 100.0;
                            grown.first_hit(&g, x, y, th).is_some()
                        });
                        assert!(near, "{fp:?} at ({x}, {y}) facing {from}");
                    } else {
                        let hit = fp.first_hit(&g, x, y, from);
                        assert_eq!(hit, None, "{fp:?} at ({x}, {y}) facing {from}");
                    }
                    let hit = arc_hit(&fp, &g, x, y, from, by, by);
                    if !bins.meets(&Bins::turn(from, by, TRIM_MARGIN_RAD)) {
                        free += 1;
                        assert_eq!(hit, None, "{fp:?} at ({x}, {y}) from {from} by {by}");
                    }
                    bare += usize::from(!bins.meets(&Bins::turn(from, by, 0.0)) && hit.is_some());
                }
            }
        }
        assert!(free > 500 && blocked > 500, "{free} free, {blocked}");
        assert!(bare > 0, "the margin is what the guard's sweep needs");
    }

    /// A turn is its bins from end to end, the way it goes, through the seam at pi too.
    #[test]
    fn a_turn_covers_its_bins_and_no_others() {
        let deg = f64::to_radians;
        let t = Bins::turn(deg(170.0), deg(30.0), 0.0);
        for (at, inside) in [
            (170.0, true),
            (-175.0, true),
            (-160.0, true),
            (160.0, false),
        ] {
            assert_eq!(t.meets(&Bins::at(deg(at))), inside, "{at}");
        }
        assert_eq!(t, Bins::turn(deg(200.0), deg(-30.0), 0.0));
        assert_eq!(Bins::turn(0.3, TAU, 0.0), Bins::ALL);
        assert_eq!(both_ways(0.0, 1.0), [1.0, 1.0 - TAU]);
    }
}
