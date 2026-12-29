//! The fastest way left to the goal from every cell, for a disc as wide as the base.

use crate::Grid;

/// The way is for a disc as wide as the base, or where none leads to the goal for one of 2/3 or 1/3 of
/// that, or for a point: it then goes through the gap that lacks the least, to a third.
pub(super) const DISCS: usize = 4;
/// None of the [`DISCS`].
pub(super) const NO_WAY: usize = DISCS;
/// The disc in hand may not stand here.
const NARROW: u8 = 1;
/// Nor may the turn centre of the base.
const TAKEN: u8 = 2;
/// Reached from where the disc may stand: no way leads on through it. It is there because the disc
/// is wider than the outline shows where the base stands nose to a wall: from there a way runs back.
const TAIL: u8 = 4;
/// Looked at from the start.
const SEEN: u8 = 8;
/// Shifted by which one it is: one of the [`DISCS`] but the last may not stand here.
const NO_DISC: u8 = 16;

/// A step along a side of a cell and one across where nothing is near, in parts of a cell: their
/// ratio is within 1 % of the diagonal's.
const SIDE: u32 = 35;
const ACROSS: u32 = 49;
/// A step takes no more than so many times longer for what is near: it bounds how many lists hold
/// all that is open at once.
const DEAREST: f64 = 20.0;
const NONE: u32 = u32::MAX;

/// The way left from every cell, spread out from the goal.
#[derive(Clone, Debug, Default)]
pub(super) struct Field {
    /// The time, in parts of what a cell takes at top speed, and the way driven in it.
    parts: Vec<u32>,
    way_m: Vec<f32>,
    /// What a step along a side and one across take, by the cost of the cell they end on.
    steps: Vec<[u32; 2]>,
    kind: Vec<u8>,
    open: Vec<Vec<u32>>,
    m_a_part: f64,
    /// Per cell, the next one on the way.
    next: Vec<u32>,
    /// Per cell, the bearing of the way from it, NaN until asked for.
    bearing: Vec<f32>,
    /// How often it was spread out: each time goes over all the map.
    #[cfg(test)]
    pub spreads: usize,
}

/// The bearing of the way is that of the cell so many steps on: from one step to the next it has
/// eight.
const AHEAD: usize = 8;

impl Field {
    /// `rate` is how much longer driving takes, by cost.
    pub fn clear<T>(&mut self, map: &Grid<T>, rate: impl Fn(u8) -> f64) {
        let n = map.data.len();
        self.steps.clear();
        self.steps.extend((0..=u8::MAX).map(|c| {
            let rate = rate(c).clamp(1.0, DEAREST);
            [SIDE, ACROSS].map(|parts| (f64::from(parts) * rate) as u32)
        }));
        self.kind.clear();
        self.kind.resize(n, 0);
        let ring = self.steps.iter().fold(0, |a, s| a.max(s[1])) as usize + 1;
        self.open.resize_with(ring, Vec::new);
        self.open.iter_mut().for_each(Vec::clear);
        self.m_a_part = map.res / f64::from(SIDE);
    }

    /// No turn centre on cell `i`.
    pub fn take(&mut self, i: usize) {
        self.kind[i] |= TAKEN;
    }

    /// No disc of radius `r`, nor a smaller one, with its middle within its own of `(x, y)`.
    pub fn stamp<T: Copy>(&mut self, map: &Grid<T>, (x, y): (f64, f64), r: f64) {
        let cells = |from: f64, n: usize| {
            let first = ((from - r) / map.res).max(0.0) as usize;
            first..(((from + r) / map.res + 1.0).max(0.0) as usize).min(n)
        };
        for iy in cells(y - map.origin_y, map.height) {
            for ix in cells(x - map.origin_x, map.width) {
                let (cx, cy) = map.center(ix, iy);
                let off = (cx - x) * (cx - x) + (cy - y) * (cy - y);
                for disc in 0..DISCS - 1 {
                    let r = r * (1.0 - disc as f64 / (DISCS - 1) as f64);
                    if off > r * r {
                        break;
                    }
                    self.kind[iy * map.width + ix] |= NO_DISC << disc;
                }
            }
        }
    }

    /// Work it out from `goal`, for one of the [`DISCS`]. Where that is taken, from what lies within
    /// `within_m` of it. A narrow place round it, to `round_m`, is left as it was entered.
    pub fn spread(
        &mut self,
        map: &Grid<u8>,
        goal: (f64, f64),
        within_m: f64,
        round_m: f64,
        disc: usize,
    ) {
        #[cfg(test)]
        {
            self.spreads += 1;
        }
        let n = map.data.len();
        self.parts.clear();
        self.parts.resize(n, NONE);
        self.way_m.clear();
        self.way_m.resize(n, 0.0);
        self.next.clear();
        self.next.resize(n, NONE);
        self.bearing.clear();
        self.bearing.resize(n, f32::NAN);
        for kind in &mut self.kind {
            let is_narrow = !Self::stands(*kind & !TAKEN, disc);
            *kind = *kind & !(NARROW | TAIL | SEEN) | if is_narrow { NARROW } else { 0 };
        }
        let Some((gx, gy)) = map.cell_of(goal.0, goal.1) else {
            return;
        };
        let (w, h) = (map.width, map.height);
        let off_m = |i: usize| {
            let (x, y) = map.center(i % w, i / w);
            (x - goal.0).hypot(y - goal.1)
        };
        let first = gy * w + gx;
        if self.kind[first] & TAKEN == 0 {
            self.parts[first] = 0;
            self.open[0].push(first as u32);
        } else {
            // All as if it were there: they lie on one ring at most a tolerance wide.
            for i in (0..w * h).filter(|&i| off_m(i) <= within_m) {
                if self.kind[i] & TAKEN == 0 {
                    self.parts[i] = 0;
                    self.open[0].push(i as u32);
                }
            }
        }
        let (side_m, across_m) = (map.res as f32, (map.res * 1.4) as f32);
        let (mut at, mut empty) = (0u32, 0);
        let ring = self.open.len();
        while empty < ring {
            let now = at as usize % ring;
            let mut list = std::mem::take(&mut self.open[now]);
            empty = if list.is_empty() { empty + 1 } else { 0 };
            for i in list.drain(..) {
                let i = i as usize;
                if self.parts[i] != at {
                    continue;
                }
                let is_tail = self.kind[i] & TAIL != 0;
                let is_wide = self.kind[i] & NARROW == 0;
                let (x, y) = (i % w, i / w);
                // The base drives them the other way, onto the cell in hand.
                let [side, across] = self.steps[usize::from(map.data[i])];
                for (dx, dy) in [
                    (-1isize, 0isize),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (-1, 1),
                    (1, -1),
                    (1, 1),
                ] {
                    let (nx, ny) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let j = ny * w + nx;
                    let (long, long_m) = if dx != 0 && dy != 0 {
                        (across, across_m)
                    } else {
                        (side, side_m)
                    };
                    let to = at + long;
                    let kind = self.kind[j];
                    if kind & TAKEN != 0 || to >= self.parts[j] {
                        continue;
                    }
                    let into_narrow = kind & NARROW != 0;
                    if is_tail && !into_narrow {
                        continue;
                    }
                    let tail = into_narrow && (is_tail || is_wide || off_m(j) > round_m);
                    self.kind[j] = if tail { kind | TAIL } else { kind & !TAIL };
                    self.parts[j] = to;
                    self.way_m[j] = self.way_m[i] + long_m;
                    self.next[j] = i as u32;
                    self.open[to as usize % ring].push(j as u32);
                }
            }
            self.open[now] = list;
            at += 1;
        }
    }

    /// Whether a cell of this kind is one where one of the [`DISCS`] may stand; the last for any after it.
    pub fn stands(kind: u8, disc: usize) -> bool {
        kind & TAKEN == 0 && (disc >= DISCS - 1 || kind & NO_DISC << disc == 0)
    }

    pub fn kinds(&self) -> &[u8] {
        &self.kind
    }

    /// The way left from every cell, m, infinite where none leads on.
    pub fn lefts(&self) -> impl Iterator<Item = f32> {
        let all = self.parts.iter().zip(&self.way_m);
        all.map(|(parts, m)| if *parts == NONE { f32::INFINITY } else { *m })
    }

    /// The cells of the way from cell `i` on.
    pub fn way(&self, i: usize) -> impl Iterator<Item = usize> {
        let next = |i: &usize| (self.next[*i] != NONE).then(|| self.next[*i] as usize);
        std::iter::successors(Some(i), next)
    }

    /// The place reached that is nearest to `to` in a straight line, and how far from it that is, m.
    pub fn nearest(&self, map: &Grid<u8>, to: (f64, f64)) -> Option<((f64, f64), f64)> {
        let reached = (0..self.parts.len()).filter(|&i| self.parts[i] != NONE);
        let places = reached.map(|i| {
            let (x, y) = map.center(i % map.width, i / map.width);
            ((x, y), (x - to.0).hypot(y - to.1))
        });
        places.min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Whether it got from where it was spread to `to`, or where that is taken to what lies within `within_m`
    /// of it: to where [`Self::spread`] begins from there.
    pub fn has_reached(&self, map: &Grid<u8>, to: (f64, f64), within_m: f64) -> bool {
        let Some((x, y)) = map.cell_of(to.0, to.1) else {
            return false;
        };
        let i = y * map.width + x;
        if self.kind[i] & TAKEN == 0 {
            return self.parts[i] != NONE;
        }
        let nearest = self.nearest(map, to);
        nearest.is_some_and(|(_, off_m)| off_m <= within_m)
    }

    /// From cell `i`, m, and `None` where no way leads from it.
    pub fn left_m(&self, i: usize) -> Option<f64> {
        (self.parts[i] != NONE).then(|| f64::from(self.way_m[i]))
    }

    /// Whether a way leads from cell `i`, and from the nearest place too where the disc may stand:
    /// a narrow strip along a wall may lead on through a gap that no disc fits.
    pub fn leads(&mut self, i: usize, width: usize) -> bool {
        if self.parts[i] == NONE || self.kind[i] & NARROW == 0 {
            return self.parts[i] != NONE;
        }
        let mut list = std::mem::take(&mut self.open[0]);
        list.push(i as u32);
        self.kind[i] |= SEEN;
        let (mut k, mut leads) = (0, true);
        'all: while let Some(&at) = list.get(k) {
            k += 1;
            let (x, y) = (at as usize % width, at as usize / width);
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                let j = ny.wrapping_mul(width).wrapping_add(nx);
                if nx >= width || j >= self.kind.len() || self.kind[j] & (TAKEN | SEEN) != 0 {
                    continue;
                }
                if self.kind[j] & NARROW == 0 {
                    leads = self.parts[j] != NONE;
                    break 'all;
                }
                self.kind[j] |= SEEN;
                list.push(j as u32);
            }
        }
        list.clear();
        self.open[0] = list;
        leads
    }

    /// How far the base would get at top speed in the time that way takes, m.
    pub fn dear_m(&self, i: usize) -> f64 {
        f64::from(self.parts[i]) * self.m_a_part
    }

    /// Which way it leads from cell `i`, rad, and `None` within a few cells of its end.
    pub fn bearing(&mut self, i: usize, width: usize) -> Option<f64> {
        if self.bearing[i].is_nan() {
            let mut to = i;
            for _ in 0..AHEAD {
                match self.next[to] {
                    NONE => {
                        to = i;
                        break;
                    }
                    next => to = next as usize,
                }
            }
            let (dx, dy) = (
                (to % width) as f32 - (i % width) as f32,
                (to / width) as f32 - (i / width) as f32,
            );
            self.bearing[i] = if to == i { f32::INFINITY } else { dy.atan2(dx) };
        }
        let bearing = self.bearing[i];
        bearing.is_finite().then(|| f64::from(bearing))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall with one gap: the way goes round to it if a disc fits and nowhere if not. Nose to
    /// the wall, where no disc stands, a way leads off too.
    #[test]
    fn the_way_left_goes_through_what_the_disc_fits() {
        let map = Grid::new(0.0, 0.0, 0.1, 40, 40, 0u8);
        for (gap, fits) in [(8, true), (2, false)] {
            let mut field = Field::default();
            field.clear(&map, |_| 1.0);
            for y in gap..40 {
                field.take(y * 40 + 20);
                field.stamp(&map, map.center(20, y), 0.3);
            }
            field.spread(&map, (3.0, 3.0), 0.0, 0.5, 0);
            assert_eq!(field.left_m(30 * 40 + 30), Some(0.0));
            assert_eq!(field.left_m(30 * 40 + 20), None);
            for x in [10, 19] {
                let i = 30 * 40 + x;
                let left = field.left_m(i).filter(|_| field.leads(i, 40));
                assert_eq!(left.is_some(), fits, "gap {gap}, from {x}: {left:?}");
                assert!(left.is_none_or(|m| m > 5.0), "{left:?}");
            }
        }
    }
}
