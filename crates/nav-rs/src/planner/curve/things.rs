//! What a base may not touch, found by place, and whether an outline that moves meets any of it.

use crate::Grid;
use crate::Pose2;
use crate::costmap::LETHAL;
use crate::footprint::{CUTS, Cell, Footprint, Points, Pressed};

/// The side of a bucket, m.
const BUCKET_M: f64 = 0.2;
/// Rounding room on the outline: it only blocks more.
const EPS_M: f64 = 1e-9;
/// So often an arc is halved before what is within its sagitta counts as met: a turn of 11 degrees
/// is then off by less than a hundredth of a millimetre.
const HALVES: usize = 5;

/// So far a base may slide along what it stands on, m: farther off nothing is read for it.
const AWAY_M: f64 = 1.5;

type Rot = (f64, f64);

/// One piece of driving seen from the base where it begins: what stands still there moves back
/// along a straight line, or turns round the arc's centre.
#[derive(Clone, Copy, Debug)]
pub(super) struct Motion {
    /// Straight ahead, m, less than 0 back. 0 on an arc and on a turn.
    straight_m: f64,
    /// The arc's centre, to the left.
    centre_m: f64,
    /// Turned at both ends.
    ends: [Rot; 2],
    halves: [Rot; HALVES],
    /// The most that an arc leaves its chord by.
    sagitta_m: f64,
    /// No point of the outline goes farther.
    pub reach_m: f64,
}

impl Motion {
    pub fn straight(by_m: f64) -> Self {
        Self {
            straight_m: by_m,
            centre_m: 0.0,
            ends: [(0.0, 1.0); 2],
            halves: [(0.0, 1.0); HALVES],
            sagitta_m: 0.0,
            reach_m: by_m.abs(),
        }
    }

    /// Along an arc, `by_m` less than 0 back, or a straight line where `curvature` is 0.
    pub fn drive(fp: &Footprint, by_m: f64, curvature: f64) -> Self {
        if curvature == 0.0 {
            Self::straight(by_m)
        } else {
            Self::round(fp, 1.0 / curvature, 0.0, by_m * curvature)
        }
    }

    /// On the spot, from `margin` before the heading now to `margin` past `by`.
    pub fn turn(fp: &Footprint, by: f64, margin: f64) -> Self {
        let margin = margin.copysign(by);
        Self::round(fp, 0.0, -margin, by + margin)
    }

    fn round(fp: &Footprint, centre_m: f64, from: f64, to: f64) -> Self {
        let far_m = fp.circumscribed_m() + centre_m.abs();
        let by = to - from;
        Self {
            straight_m: 0.0,
            centre_m,
            ends: [from.sin_cos(), to.sin_cos()],
            halves: std::array::from_fn(|k| (by / f64::from(2 << k)).sin_cos()),
            sagitta_m: far_m * (1.0 - (by / 2.0).cos()),
            reach_m: far_m * from.abs().max(to.abs()),
        }
    }

    fn turned(&self, (x, y): (f64, f64), (sin, cos): Rot) -> (f64, f64) {
        let y = y - self.centre_m;
        (cos * x + sin * y, cos * y - sin * x + self.centre_m)
    }
}

/// An outline as a box by its middle and half sides; a circle keeps its radius beside, a hull its cuts.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
    pub mid: (f64, f64),
    half: (f64, f64),
    round_m: Option<f64>,
    cuts: Option<Cuts>,
}

/// The lines that cut the corners off a box, `[nx, ny, d]` on the left, and the corners that they leave there.
#[derive(Clone, Copy, Debug)]
struct Cuts {
    lines: [[f64; 3]; CUTS],
    corners: [(f64, f64); CUTS + 2],
}

impl Cuts {
    /// Whether one of them, or the line from `a` to `b` itself, has the outline on one side and that line on the other.
    fn part(&self, a: (f64, f64), b: (f64, f64), grow_m: f64) -> bool {
        let beside = |side: f64| {
            let past =
                |p: (f64, f64), [nx, ny, d]: &[f64; 3]| nx * p.0 + ny * side * p.1 > d + grow_m;
            self.lines.iter().any(|l| past(a, l) && past(b, l))
        };
        if beside(1.0) || beside(-1.0) {
            return true;
        }
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let off = dx * a.1 - dy * a.0;
        // Grown, a corner goes out by more than the sides: under 1.42 times as far where they meet at a right angle.
        let more = 1.5 * grow_m * dx.hypot(dy);
        let out = |s: f64| {
            let to = self.corners.iter().map(|(x, y)| dx.abs() * y - s * dy * x);
            to.fold(f64::NEG_INFINITY, f64::max) + more
        };
        off > out(1.0) || -off > out(-1.0)
    }
}

impl Shape {
    pub fn new(fp: &Footprint) -> Self {
        match *fp {
            Footprint::Circle { radius_m } => Self {
                mid: (0.0, 0.0),
                half: (radius_m, radius_m),
                round_m: Some(radius_m),
                cuts: None,
            },
            Footprint::Rect {
                x_min_m,
                x_max_m,
                y_min_m,
                y_max_m,
            } => Self {
                mid: ((x_min_m + x_max_m) / 2.0, (y_min_m + y_max_m) / 2.0),
                half: ((x_max_m - x_min_m) / 2.0, (y_max_m - y_min_m) / 2.0),
                round_m: None,
                cuts: None,
            },
            Footprint::Hull(hull) => Self {
                cuts: Some(Cuts {
                    lines: hull.cuts,
                    corners: hull.joints(),
                }),
                ..Self::new(&fp.boxed())
            },
        }
    }

    pub fn half_width_m(&self) -> f64 {
        self.half.1
    }

    pub fn length_m(&self) -> f64 {
        2.0 * self.half.0
    }

    /// Whether the line from `a` to `b`, seen from the base, comes within `grow_m` of the outline.
    fn meets(&self, a: (f64, f64), b: (f64, f64), grow_m: f64) -> bool {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        if let Some(r) = self.round_m {
            let long = dx * dx + dy * dy;
            let t = if long > 0.0 {
                (-(a.0 * dx + a.1 * dy) / long).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return (a.0 + t * dx).hypot(a.1 + t * dy) <= r + grow_m;
        }
        let half = (self.half.0 + grow_m, self.half.1 + grow_m);
        let mid = (
            (a.0 + b.0) / 2.0 - self.mid.0,
            (a.1 + b.1) / 2.0 - self.mid.1,
        );
        line_meets(half, mid, (dx / 2.0, dy / 2.0))
            && !self.cuts.is_some_and(|c| c.part(a, b, grow_m))
    }

    /// Whether what [`line_meets`] says of its box is all there is to say on a straight way.
    fn is_box(&self) -> bool {
        self.round_m.is_none() && self.cuts.is_none()
    }

    /// [`Shape::meets`] for the way a point takes under `m`: an arc is halved until its sagitta
    /// is nothing.
    fn crosses(&self, m: &Motion, p: (f64, f64)) -> bool {
        if m.sagitta_m == 0.0 {
            let to = (p.0 - m.straight_m, p.1);
            return self.meets(p, to, EPS_M);
        }
        self.crosses_arc(m, m.turned(p, m.ends[0]), m.turned(p, m.ends[1]), 0)
    }

    fn crosses_arc(&self, m: &Motion, a: (f64, f64), b: (f64, f64), halved: usize) -> bool {
        // Half an arc leaves its chord by a little more than a quarter. The radius `sagitta_m` is for
        // makes up for it: an arc bends into the outline only where it is no farther from its centre
        // than the base's own is, and that radius is longer by the reach of the outline.
        let sagitta_m = m.sagitta_m / (1 << (2 * halved)) as f64;
        if !self.meets(a, b, sagitta_m + EPS_M) {
            return false;
        }
        if halved == HALVES || self.meets(a, a, EPS_M) || self.meets(b, b, EPS_M) {
            return true;
        }
        let mid = m.turned(a, m.halves[halved]);
        self.crosses_arc(m, a, mid, halved + 1) || self.crosses_arc(m, mid, b, halved + 1)
    }
}

/// Whether a line, by its middle and half its run, meets a box round the origin: no axis of either
/// parts them.
fn line_meets(half: (f64, f64), mid: (f64, f64), run: (f64, f64)) -> bool {
    let (rx, ry) = (run.0.abs(), run.1.abs());
    (mid.0.abs() <= half.0 + rx)
        & (mid.1.abs() <= half.1 + ry)
        & ((run.0 * mid.1 - run.1 * mid.0).abs() <= half.0 * ry + half.1 * rx)
}

/// A pose with the sine and cosine of its heading.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stand {
    pub x: f64,
    pub y: f64,
    pub sin: f64,
    pub cos: f64,
}

impl Stand {
    pub fn new(at: Pose2) -> Self {
        let (sin, cos) = at.theta_rad.sin_cos();
        Self {
            x: at.x_m,
            y: at.y_m,
            sin,
            cos,
        }
    }

    pub fn apply(&self, (x, y): (f64, f64)) -> (f64, f64) {
        (
            self.x + self.cos * x - self.sin * y,
            self.y + self.sin * x + self.cos * y,
        )
    }

    fn seen(&self, (x, y): (f64, f64)) -> (f64, f64) {
        let (dx, dy) = (x - self.x, y - self.y);
        (self.cos * dx + self.sin * dy, self.cos * dy - self.sin * dx)
    }
}

/// Places by buckets, each row of buckets in one piece.
#[derive(Clone, Debug, Default)]
pub(super) struct Things {
    xs: Vec<f64>,
    ys: Vec<f64>,
    first: Vec<u32>,
    wide: usize,
    high: usize,
    origin: (f64, f64),
    /// Before they are sorted.
    new: Vec<(u32, f64, f64)>,
}

impl Things {
    /// Nothing yet, for places from `origin` over `size_m`.
    pub fn clear(&mut self, origin: (f64, f64), size_m: (f64, f64)) {
        self.origin = origin;
        self.wide = (size_m.0 / BUCKET_M) as usize + 1;
        self.high = (size_m.1 / BUCKET_M) as usize + 1;
        self.new.clear();
    }

    /// Off the buckets it is taken by the nearest one: a look there finds it.
    pub fn add(&mut self, x: f64, y: f64) {
        let i = column(x - self.origin.0, self.wide);
        let j = column(y - self.origin.1, self.high);
        self.new.push(((j * self.wide + i) as u32, x, y));
    }

    pub fn sort(&mut self) {
        let buckets = self.wide * self.high;
        self.first.clear();
        self.first.resize(buckets + 2, 0);
        for t in &self.new {
            self.first[t.0 as usize + 2] += 1;
        }
        for b in 2..self.first.len() {
            self.first[b] += self.first[b - 1];
        }
        self.xs.clear();
        self.xs.resize(self.new.len(), 0.0);
        self.ys.clear();
        self.ys.resize(self.new.len(), 0.0);
        for &(b, x, y) in &self.new {
            let at = &mut self.first[b as usize + 1];
            (self.xs[*at as usize], self.ys[*at as usize]) = (x, y);
            *at += 1;
        }
    }

    /// Whether the outline touches any of them anywhere on `m` from `at`.
    pub fn meet(&self, shape: &Shape, at: Stand, m: &Motion) -> bool {
        let (hx, hy) = shape.half;
        let (cx, cy) = at.apply(shape.mid);
        let (sin, cos) = (at.sin.abs(), at.cos.abs());
        let grow = m.reach_m + EPS_M;
        let (wx, wy) = (cos * hx + sin * hy + grow, sin * hx + cos * hy + grow);
        let rows =
            column(cy - wy - self.origin.1, self.high)..=column(cy + wy - self.origin.1, self.high);
        let (left, right) = (
            column(cx - wx - self.origin.0, self.wide),
            column(cx + wx - self.origin.0, self.wide),
        );
        // The middle of each thing's way and half its run are linear in where it stands: this is
        // where a search spends its time.
        let [(s0, c0), (s1, c1)] = m.ends;
        let (ms, mc) = ((s0 + s1) / 2.0, (c0 + c1) / 2.0);
        let (rs, rc) = ((s1 - s0) / 2.0, (c1 - c0) / 2.0);
        let off = m.centre_m;
        let shift = m.straight_m / 2.0;
        let half = (hx + m.sagitta_m + EPS_M, hy + m.sagitta_m + EPS_M);
        for j in rows {
            let from = self.first[j * self.wide + left] as usize;
            let to = self.first[j * self.wide + right + 1] as usize;
            let (xs, ys) = (&self.xs[from..to], &self.ys[from..to]);
            let mut near = false;
            for (&x, &y) in xs.iter().zip(ys) {
                let (px, py) = at.seen((x, y));
                let py = py - off;
                let mid = (
                    mc * px + ms * py - shift - shape.mid.0,
                    mc * py - ms * px + off - shape.mid.1,
                );
                let run = (rc * px + rs * py - shift, rc * py - rs * px);
                near |= line_meets(half, mid, run);
            }
            if near
                && (m.sagitta_m == 0.0 && shape.is_box()
                    || xs
                        .iter()
                        .zip(ys)
                        .any(|(&x, &y)| shape.crosses(m, at.seen((x, y)))))
            {
                return true;
            }
        }
        false
    }
}

fn column(m: f64, n: usize) -> usize {
    // A cast saturates, so what lies before the first is in the first.
    ((m / BUCKET_M) as usize).min(n - 1)
}

/// What a base stands on already: it may leave it and go no deeper, by the rule of the guard.
#[derive(Clone, Debug, Default)]
pub(super) struct Held {
    /// The cells round the start, those taken [`LETHAL`].
    round: Grid<u8>,
    pressed: Pressed,
    /// All that is taken round the start, by buckets of so many cells, each row of buckets in one
    /// piece.
    cells: Vec<Cell>,
    first: Vec<u32>,
    wide: usize,
    /// Before they are sorted.
    new: Vec<Cell>,
    /// Of them, those that a step from the pose at hand may bring under the outline.
    near: Vec<Cell>,
    start: (f64, f64),
}

impl Held {
    /// Whether the base at `start` stands on anything. `taken` tells of a cell of `map`, off it
    /// too, whether it is taken and whether it is judged at its centre.
    pub fn read<T: Copy>(
        &mut self,
        map: &Grid<T>,
        fp: &Footprint,
        seen: Option<&Points>,
        start: Pose2,
        taken: impl Fn(isize, isize) -> (bool, bool),
    ) -> bool {
        let res = map.res;
        let r = fp.circumscribed_m();
        let n = ((r + AWAY_M) / res).ceil() as isize + 1;
        let cx = ((start.x_m - map.origin_x) / res).floor() as isize - n;
        let cy = ((start.y_m - map.origin_y) / res).floor() as isize - n;
        let side = 2 * n as usize + 1;
        let round = &mut self.round;
        (round.origin_x, round.origin_y) = (
            map.origin_x + cx as f64 * res,
            map.origin_y + cy as f64 * res,
        );
        (round.res, round.width, round.height) = (res, side, side);
        round.data.clear();
        round.data.resize(side * side, 0);
        self.new.clear();
        self.start = (start.x_m, start.y_m);
        for i in 0..side * side {
            let (is_taken, by_centre) = taken(cx + (i % side) as isize, cy + (i / side) as isize);
            if is_taken {
                round.data[i] = LETHAL;
            }
            if by_centre {
                let (x, y) = round.center(i % side, i / side);
                self.new.push((i, x, y));
            }
        }
        let (x, y, th) = (start.x_m, start.y_m, start.theta_rad);
        let on = |points: &[Cell]| !points.is_empty() && fp.holds_any(points, x, y, th, EPS_M);
        let on_point = seen.is_some_and(|seen| {
            let on_grid = |i: usize| {
                let ix = cx + (i % side) as isize;
                let iy = cy + (i / side) as isize;
                let is_in = |i: isize, n: usize| (0..n as isize).contains(&i);
                (is_in(ix, map.width) && is_in(iy, map.height))
                    .then(|| iy as usize * map.width + ix as usize)
            };
            on(seen.off_grid())
                || (0..side * side)
                    .filter_map(on_grid)
                    .any(|i| on(seen.in_cell(i)))
        });
        if !on_point && !on(&self.new) {
            return false;
        }
        self.pressed = fp.pressed(round, x, y, th);
        self.new.clear();
        let taken = (0..side * side).filter(|&i| round.data[i] == LETHAL);
        self.new.extend(taken.map(|i| {
            let (x, y) = round.center(i % side, i / side);
            (i, x, y)
        }));
        if let Some(seen) = seen {
            let beside = fp.press_points(&mut self.pressed, seen, side * side, (x, y, th));
            self.new.extend(beside);
        }
        self.sort();
        true
    }

    fn sort(&mut self) {
        let round = &self.round;
        self.wide = column(round.width as f64 * round.res, usize::MAX) + 1;
        let wide = self.wide;
        let bucket = |&(_, x, y): &Cell| {
            column(y - round.origin_y, wide) * wide + column(x - round.origin_x, wide)
        };
        self.first.clear();
        self.first.resize(wide * wide + 2, 0);
        for t in &self.new {
            self.first[bucket(t) + 2] += 1;
        }
        for b in 2..self.first.len() {
            self.first[b] += self.first[b - 1];
        }
        self.cells.clear();
        self.cells.resize(self.new.len(), (0, 0.0, 0.0));
        for t in &self.new {
            let at = &mut self.first[bucket(t) + 1];
            self.cells[*at as usize] = *t;
            *at += 1;
        }
    }

    /// Before the moves from `at`: no point of the outline goes farther than `reach_m` in one.
    pub fn come_to(&mut self, shape: &Shape, at: Stand, reach_m: f64) {
        self.near.clear();
        let (cx, cy) = at.apply(shape.mid);
        let (hx, hy) = (shape.half.0 + reach_m, shape.half.1 + reach_m);
        let (sin, cos) = (at.sin.abs(), at.cos.abs());
        let (wx, wy) = (cos * hx + sin * hy, sin * hx + cos * hy);
        let (left, low) = (self.round.origin_x, self.round.origin_y);
        let wide = self.wide;
        let (from, to) = (column(cx - wx - left, wide), column(cx + wx - left, wide));
        for j in column(cy - wy - low, wide)..=column(cy + wy - low, wide) {
            let row = self.first[j * wide + from] as usize..self.first[j * wide + to + 1] as usize;
            self.near.extend(self.cells[row].iter().filter(|c| {
                let (x, y) = at.seen((c.1, c.2));
                (x - shape.mid.0).abs() <= hx && (y - shape.mid.1).abs() <= hy
            }));
        }
    }

    /// Whether the base stands on any of it at `at`, a step or less from where it came to.
    pub fn holds(&self, fp: &Footprint, at: Pose2) -> bool {
        fp.holds_any(&self.near, at.x_m, at.y_m, at.theta_rad, EPS_M)
    }

    /// Whether the outline at `at`, so near too, is on nothing but what it left no deeper.
    pub fn keeps_off(&self, fp: &Footprint, at: Pose2) -> bool {
        (at.x_m - self.start.0).hypot(at.y_m - self.start.1) <= AWAY_M
            && fp.keeps_off_among(&self.pressed, &self.near, at.x_m, at.y_m, at.theta_rad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::footprint::TEST_HULL;
    use crate::planner::Leg;
    use crate::planner::curve::moves::motion;
    use crate::sim::Noise;

    /// Random legs past random things: a leg is called clear where 2000 looks along it find
    /// nothing, and never where one does. A thing within 0.04 mm may go either way: the looks at a
    /// curve are up to 0.05 mm apart.
    #[test]
    fn a_leg_is_clear_where_every_look_along_it_is() {
        let boxed = Footprint::Rect {
            x_min_m: -0.5,
            x_max_m: 0.2,
            y_min_m: -0.3,
            y_max_m: 0.25,
        };
        let mut noise = Noise::new(5);
        let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * noise.uniform();
        let mut things = Things::default();
        let (mut met, mut clear, mut between) = (0, 0, 0);
        for fp in [boxed, Footprint::Circle { radius_m: 0.3 }, TEST_HULL] {
            let shape = Shape::new(&fp);
            for k in 0..3000 {
                let from = Pose2::from([draw(1.5, 2.5), draw(1.5, 2.5), draw(-3.0, 3.0)]);
                let sign = if draw(-1.0, 1.0) < 0.0 { -1.0 } else { 1.0 };
                let leg = match k % 4 {
                    0 => Leg::ahead(from, draw(0.0, 0.8), 0.0),
                    1 => Leg::ahead(from, draw(0.0, 0.15), 1.45 * sign),
                    2 => Leg::back(from, draw(0.0, 0.15), 1.45 * sign),
                    _ => Leg::turn(from, draw(0.0, 0.2) * sign),
                };
                let at = if k % 8 < 4 {
                    (draw(1.0, 3.0), draw(1.0, 3.0))
                } else {
                    // Where a corner is halfway: a look at both ends alone may miss it.
                    let (q, (mid, half)) = (leg.at(0.5), (shape.mid, shape.half));
                    let (x, y) = match shape.cuts {
                        Some(c) => c.corners[draw(0.0, 5.99) as usize],
                        None => (mid.0 + half.0 * draw(-1.0, 1.0).signum(), mid.1 + half.1),
                    };
                    let y = y * draw(-1.0, 1.0).signum();
                    let (x, y) = (x + draw(-0.005, 0.005), y + draw(-0.005, 0.005));
                    let (sin, cos) = q.theta_rad.sin_cos();
                    (q.x_m + cos * x - sin * y, q.y_m + sin * x + cos * y)
                };
                things.clear((0.0, 0.0), (4.0, 4.0));
                things.add(at.0, at.1);
                things.sort();
                let said = things.meet(&shape, Stand::new(leg.from), &motion(&leg, &fp));
                // A turn is swept past both its ends.
                let past = if k % 4 == 3 {
                    crate::guard::TRIM_MARGIN_RAD / leg.length.abs()
                } else {
                    0.0
                };
                let cell = [(0, at.0, at.1)];
                let holds = |share: f64, grow: f64| {
                    let q = leg.at(share);
                    fp.holds_any(&cell, q.x_m, q.y_m, q.theta_rad, grow)
                };
                let looks = (0..=2000).map(|i| -past + (1.0 + 2.0 * past) * f64::from(i) / 2000.0);
                let hit = looks.clone().any(|s| holds(s, 0.0));
                assert!(said || !hit, "{fp:?} {leg:?} on {at:?}");
                if said && !hit {
                    assert!(
                        looks.clone().any(|s| holds(s, 4e-5)),
                        "{fp:?} {leg:?} by {at:?}"
                    );
                }
                met += usize::from(hit);
                clear += usize::from(!said);
                between += usize::from(hit && !holds(-past, 0.0) && !holds(1.0 + past, 0.0));
            }
        }
        assert!(met > 500 && clear > 500, "{met} met, {clear} clear");
        assert!(between > 100, "{between} seen at neither end");
    }

    /// A base on a speckled floor, some of it by points: near where it came to, what it is told
    /// from the few things there is what all of them tell.
    #[test]
    fn what_is_near_tells_the_same_as_all() {
        let fp = Footprint::Rect {
            x_min_m: -0.5,
            x_max_m: 0.2,
            y_min_m: -0.3,
            y_max_m: 0.25,
        };
        let shape = Shape::new(&fp);
        let reach_m = 0.12;
        let mut noise = Noise::new(7);
        let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * noise.uniform();
        let mut held = Held::default();
        let (mut off, mut on, mut free) = (0, 0, 0);
        for k in 0..200 {
            let mut map = Grid::new(0.0, 0.0, 0.05, 80, 80, 0u8);
            // Few or many; a wall as well, for a slide along it.
            let share = [0.0, 0.003, 0.2][k % 3];
            for c in &mut map.data {
                *c = if draw(0.0, 1.0) < share { LETHAL } else { 0 };
            }
            let start = Pose2::from([draw(1.5, 2.5), draw(1.5, 2.5), draw(-3.0, 3.0)]);
            let stand = Stand::new(start);
            let wall = (0..60).map(|i| stand.apply((-1.5 + 0.05 * f64::from(i), -0.29)));
            let seen = Points::new(&map, wall.filter(|_| k % 2 == 0));
            let taken = |x: isize, y: isize| {
                let is_in = |i: isize| (0..80).contains(&i);
                let is_taken = is_in(x) && is_in(y) && map.at(x as usize, y as usize) == LETHAL;
                (is_taken, is_taken)
            };
            if !held.read(&map, &fp, Some(&seen), start, taken) {
                continue;
            }
            for _ in 0..200 {
                let far = [0.0, 1.0][draw(0.0, 1.99) as usize];
                let turn = if far > 0.5 { draw(-3.0, 3.0) } else { 0.0 };
                let (dx, dy) = (draw(-far, far), draw(-far, far));
                let at = [start.x_m + dx, start.y_m + dy, start.theta_rad + turn];
                held.come_to(&shape, Stand::new(Pose2::from(at)), reach_m);
                let bend = [0.0, 1.45, -1.45][draw(0.0, 2.99) as usize];
                let drive = [Leg::ahead, Leg::back][draw(0.0, 1.99) as usize];
                let to = drive(Pose2::from(at), draw(0.0, 0.06), bend).to();
                let (x, y, th) = (to.x_m, to.y_m, to.theta_rad);
                let holds = fp.holds_any(&held.cells, x, y, th, EPS_M);
                let keeps_off = fp.keeps_off_among(&held.pressed, &held.cells, x, y, th);
                assert_eq!(held.holds(&fp, to), holds, "{to:?}");
                let is_far = (x - start.x_m).hypot(y - start.y_m) > AWAY_M;
                assert_eq!(held.keeps_off(&fp, to), keeps_off && !is_far, "{to:?}");
                off += usize::from(!keeps_off);
                on += usize::from(holds && keeps_off);
                free += usize::from(!holds);
            }
        }
        assert!(off > 100 && on > 100 && free > 100, "{off} {on} {free}");
    }
}
