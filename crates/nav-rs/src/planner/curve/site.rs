//! The map as a search reads it: what the outline may not touch, what the centre may not stand
//! on, what a place costs and how far it is to the goal.

use std::f64::consts::PI;
use std::ops::Range;

use crate::costmap::{INSCRIBED, LETHAL, MAX_NON_INSCRIBED, NO_INFORMATION, centre_blocked};
use crate::footprint::{Footprint, SWEEP_STEP_CELLS};
use crate::guard::TRIM_MARGIN_RAD;
use crate::planner::{Gear, Leg, PlanError};
use crate::{Grid, Pose2, wrap_pi};

use super::field::{DISCS, Field};
use super::moves::{BACK, BEND, Headings, LEFT, LOOKS, MOVES, Move, STEP_M, leg_time_s, motion};
use super::things::{Held, Motion, Shape, Stand, Things};
use super::{CurveFloor, CurveGoal, CurveParams, PLACE_M};

/// The base stands since the start on what it may not touch...
const ON_FLOOR: u8 = 1;
/// ...on that or where it may not go back...
const ON_BACK: u8 = 2;
/// ...with its centre in the ring round an obstacle.
const ON_RING: u8 = 4;
/// From here a leg is not judged as from anywhere else.
pub(super) const LEAVES: u8 = ON_FLOOR | ON_RING;

/// Each of these rings round the outline with something in it makes a way as much dearer as the
/// dearest cost does. The cost grid is nearly flat inside a door, and off by up to a cell: by it
/// alone a way through one may hug the frame.
const RINGS: usize = 3;
/// How wide each is, m.
const RING_M: f64 = 0.02;

#[derive(Clone, Debug)]
pub(super) struct Site {
    pub shape: Shape,
    /// The outline with the rings round it, the widest first, and that one's footprint.
    rings: [Shape; RINGS],
    wide: Footprint,
    pub moves: [Move; MOVES],
    pub headings: Headings,
    /// What no part of the outline may touch, and going back.
    pub floor: Things,
    back: Things,
    on_floor: Held,
    on_back: Held,
    /// No point of the outline goes farther in a move, m.
    reach_m: f64,
    fp: Footprint,
    cost: Grid<u8>,
    /// Of the grid for going back, by the cells of `cost`. Empty: never back.
    back_cost: Vec<u8>,
    /// Occupied or not seen, and judged at its centre: no points stand for it.
    solid: Vec<bool>,
    /// What is met first, by the cells of `cost` and one more on every side: solid, or off the grid, with floor beside it.
    edge: Vec<bool>,
    back_edge: Vec<bool>,
    near_weight: f64,
    to_goal: Field,
    goal: (f64, f64),
    /// Which of the [`DISCS`] the way left is for, `None` where none gets there.
    disc: Option<usize>,
    /// How far from the goal that way ends, m, where the goal is shut in.
    short_m: f64,
}

/// A leg turns by no more than this in a piece that is looked at as one.
const PIECE_RAD: f64 = 0.2;

/// The cell `(ix, iy)` if it is on a grid `w` by `h`.
fn on_grid(ix: isize, iy: isize, w: usize, h: usize) -> Option<usize> {
    (ix >= 0 && iy >= 0 && ix < w as isize && iy < h as isize)
        .then(|| iy as usize * w + ix as usize)
}

/// Marks the cells that are not free and have a free one beside them, on a grid one cell larger on every side.
fn edges(out: &mut Vec<bool>, (w, h): (usize, usize), is_free: impl Fn(usize) -> bool) {
    let wide = w + 2;
    out.clear();
    out.resize(wide * (h + 2), false);
    for iy in 0..h {
        for ix in (0..w).filter(|ix| is_free(iy * w + ix)) {
            for row in iy..iy + 3 {
                out[row * wide + ix..][..3].fill(true);
            }
        }
    }
    for iy in 0..h {
        for ix in (0..w).filter(|ix| is_free(iy * w + ix)) {
            out[(iy + 1) * wide + ix + 1] = false;
        }
    }
}

/// How much longer driving over cost `c` takes.
fn rate(near_weight: f64, c: u8) -> f64 {
    let c = c.min(MAX_NON_INSCRIBED);
    1.0 + near_weight * f64::from(c) / f64::from(MAX_NON_INSCRIBED)
}

/// As far apart as those of the search.
fn steps(leg: &Leg) -> f64 {
    match leg.gear {
        Gear::Turn => 1.0,
        _ => (leg.length / STEP_M).ceil().max(1.0),
    }
}

impl Site {
    pub fn new(p: &CurveParams) -> Self {
        let moves = Move::all(p);
        Self {
            shape: Shape::new(&p.footprint),
            rings: std::array::from_fn(|k| {
                Shape::new(&p.footprint.grown(RING_M * (RINGS - k) as f64))
            }),
            wide: p.footprint.grown(RING_M * RINGS as f64),
            // Rounding room, that of the outline's too.
            reach_m: moves.iter().fold(0.0, |far, m| m.motion.reach_m.max(far)) + 1e-6,
            moves,
            headings: Headings::default(),
            floor: Things::default(),
            back: Things::default(),
            on_floor: Held::default(),
            on_back: Held::default(),
            fp: p.footprint,
            cost: Grid::default(),
            back_cost: Vec::new(),
            solid: Vec::new(),
            edge: Vec::new(),
            back_edge: Vec::new(),
            near_weight: p.near_weight,
            to_goal: Field::default(),
            goal: (0.0, 0.0),
            disc: None,
            short_m: 0.0,
        }
    }

    /// Take the map, and say what the base at `start` stands on.
    pub fn read(
        &mut self,
        from: &CurveFloor,
        start: Pose2,
        goal: &CurveGoal,
        p: &CurveParams,
    ) -> u8 {
        let mut data = std::mem::take(&mut self.cost.data);
        data.clear();
        data.extend_from_slice(&from.cost.data);
        self.cost = Grid { data, ..*from.cost };
        let (map, points) = (&self.cost, from.points);
        let (w, h) = (map.width, map.height);
        self.back_cost.clear();
        if let Some(back) = from.back {
            self.back_cost.extend_from_slice(&back.data);
        }
        // The guard's rule: a cell with a point in it is judged at its points.
        let has_point = |i: usize| points.is_some_and(|p| !p.in_cell(i).is_empty());
        self.solid.clear();
        self.solid.extend(
            map.data
                .iter()
                .enumerate()
                .map(|(i, &c)| c == NO_INFORMATION || c == LETHAL && !has_point(i)),
        );
        self.headings
            .read(start.theta_rad, goal.yaw.unwrap_or(start.theta_rad));

        // One row more on every side, for the floor off the grid.
        let origin = (map.origin_x - map.res, map.origin_y - map.res);
        let size_m = ((w + 2) as f64 * map.res, (h + 2) as f64 * map.res);
        self.floor.clear(origin, size_m);
        self.back.clear(origin, size_m);
        let weight = self.near_weight;
        self.to_goal.clear(map, |c| rate(weight, c));
        let backs = from.back.is_some();
        // The way for a disc is looked for on cells, which are off by up to one.
        let disc_m = self.shape.half_width_m() - map.res;
        let (solid, back_cost) = (&self.solid, &self.back_cost);
        let back_solid = |i: usize| solid[i] || centre_blocked(back_cost[i]);
        edges(&mut self.edge, (w, h), |i| !solid[i]);
        if backs {
            edges(&mut self.back_edge, (w, h), |i| !back_solid(i));
        }
        let mut stamped = (f64::INFINITY, 0.0);
        for iy in -1..=h as isize {
            for ix in -1..=w as isize {
                let i = on_grid(ix, iy, w, h);
                let (x, y) = (
                    map.origin_x + (ix as f64 + 0.5) * map.res,
                    map.origin_y + (iy as f64 + 0.5) * map.res,
                );
                let k = (iy + 1) as usize * (w + 2) + (ix + 1) as usize;
                if self.edge[k] {
                    self.floor.add(x, y);
                    if i.is_some_and(|i| map.data[i] == LETHAL) {
                        self.to_goal.stamp(map, (x, y), disc_m);
                    }
                }
                if backs && self.back_edge[k] {
                    self.back.add(x, y);
                }
                let Some(i) = i else { continue };
                if map.data[i] == LETHAL {
                    self.to_goal.take(i);
                }
                for &(_, x, y) in points.map_or(&[][..], |p| p.in_cell(i)) {
                    self.floor.add(x, y);
                    // Cells are all the way for a disc knows, so a few of a cell's points do.
                    if (x - stamped.0).abs().max((y - stamped.1).abs()) > map.res / 2.0 {
                        self.to_goal.stamp(map, (x, y), disc_m);
                        stamped = (x, y);
                    }
                    if backs {
                        self.back.add(x, y);
                    }
                }
            }
        }
        for &(_, x, y) in points.map_or(&[][..], |p| p.off_grid()) {
            self.floor.add(x, y);
            if backs {
                self.back.add(x, y);
            }
        }
        self.floor.sort();
        self.back.sort();

        self.goal = goal.at;
        let round_m = p.footprint.circumscribed_m();
        let here = map.cell_of(start.x_m, start.y_m);
        let widest = |field: &mut Field, mut discs: Range<usize>, to, within_m| {
            discs.find(|&disc| {
                field.spread(map, to, within_m, round_m, disc);
                here.is_some_and(|(x, y)| field.leads(y * w + x, w))
            })
        };
        let field = &mut self.to_goal;
        (self.disc, self.short_m) = (widest(field, 0..1, goal.at, goal.within_m), 0.0);
        if self.disc.is_none() {
            // Each of these takes as long as the map is large. Whether a point gets there from here says it for
            // all the discs; where not, the goal is shut in, and it goes to the floor nearest to it.
            field.spread(map, (start.x_m, start.y_m), 0.0, round_m, DISCS - 1);
            if field.has_reached(map, goal.at, goal.within_m) {
                self.disc = widest(field, 1..DISCS, goal.at, goal.within_m);
            } else if let Some((to, short_m)) = field.nearest(map, goal.at) {
                (self.disc, self.short_m) = (widest(field, 0..DISCS, to, 0.0), short_m);
            }
        }

        // A cell with a point in it counts as taken once the base stands on something.
        let on_floor = self
            .on_floor
            .read(map, &p.footprint, points, start, |x, y| {
                on_grid(x, y, w, h).map_or((true, true), |i| {
                    (centre_blocked(map.data[i]) || has_point(i), solid[i])
                })
            });
        let on_back = backs
            && self.on_back.read(map, &p.footprint, points, start, |x, y| {
                on_grid(x, y, w, h).map_or((true, true), |i| {
                    let is_taken = centre_blocked(map.data[i]) || centre_blocked(back_cost[i]);
                    (is_taken || has_point(i), back_solid(i))
                })
            });
        let mut on = if on_floor { ON_FLOOR } else { 0 };
        if on_back {
            on |= ON_BACK;
        }
        if here.is_some_and(|(x, y)| map.at(x, y) >= INSCRIBED) {
            on |= ON_RING;
        }
        on
    }

    /// The gear of move `by` and its curvature.
    pub fn kind(&self, by: usize) -> (Gear, f64) {
        match self.moves.get(by) {
            Some(m) => m.kind(),
            None => (Gear::Turn, 0.0),
        }
    }

    pub fn goes_back(&self) -> bool {
        !self.back_cost.is_empty()
    }

    /// The way left, by the cells of the map read last, and which of the [`DISCS`] it is for.
    pub fn measure(&self) -> (&Grid<u8>, &Field, Option<usize>) {
        (&self.cost, &self.to_goal, self.disc)
    }

    pub fn by_way(&self) -> bool {
        self.disc == Some(0) && self.short_m == 0.0
    }

    /// Why a search that found no way has none.
    pub fn why(&self) -> PlanError {
        match self.cost.at_xy(self.goal.0, self.goal.1) {
            None => PlanError::GoalOffGrid,
            Some(LETHAL) => PlanError::GoalInLethal,
            Some(_) => PlanError::NoPath,
        }
    }

    /// The place in the table of states.
    pub fn key(&self, x: f64, y: f64, bin: usize) -> u64 {
        let i = ((x - self.cost.origin_x) / PLACE_M) as u64;
        let j = ((y - self.cost.origin_y) / PLACE_M) as u64;
        i << 36 | j << 8 | bin as u64
    }

    fn cell(&self, x: f64, y: f64) -> Option<usize> {
        let (ix, iy) = self.cost.cell_of(x, y)?;
        Some(iy * self.cost.width + ix)
    }

    /// What is left to the goal, m: the way, or the straight line where the start stands on no floor.
    pub fn left_m(&self, x: f64, y: f64) -> Option<f64> {
        if self.disc.is_some() {
            Some(self.to_goal.left_m(self.cell(x, y)?)? + self.short_m)
        } else {
            Some((x - self.goal.0).hypot(y - self.goal.1))
        }
    }

    /// The least time from here at heading `yaw`: along the way left, and what the base has to turn
    /// onto it first, unless it goes back along it.
    pub fn rest_s(&mut self, x: f64, y: f64, yaw: f64, left_m: f64, p: &CurveParams) -> f64 {
        let way = self.cell(x, y).filter(|_| self.disc.is_some());
        let ahead_s = way.map_or(left_m, |i| self.to_goal.dear_m(i)) / p.limits.v_max;
        let bearing = match way {
            Some(i) => self.to_goal.bearing(i, self.cost.width),
            None => Some((self.goal.1 - y).atan2(self.goal.0 - x)),
        };
        let Some(off) = bearing.map(|b| wrap_pi(b - yaw).abs()) else {
            return ahead_s;
        };
        let turn_s = off / p.limits.w_max;
        let back_s = if self.goes_back() {
            let turn_s = (PI - off) / p.limits.w_max;
            turn_s + left_m * (1.0 / p.back_m_s - 1.0 / p.limits.v_max).max(0.0)
        } else {
            f64::INFINITY
        };
        ahead_s + turn_s.min(back_s)
    }

    /// How much longer a step to here takes for what is near, by the dearer of the turn centre and
    /// the middle of the outline.
    pub fn near(&self, x: f64, y: f64, (sin, cos): (f64, f64)) -> f64 {
        let mid = Stand { x, y, sin, cos }.apply(self.shape.mid);
        let cost = |(x, y): (f64, f64)| {
            self.cell(x, y)
                .map_or(MAX_NON_INSCRIBED, |i| self.cost.data[i])
        };
        let c = cost((x, y)).max(cost(mid));
        rate(self.near_weight, c)
    }

    /// What the centre stands on, the grid for going back too on the way back.
    fn under(&self, x: f64, y: f64, is_back: bool) -> u8 {
        let Some(i) = self.cell(x, y) else {
            return NO_INFORMATION;
        };
        let back = if is_back { self.back_cost[i] } else { 0 };
        self.cost.data[i].max(back)
    }

    /// Before the moves from `at`, for a base that stands on something there.
    pub fn come_to(&mut self, at: Stand, on: u8) {
        for (bit, held) in [(ON_FLOOR, &mut self.on_floor), (ON_BACK, &mut self.on_back)] {
            if on & bit != 0 {
                held.come_to(&self.shape, at, self.reach_m);
            }
        }
    }

    /// Whether a base that stands `on` what it does may turn by `by`. A round one always may: it
    /// sweeps nothing new. The others may not with anything under them, as by the guard's rule, and
    /// here floor nobody has seen counts too.
    pub fn turns(&self, stand: Stand, on: u8, by: f64) -> bool {
        self.fp.is_circle()
            || on & ON_FLOOR == 0
                && !self.floor.meet(
                    &self.shape,
                    stand,
                    &Motion::turn(&self.fp, by, TRIM_MARGIN_RAD),
                )
    }

    /// Where move `m` leads from `at`, and what the base stands on there: `None` where it is not
    /// clear.
    pub fn step(&self, at: Pose2, stand: Stand, on: u8, m: usize) -> Option<(f64, f64, u8)> {
        let mv = &self.moves[m];
        let is_back = (BACK..LEFT).contains(&m);
        let is_turn = m >= LEFT;
        if is_turn && self.fp.is_circle() {
            return Some((at.x_m, at.y_m, on));
        }
        let (things, held, bit) = if is_back {
            (&self.back, &self.on_back, ON_BACK)
        } else {
            (&self.floor, &self.on_floor, ON_FLOOR)
        };
        let (x, y) = if is_turn {
            (at.x_m, at.y_m)
        } else {
            for look in &mv.looks {
                let (x, y) = stand.apply(*look);
                let c = self.under(x, y, is_back);
                if c >= INSCRIBED && (on & (bit | ON_RING) == 0 || centre_blocked(c)) {
                    return None;
                }
            }
            stand.apply(mv.looks[LOOKS - 1])
        };
        if on & bit == 0 {
            if things.meet(&self.shape, stand, &mv.motion) {
                return None;
            }
            if on == 0 {
                return Some((x, y, 0));
            }
        } else if is_turn {
            return None;
        }
        let leg = mv.leg(at);
        if on & bit != 0 {
            // As often as the guard looks, and by its rule.
            let far = 1.0 + BEND * self.fp.circumscribed_m();
            let n = (STEP_M * far / (SWEEP_STEP_CELLS * self.cost.res)).ceil();
            let ok = |k: usize| held.keeps_off(&self.fp, leg.at(k as f64 / n));
            // It is mostly the end of a move that is too deep.
            if !(1..=n as usize).rev().all(ok) {
                return None;
            }
        }
        let to = leg.to();
        let mut now = 0;
        if on & ON_FLOOR != 0 && self.on_floor.holds(&self.fp, to) {
            now |= ON_FLOOR;
        }
        // Driven on over more floor that it may not go back on, it is held to the rule for all.
        let held = &self.on_back;
        if on & ON_BACK != 0
            && held.holds(&self.fp, to)
            && (is_back || held.keeps_off(&self.fp, to))
        {
            now |= ON_BACK;
        }
        if on & (ON_FLOOR | ON_RING) != 0 && self.under(x, y, false) >= INSCRIBED {
            now |= ON_RING;
        }
        Some((x, y, now))
    }

    /// The time that `leg` takes by the cost of what is near it, or `None` where it is over `most_s`.
    pub fn time_s(&self, leg: &Leg, p: &CurveParams, most_s: f64) -> Option<f64> {
        let whole_s = leg_time_s(leg, p);
        if whole_s > most_s {
            return None;
        }
        let n = steps(leg);
        let mut time_s = 0.0;
        for k in 1..=n as usize {
            let at = Stand::new(leg.at(k as f64 / n));
            time_s += whole_s / n * self.near(at.x, at.y, (at.sin, at.cos));
            if time_s > most_s {
                return None;
            }
        }
        Some(time_s)
    }

    /// How much longer it takes for the rings round the outline, `None` too where that is over
    /// `most_s`. Most of the work is here, so ask it last, for a leg that is clear. Not for the
    /// search: what is left to the goal knows nothing of the rings, so it would look at all of a
    /// room before it goes into a tight door.
    pub fn beside_s(&self, leg: &Leg, p: &CurveParams, most_s: f64) -> Option<f64> {
        let still = Motion::straight(0.0);
        let mut time_s = 0.0;
        for piece in self.pieces(leg) {
            let from = Stand::new(piece.from);
            // In the open one look does for all of it.
            if piece.gear != Gear::Turn
                && !self
                    .floor
                    .meet(&self.rings[0], from, &motion(&piece, &self.wide))
            {
                continue;
            }
            let n = steps(&piece);
            let step_s = self.near_weight * leg_time_s(&piece, p) / n;
            for k in 1..=n as usize {
                let at = Stand::new(piece.at(k as f64 / n));
                let taken = |ring: &&Shape| self.floor.meet(ring, at, &still);
                time_s += step_s * self.rings.iter().take_while(taken).count() as f64;
                if time_s > most_s {
                    return None;
                }
            }
        }
        Some(time_s)
    }

    /// Such that one look does for each: as long as the base, or a few steps' turn.
    fn pieces(&self, leg: &Leg) -> impl Iterator<Item = Leg> {
        let leg = *leg;
        let turned = leg.turned().abs() / PIECE_RAD;
        let n = turned
            .max(leg.metres() / self.shape.length_m())
            .ceil()
            .max(1.0);
        (0..n as usize).map(move |k| Leg {
            from: leg.at(k as f64 / n),
            length: leg.length / n,
            ..leg
        })
    }

    /// Whether the outline touches nothing anywhere on `leg`: a straight one is looked at in
    /// pieces as long as the base, the others in pieces of a few steps' turn.
    pub fn is_clear(&self, leg: &Leg) -> bool {
        let is_back = leg.gear == Gear::Back;
        let things = if is_back { &self.back } else { &self.floor };
        if leg.gear != Gear::Turn {
            let n = steps(leg) as usize * LOOKS;
            let stands = |k: usize| {
                let at = leg.at(k as f64 / n as f64);
                self.under(at.x_m, at.y_m, is_back) < INSCRIBED
            };
            if !(1..=n).all(stands) {
                return false;
            }
        }
        self.pieces(leg).all(|piece| {
            !things.meet(
                &self.shape,
                Stand::new(piece.from),
                &motion(&piece, &self.fp),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::footprint::REFERENCE_BOX;

    /// The map is read in one go, however large it is, so it is not gone over for each of the discs.
    #[test]
    fn a_goal_that_is_shut_in_takes_few_looks_over_the_map() {
        let p = CurveParams {
            footprint: REFERENCE_BOX,
            ..CurveParams::default()
        };
        let looks = |walls: &[usize]| {
            let mut map = Grid::new(0.0, 0.0, 0.05, 120, 120, 0u8);
            for &x in walls {
                for y in 0..120 {
                    map.data[y * 120 + x] = LETHAL;
                }
            }
            let mut site = Site::new(&p);
            let start = Pose2 {
                x_m: 1.0,
                y_m: 3.0,
                theta_rad: 0.0,
            };
            let goal = CurveGoal::place((5.0, 3.0), 0.1);
            site.read(&CurveFloor::new(&map), start, &goal, &p);
            let left_m = site.left_m(1.0, 3.0).unwrap();
            assert!((left_m - 4.0).abs() < 0.2, "{left_m} m");
            site.to_goal.spreads
        };
        assert_eq!(looks(&[]), 1);
        assert_eq!(looks(&[60, 61]), 3);
    }

    /// The same as looking at every cell and all round it.
    #[test]
    fn an_edge_is_solid_or_off_the_grid_and_has_floor_beside_it() {
        let (w, h) = (9, 7);
        let mut seed = 7u32;
        let solid: Vec<bool> = (0..w * h)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                !(seed >> 16).is_multiple_of(5)
            })
            .collect();
        let mut got = Vec::new();
        edges(&mut got, (w, h), |i| !solid[i]);
        for iy in -1..=h as isize {
            for ix in -1..=w as isize {
                let beside = (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (ix + dx, iy + dy)));
                let floor = |(x, y)| on_grid(x, y, w, h).is_some_and(|j| !solid[j]);
                let want =
                    on_grid(ix, iy, w, h).is_none_or(|i| solid[i]) && beside.into_iter().any(floor);
                assert_eq!(
                    got[(iy + 1) as usize * (w + 2) + (ix + 1) as usize],
                    want,
                    "{ix},{iy}"
                );
            }
        }
        assert!(got.contains(&true) && got.contains(&false));
    }
}
