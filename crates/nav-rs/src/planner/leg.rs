//! A way as legs: driven straight or on an arc, forwards or back, or turned on the spot. Points
//! alone cannot say which way round the base faces, nor where it goes back.

use std::f64::consts::PI;

use crate::costmap::{LETHAL, centre_blocked};
use crate::footprint::{
    Cell, Footprint, Points, Pressed, SWEEP_STEP_CELLS, lethal_in, obstacles_in,
};
use crate::guard::{arc_held, pressed_among, spare, turn_clear};
use crate::{Grid, Pose2, wrap_pi};

use super::check::box_hits;
use super::{LEG_YAW_TOL_RAD, both_ways, clear};

/// Shorter than this, m or rad, a leg is none.
const NONE: f64 = 1e-9;

/// The radii [`round_corners`] tries at a corner, m, the largest first.
const ROUND_M: [f64; 3] = [0.6, 0.4, 0.25];

/// What the base does along a leg.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Gear {
    Ahead,
    Back,
    /// On the spot.
    Turn,
}

/// One leg of a way: from a pose, `length` along a constant curvature.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Leg {
    pub from: Pose2,
    pub gear: Gear,
    /// Metres driven, never negative; for a [`Gear::Turn`] radians, positive to the left.
    pub length: f64,
    /// Turned per metre of the base's own forward axis, 1/m, positive where the centre of the
    /// arc is to the left: going back along an arc keeps its sign. 0 for a straight leg and a turn.
    pub curvature: f64,
}

impl Leg {
    pub fn ahead(from: Pose2, metres: f64, curvature: f64) -> Self {
        Self {
            from,
            gear: Gear::Ahead,
            length: metres,
            curvature,
        }
    }

    pub fn back(from: Pose2, metres: f64, curvature: f64) -> Self {
        Self {
            from,
            gear: Gear::Back,
            length: metres,
            curvature,
        }
    }

    pub fn turn(from: Pose2, radians: f64) -> Self {
        Self {
            from,
            gear: Gear::Turn,
            length: radians,
            curvature: 0.0,
        }
    }

    /// Metres driven: none for a turn.
    pub fn metres(&self) -> f64 {
        match self.gear {
            Gear::Turn => 0.0,
            _ => self.length,
        }
    }

    /// Turned over the whole leg, signed, rad.
    pub fn turned(&self) -> f64 {
        match self.gear {
            Gear::Turn => self.length,
            Gear::Ahead => self.length * self.curvature,
            Gear::Back => -self.length * self.curvature,
        }
    }

    /// Whether there are poses along it to judge.
    fn is_drivable(&self) -> bool {
        let Pose2 {
            x_m,
            y_m,
            theta_rad,
        } = self.from;
        let all = [x_m, y_m, theta_rad, self.length, self.curvature];
        all.into_iter().all(f64::is_finite) && self.metres() >= 0.0
    }

    /// The pose at a `share` of the leg, 0 at its start and 1 at its end.
    pub fn at(&self, share: f64) -> Pose2 {
        let along = match self.gear {
            Gear::Turn => {
                return Pose2 {
                    theta_rad: wrap_pi(self.from.theta_rad + share * self.length),
                    ..self.from
                };
            }
            Gear::Ahead => share * self.length,
            Gear::Back => -share * self.length,
        };
        let bend = along * self.curvature;
        // The chord, which is exact on an arc and has no 0 / 0 on a straight leg.
        let half = 0.5 * bend;
        let chord = if half.abs() < 1e-6 {
            along
        } else {
            along * half.sin() / half
        };
        let (sin, cos) = (self.from.theta_rad + half).sin_cos();
        Pose2 {
            x_m: self.from.x_m + chord * cos,
            y_m: self.from.y_m + chord * sin,
            theta_rad: wrap_pi(self.from.theta_rad + bend),
        }
    }

    pub fn to(&self) -> Pose2 {
        self.at(1.0)
    }

    /// 1 for a leg driven forwards, -1 for one driven back, 0 for a turn.
    pub(crate) fn way(&self) -> f64 {
        match self.gear {
            Gear::Turn => 0.0,
            Gear::Ahead => 1.0,
            Gear::Back => -1.0,
        }
    }

    /// The foot of `(x, y)` on a driven leg, carried on past both its ends: the metres driven to
    /// there, and how far the point is to the left of the base's own forward axis. An arc comes
    /// round to the same place again: the foot is the one nearest to `near_m` driven.
    pub(crate) fn foot(&self, (x, y): (f64, f64), near_m: f64) -> (f64, f64) {
        let (s, c) = self.from.theta_rad.sin_cos();
        let (dx, dy) = (x - self.from.x_m, y - self.from.y_m);
        let (ahead, left) = (c * dx + s * dy, -s * dx + c * dy);
        let k = self.curvature;
        if k.abs() < 1e-6 {
            return (self.way() * ahead, left);
        }
        // From the arc's centre, in radii.
        let (u, v) = (k * ahead, 1.0 - k * left);
        let near = self.way() * near_m * k;
        let bend = near + wrap_pi(u.atan2(v) - near);
        (self.way() * bend / k, (1.0 - u.hypot(v)) / k)
    }

    /// The leg from `gone_m` driven on, all of it when that is negative.
    pub(crate) fn rest(&self, gone_m: f64) -> Self {
        let gone = gone_m.clamp(0.0, self.length.max(0.0));
        if gone == 0.0 {
            return *self;
        }
        Self {
            from: self.at(gone / self.length),
            length: self.length - gone,
            ..*self
        }
    }

    /// The shares of the leg at which the outline is looked at: no point of it moves more than a
    /// quarter cell of `res` between two of them, the guard's own spacing.
    pub(crate) fn shares(&self, fp: &Footprint, res: f64) -> impl Iterator<Item = f64> + use<> {
        let moves = self.metres() * (1.0 + self.curvature.abs() * fp.circumscribed_m());
        let n = (moves / (SWEEP_STEP_CELLS * res)).ceil().max(1.0) as usize;
        (0..=n).map(move |k| k as f64 / n as f64)
    }
}

/// The legs of a path of stops: at each vertex a turn on the spot onto the next one, then straight
/// ahead, and last a turn onto `goal_yaw`, none when that is NaN. Points that repeat make no leg.
pub fn legs_of(path: &[(f64, f64)], start_yaw: f64, goal_yaw: f64) -> Vec<Leg> {
    let Some(&(x_m, y_m)) = path.first() else {
        return Vec::new();
    };
    let mut at = Pose2 {
        x_m,
        y_m,
        theta_rad: start_yaw,
    };
    let mut legs = Vec::with_capacity(2 * path.len());
    let turn_onto = |at: &mut Pose2, yaw: f64, legs: &mut Vec<Leg>| {
        let by = wrap_pi(yaw - at.theta_rad);
        if by.abs() > NONE {
            legs.push(Leg::turn(*at, by));
        }
        at.theta_rad = yaw;
    };
    for &(x, y) in &path[1..] {
        let (dx, dy) = (x - at.x_m, y - at.y_m);
        let metres = dx.hypot(dy);
        if metres <= NONE {
            continue;
        }
        turn_onto(&mut at, dy.atan2(dx), &mut legs);
        legs.push(Leg::ahead(at, metres, 0.0));
        (at.x_m, at.y_m) = (x, y);
    }
    if !goal_yaw.is_nan() {
        turn_onto(&mut at, goal_yaw, &mut legs);
    }
    legs
}

/// The legs as points, for a check or a picture that knows no arcs: each leg's ends, and along an
/// arc points so near that the line between two leaves it by no more than `off_m`. Turns add none;
/// legs that are all turns give their place twice, as one point is no path.
pub fn path_of(legs: &[Leg], off_m: f64) -> Vec<(f64, f64)> {
    let at = |p: Pose2| (p.x_m, p.y_m);
    let mut out: Vec<(f64, f64)> = legs.first().map(|l| at(l.from)).into_iter().collect();
    for leg in legs.iter().filter(|l| l.metres() > NONE) {
        // The most an arc may bend between two points `off_m` off their line at the middle.
        let most = 2.0 * (1.0 - (off_m * leg.curvature.abs()).clamp(1e-9, 1.0)).acos();
        let n = (leg.turned().abs() / most).ceil().max(1.0) as usize;
        out.extend((1..=n).map(|k| at(leg.at(k as f64 / n as f64))));
    }
    if let [only] = out[..] {
        out.push(only);
    }
    out
}

/// What `fp` may not touch: the occupied cells of `cost`, one with points in it judged at those.
#[derive(Clone, Copy)]
struct Taken<'a> {
    cost: &'a Grid<u8>,
    seen: Option<&'a Points>,
    fp: &'a Footprint,
}

impl Taken<'_> {
    /// What the outline could be on at some heading.
    fn round(&self, seen: &Points, q: Pose2) -> Vec<Cell> {
        let r = self.fp.circumscribed_m();
        let bounds = [q.x_m - r, q.x_m + r, q.y_m - r, q.y_m + r];
        let mut round = obstacles_in(self.cost, Some(seen), bounds);
        if self.fp.is_circle() {
            // Its centre's cost stands for the cells.
            round.retain(|c| self.cost.data.get(c.0) != Some(&LETHAL));
        }
        round.retain(|c| (c.1 - q.x_m).hypot(c.2 - q.y_m) <= r);
        round
    }

    /// Whether the outline at `q` is on something.
    fn hits(&self, q: Pose2) -> bool {
        let (x, y, yaw) = (q.x_m, q.y_m, q.theta_rad);
        match self.seen {
            None => box_hits(self.cost, self.fp, x, y, yaw),
            Some(seen) => self.fp.holds_any(&self.round(seen, q), x, y, yaw, 0.0),
        }
    }

    /// Whether the guard would let the base turn by `by` at `q`.
    fn turns(&self, q: Pose2, by: f64) -> bool {
        match self.seen {
            _ if self.fp.is_circle() => true,
            None => turn_clear(self.fp, self.cost, q, by, by),
            Some(seen) => {
                let (round, at) = (self.round(seen, q), (q.x_m, q.y_m));
                !arc_held(self.fp, &round, self.cost.res, at, q.theta_rad, by, by)
            }
        }
    }
}

/// What a base stands on where it starts, by the guard's rule for it: a contact is followed by
/// cells, one with a point in it occupied, and by the points under the base.
struct Contact {
    start: Pose2,
    pressed: Pressed,
    /// With points: all it may touch until it is off everything.
    cells: Option<Vec<Cell>>,
}

impl Contact {
    fn at(start: Pose2, on: &Taken) -> Self {
        let (x, y, yaw) = (start.x_m, start.y_m, start.theta_rad);
        let (fp, cost) = (on.fp, on.cost);
        let mut out = Self {
            start,
            pressed: Pressed::default(),
            cells: None,
        };
        match on.seen {
            _ if fp.is_circle() => {}
            None => out.pressed = fp.pressed(cost, x, y, yaw),
            Some(_) if !on.hits(start) => {}
            Some(seen) => {
                let (marked, pressed, beside) = pressed_among(fp, cost, seen, (x, y, yaw));
                let all = f64::INFINITY;
                let mut cells = lethal_in(&marked, [-all, all, -all, all]);
                cells.extend(beside);
                (out.pressed, out.cells) = (pressed, Some(cells));
            }
        }
        out
    }

    /// Whether the outline at `q` is still on something.
    fn holds(&self, on: &Taken, q: Pose2) -> bool {
        match &self.cells {
            Some(cells) => on.fp.holds_any(cells, q.x_m, q.y_m, q.theta_rad, 0.0),
            None => on.hits(q),
        }
    }

    /// Whether the outline at `q` is on nothing but what it started on, no deeper.
    fn lets(&self, on: &Taken, q: Pose2) -> bool {
        let (x, y, yaw) = (q.x_m, q.y_m, q.theta_rad);
        match &self.cells {
            Some(cells) => on.fp.keeps_off_among(&self.pressed, cells, x, y, yaw),
            None if on.fp.is_circle() => on.seen.is_none_or(|seen| {
                let to = |p: Pose2, c: &Cell| (c.1 - p.x_m).hypot(c.2 - p.y_m);
                let round = on.round(seen, q);
                round.iter().all(|c| to(q, c) >= to(self.start, c) - 1e-3)
            }),
            None if on.seen.is_some() => !on.hits(q),
            None => on.fp.keeps_off(&self.pressed, on.cost, x, y, yaw),
        }
    }
}

/// Whether the outline driven along `legs`, each facing as it says, stays off everything occupied,
/// its turns swept as the guard sweeps them. See [`legs_blocked`].
pub fn legs_clear(legs: &[Leg], cost: &Grid<u8>, seen: Option<&Points>, fp: &Footprint) -> bool {
    legs_blocked(legs, cost, seen, fp).is_none()
}

/// Where `legs` are first blocked: [`first_blocked`](super::first_blocked) for a way that says how
/// the base faces. A turn is blocked when neither way round is clear, as a follower may take
/// either. A base that starts on something may leave it, and off the grid counts as clear. A leg
/// that is not finite, or whose metres are negative, cannot be looked along: it blocks the way
/// where it begins.
///
/// `seen` is what the sensors see now, by the cells of `cost`, and is judged as the guard judges
/// [`Areas::points`](crate::guard::Areas::points): the ring of inscribed cells stays, and points
/// by the cells of another grid block every way. `None`: every occupied cell at its centre.
pub fn legs_blocked(
    legs: &[Leg],
    cost: &Grid<u8>,
    seen: Option<&Points>,
    fp: &Footprint,
) -> Option<(f64, f64)> {
    let start = legs.first()?.from;
    if let Some(leg) = legs.iter().find(|l| !l.is_drivable()) {
        return Some((leg.from.x_m, leg.from.y_m));
    }
    if seen.is_some_and(|seen| !seen.fits(cost)) {
        return Some((start.x_m, start.y_m));
    }
    let on = Taken { cost, seen, fp };
    let contact = Contact::at(start, &on);
    let mut left = false;
    for leg in legs {
        if leg.gear == Gear::Turn {
            // So near to its heading a leg is set out on without a turn.
            if leg.length.abs() <= LEG_YAW_TOL_RAD {
                continue;
            }
            let ways = both_ways(leg.from.theta_rad, leg.to().theta_rad);
            if !ways.into_iter().any(|by| on.turns(leg.from, by)) {
                return Some((leg.from.x_m, leg.from.y_m));
            }
            continue;
        }
        for q in leg.shares(fp, cost.res).map(|t| leg.at(t)) {
            let Some(c) = cost.at_xy(q.x_m, q.y_m) else {
                continue;
            };
            let hit = |left: bool| {
                if left {
                    on.hits(q)
                } else {
                    contact.holds(&on, q)
                }
            };
            if clear(c) && !hit(left) {
                left = true;
            } else if left || centre_blocked(c) || !contact.lets(&on, q) {
                return Some((q.x_m, q.y_m));
            }
        }
    }
    None
}

/// `legs` with every corner that has room driven round: where a turn on the spot joins two straight
/// legs of one gear, an arc of 0.6, 0.4 or 0.25 m, the largest on which the whole outline stays off
/// what is occupied. The tail swings out on an arc, so a corner whose legs are clear may have none:
/// it keeps its turn. An arc uses no more than half of a leg that another corner needs too. `seen`:
/// see [`legs_blocked`].
pub fn round_corners(
    legs: &[Leg],
    cost: &Grid<u8>,
    seen: Option<&Points>,
    fp: &Footprint,
) -> Vec<Leg> {
    if seen.is_some_and(|seen| !seen.fits(cost)) {
        return legs.to_vec();
    }
    let fp = spare(*fp, cost);
    let on = Taken {
        cost,
        seen,
        fp: &fp,
    };
    let straight = |i: usize| {
        legs.get(i)
            .filter(|l| l.gear != Gear::Turn && l.curvature == 0.0 && l.length > NONE)
    };
    let corner = |i: usize| {
        let turn = legs.get(i).filter(|l| l.gear == Gear::Turn)?;
        let (a, b) = (straight(i.checked_sub(1)?)?, straight(i + 1)?);
        (a.gear == b.gear).then_some((a, turn.length, b))
    };
    let free = |arc: &Leg| {
        let mut poses = arc.shares(&fp, cost.res).map(|t| arc.at(t));
        poses.all(|q| cost.at_xy(q.x_m, q.y_m).is_some_and(clear) && !on.hits(q))
    };
    // Off the end of the leg before and the start of the one after, and the arc between.
    let arc = |i: usize| {
        let (a, by, b) = corner(i)?;
        let share = |other: Option<_>, leg: &Leg| match other {
            Some(_) => leg.length / 2.0,
            None => leg.length,
        };
        let most = share(i.checked_sub(2).and_then(corner), a).min(share(corner(i + 2), b));
        ROUND_M.into_iter().find_map(|r| {
            let cut = r * (by.abs() / 2.0).tan();
            if by.abs() >= PI || by.abs() <= NONE || cut > most {
                return None;
            }
            let length = r * by.abs();
            let arc = Leg {
                from: a.at(1.0 - cut / a.length),
                gear: a.gear,
                length,
                curvature: a.way() * by / length,
            };
            free(&arc).then_some((cut, arc))
        })
    };
    let arcs: Vec<Option<(f64, Leg)>> = (0..legs.len()).map(arc).collect();
    let cut = |i: Option<usize>| i.and_then(|i| *arcs.get(i)?).map_or(0.0, |(m, _)| m);
    let mut out = Vec::with_capacity(legs.len());
    for (i, leg) in legs.iter().enumerate() {
        if let Some((_, arc)) = arcs[i] {
            out.push(arc);
            continue;
        }
        let (before, after) = (cut(i.checked_sub(1)), cut(Some(i + 1)));
        if before == 0.0 && after == 0.0 {
            out.push(*leg);
        } else if leg.length - before - after > NONE {
            let rest = leg.rest(before);
            out.push(Leg {
                length: rest.length - after,
                ..rest
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::*;
    use crate::costmap::{CostParams, costmap};
    use crate::planner::fixtures::{TIGHT, tight_door};
    use crate::sim::{Noise, room};

    /// Most of it behind the turn centre: on an arc its tail swings out.
    const TAIL: Footprint = Footprint::Rect {
        x_min_m: -0.53,
        x_max_m: 0.25,
        y_min_m: -0.18,
        y_max_m: 0.18,
    };

    fn floor(walls: &[(f64, f64, f64, f64)]) -> Grid<u8> {
        let cost = CostParams {
            footprint: TAIL,
            ..CostParams::default()
        };
        costmap(&room(4.0, 0.05, walls), &cost)
    }

    /// The first pose along `legs`, 3 mm or 3 mrad apart, whose outline is on an occupied cell.
    fn touches(legs: &[Leg], cost: &Grid<u8>) -> Option<Pose2> {
        legs.iter().find_map(|leg| {
            let n = (leg.length.abs() / 3e-3).ceil().max(1.0) as usize;
            (0..=n)
                .map(|k| leg.at(k as f64 / n as f64))
                .find(|q| box_hits(cost, &TAIL, q.x_m, q.y_m, q.theta_rad))
        })
    }

    fn near(a: Pose2, b: [f64; 3]) {
        assert!(
            (a.x_m - b[0]).abs() < 1e-9
                && (a.y_m - b[1]).abs() < 1e-9
                && wrap_pi(a.theta_rad - b[2]).abs() < 1e-9,
            "{a:?} is not {b:?}"
        );
    }

    /// A quarter circle of 1 m to the left, driven both ways, and back again the way it came.
    #[test]
    fn an_arc_ends_where_its_circle_does() {
        let start = Pose2::from([0.0, 0.0, 0.0]);
        let ahead = Leg::ahead(start, FRAC_PI_2, 1.0);
        near(ahead.to(), [1.0, 1.0, FRAC_PI_2]);
        let back = Leg::back(start, FRAC_PI_2, 1.0);
        near(back.to(), [-1.0, 1.0, -FRAC_PI_2]);
        near(Leg::back(ahead.to(), FRAC_PI_2, 1.0).to(), [0.0, 0.0, 0.0]);
        assert_eq!((ahead.turned(), back.turned()), (FRAC_PI_2, -FRAC_PI_2));
        near(Leg::back(start, 2.0, 0.0).at(0.5), [-1.0, 0.0, 0.0]);
        let turn = Leg::turn(start, -PI / 3.0);
        near(turn.to(), [0.0, 0.0, -PI / 3.0]);
        assert_eq!(turn.metres(), 0.0);
    }

    /// Each leg begins where the one before ended, and the last ends at the goal, facing as asked.
    #[test]
    fn the_legs_of_a_path_join() {
        let path = [(0.0, 0.0), (0.0, 0.0), (2.0, 0.0), (2.0, 1.0)];
        let legs = legs_of(&path, FRAC_PI_2, PI);
        let gears: Vec<Gear> = legs.iter().map(|l| l.gear).collect();
        use Gear::{Ahead, Turn};
        assert_eq!(gears, [Turn, Ahead, Turn, Ahead, Turn]);
        for w in legs.windows(2) {
            let to = w[1].from;
            near(w[0].to(), [to.x_m, to.y_m, to.theta_rad]);
        }
        near(legs[4].to(), [2.0, 1.0, PI]);
        assert_eq!(legs_of(&path, 0.0, f64::NAN).len(), 3);
        assert!(legs_of(&[], 0.0, 0.0).is_empty());
    }

    /// Posts strewn about a corner whose legs and turn are clear, driven ahead and in reverse: with
    /// the corner rounded nothing comes under the outline either, though some bend would have
    /// taken it over a post, and the way still joins up and ends where it did.
    #[test]
    fn a_rounded_corner_never_sweeps_an_occupied_cell() {
        let mut rnd = Noise::new(5);
        let (mut arcs, mut smaller, mut kept, mut held) = (0, 0, 0, 0);
        for i in 0..300 {
            let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
            let by = draw(0.6, 2.4) * if i % 2 == 0 { 1.0 } else { -1.0 };
            let (go, way): (fn(_, _, _) -> _, _) = if i % 4 < 2 {
                (Leg::ahead, 1.0)
            } else {
                (Leg::back, -1.0)
            };
            // Inside the bend, and anywhere.
            let inside = (by + PI.copysign(by)) / 2.0 + draw(-0.4, 0.4);
            let d = way * draw(0.2, 0.5);
            let posts = [
                (d * inside.cos(), d * inside.sin()),
                (draw(-1.0, 1.0), draw(-1.0, 1.0)),
            ]
            .map(|(x, y)| (x - 0.025, y - 0.025, x + 0.025, y + 0.025));
            let c = floor(&posts);
            let first: Leg = go(Pose2::from([-way, 0.0, 0.0]), 1.0, 0.0);
            let turn = Leg::turn(first.to(), by);
            let legs = [first, turn, go(turn.to(), 1.0, 0.0)];
            if touches(&legs, &c).is_some() || !legs_clear(&legs, &c, None, &TAIL) {
                continue;
            }
            let way = round_corners(&legs, &c, None, &TAIL);
            assert_eq!(touches(&way, &c), None, "{way:?} past {posts:?}");
            assert!(legs_clear(&way, &c, None, &TAIL), "{way:?} past {posts:?}");
            for w in way.windows(2) {
                let to = w[1].from;
                near(w[0].to(), [to.x_m, to.y_m, to.theta_rad]);
            }
            let (end, to) = (way.last().unwrap().to(), legs[2].to());
            near(end, [to.x_m, to.y_m, to.theta_rad]);
            let open = round_corners(&legs, &floor(&[]), None, &TAIL);
            let arc = |way: &[Leg]| way.iter().map(|l| l.curvature.abs()).fold(0.0, f64::max);
            held += usize::from(touches(&open, &c).is_some());
            match arc(&way) {
                0.0 => kept += 1,
                k if k > arc(&open) + 1e-9 => smaller += 1,
                _ => arcs += 1,
            }
        }
        assert!(
            arcs > 10 && smaller > 5 && kept > 2 && held > 10,
            "{arcs} {smaller} {kept} {held}"
        );
    }

    /// A post inside the bend leaves the corner its turn; without it the bend is 0.6 m. Of a leg
    /// between two corners each takes half at most: a leg of 0.9 m leaves room for 0.4 m twice.
    #[test]
    fn a_corner_without_room_stays_a_turn_on_the_spot() {
        let at = |x: f64, y: f64| (x + 0.018, y - 0.018);
        let corner = legs_of(&[at(-1.5, 0.0), at(0.0, 0.0), at(0.0, 1.5)], 0.0, f64::NAN);
        let inside = floor(&[(-0.2, 0.15, -0.15, 0.2)]);
        assert!(legs_clear(&corner, &inside, None, &TAIL));
        assert_eq!(round_corners(&corner, &inside, None, &TAIL), corner);
        let open = floor(&[]);
        let radii = |way: &[Leg]| -> Vec<f64> {
            let arcs = way.iter().filter(|l| l.curvature != 0.0);
            arcs.map(|l| 1.0 / l.curvature.abs()).collect()
        };
        let way = round_corners(&corner, &open, None, &TAIL);
        assert_eq!((way.len(), radii(&way).len()), (3, 1), "{way:?}");
        assert!((radii(&way)[0] - 0.6).abs() < 1e-9);
        let two = [(-1.5, 0.0), (0.0, 0.0), (0.0, 0.9), (1.5, 0.9)];
        let way = round_corners(&legs_of(&two, 0.0, f64::NAN), &open, None, &TAIL);
        let got = radii(&way);
        assert!(
            got.len() == 2 && got.iter().all(|r| (r - 0.4).abs() < 1e-9),
            "{way:?}"
        );
    }

    /// A box that backs up to a wall behind it is judged by its tail; one that drives there facing
    /// along the same points, by its nose. A turn is blocked only where both ways round are.
    #[test]
    fn legs_are_judged_facing_as_they_say() {
        let c = floor(&[(1.0, -3.0, 1.05, 3.0)]);
        let from = Pose2::from([0.0, 0.0, PI]);
        let back = [Leg::back(from, 0.6, 0.0)];
        assert!(legs_blocked(&back, &c, None, &TAIL).is_some_and(|p| (p.0 - 0.5).abs() < 0.05));
        let points = path_of(&back, 0.005);
        assert!(super::super::first_blocked(&points, &c, &TAIL).is_none());
        assert!(legs_clear(&[Leg::back(from, 0.4, 0.0)], &c, None, &TAIL));
        // Beside the wall there is room to turn by the front, not by the tail.
        let beside = Pose2::from([0.6, 0.0, FRAC_PI_2]);
        for (post, clear) in [(false, true), (true, false)] {
            let mut walls = vec![(1.0, -3.0, 1.05, 3.0)];
            if post {
                walls.push((0.3, 0.45, 0.35, 0.5));
            }
            let c = floor(&walls);
            assert_eq!(
                legs_clear(&[Leg::turn(beside, -PI)], &c, None, &TAIL),
                clear
            );
        }
    }

    /// A leg with no poses to judge is none that is clear: one of negative metres through a wall
    /// would be looked at by its ends alone, one that is not finite at no place at all.
    #[test]
    fn a_leg_that_cannot_be_looked_along_is_blocked() {
        let c = floor(&[(-1.0, -3.0, -0.95, 3.0)]);
        let from = Pose2::from([0.0, 0.0, 0.0]);
        let first = Leg::ahead(from, 0.2, 0.0);
        assert!(legs_clear(&[first], &c, None, &TAIL));
        assert!(!legs_clear(&[Leg::back(from, 2.0, 0.0)], &c, None, &TAIL));
        let lost = Pose2 {
            x_m: f64::NAN,
            ..from
        };
        for bad in [
            Leg::ahead(from, -2.0, 0.0),
            Leg::back(from, f64::NAN, 0.0),
            Leg::ahead(from, 0.2, f64::NAN),
            Leg::ahead(lost, 0.2, 0.0),
            Leg::turn(from, f64::NAN),
            Leg::ahead(from, f64::INFINITY, 0.0),
        ] {
            assert!(!legs_clear(&[first, bad], &c, None, &TAIL), "{bad:?}");
        }
    }

    /// A base that starts with its tail in a wall may drive off it and no deeper, by the wall's
    /// cells and by the points seen in them.
    #[test]
    fn a_base_that_starts_on_a_wall_may_only_leave_it() {
        let c = floor(&[(-0.55, -3.0, -0.5, 3.0)]);
        let rows = (-20..20).map(|k| 0.025 + 0.05 * f64::from(k));
        let seen = Points::new(&c, rows.map(|y| (-0.52, y)));
        let from = Pose2::from([0.0, 0.0, 0.0]);
        for seen in [None, Some(&seen)] {
            let clear = |leg| legs_clear(&[leg], &c, seen, &TAIL);
            assert!(touches(&[Leg::turn(from, 0.0)], &c).is_some());
            assert!(clear(Leg::ahead(from, 0.5, 0.0)));
            assert!(!clear(Leg::back(from, 0.02, 0.0)));
            // Nor back onto it once it is off.
            let off = Leg::ahead(from, 0.2, 0.0);
            let back = Leg::back(off.to(), 0.2, 0.0);
            assert!(!legs_clear(&[off, back], &c, seen, &TAIL));
        }
    }

    /// A door that is open by the points in its cells and shut by the cells' centres: a way through
    /// it and a trim between the jambs are clear with the points alone, and a bend beside a jamb is
    /// as large as they leave room for. A thin leg in a jamb's cell, seen, blocks it.
    #[test]
    fn a_door_is_judged_at_its_points() {
        let (c, points) = tight_door(&[]);
        let start = Pose2::from([0.0, 0.025, 0.0]);
        let through = [Leg::ahead(start, 1.5, 0.0)];
        assert!(legs_clear(&through, &c, Some(&points), &TIGHT));
        assert!(!legs_clear(&through, &c, None, &TIGHT));
        let between = Pose2 { x_m: 0.7, ..start };
        let trim = [Leg::turn(between, 0.03)];
        assert!(!legs_clear(&trim, &c, None, &TIGHT));
        assert!(!legs_clear(
            &[Leg::turn(between, 0.3)],
            &c,
            Some(&points),
            &TIGHT
        ));
        let slim = TIGHT.grown(-0.006);
        assert!(legs_clear(&trim, &c, Some(&points), &slim));
        assert!(!legs_clear(&trim, &c, None, &slim));
        let (with_leg, seen) = tight_door(&[(0.64, 0.34), (0.65, 0.34)]);
        assert_eq!(with_leg, c, "the wall marks its cell already");
        assert!(!legs_clear(&through, &c, Some(&seen), &TIGHT));
        // Nor is a way clear by the cells of another grid.
        let other = Points::new(&floor(&[]), []);
        assert!(!legs_clear(&through, &c, Some(&other), &TIGHT));
        assert_eq!(round_corners(&through, &c, Some(&other), &TIGHT), through);
    }

    /// A bend past a post is judged at the point seen of it: 3 cm nearer than its cell's centre, it
    /// leaves some corners a smaller bend. Farther off it leaves none a larger one here, where the
    /// ring of inscribed cells is as wide as the outline's side.
    #[test]
    fn a_bend_is_judged_at_the_points() {
        let legs = legs_of(&[(-1.0, 0.0), (0.0, 0.0), (0.0, 1.0)], 0.0, f64::NAN);
        let bend = |way: &[Leg]| way.iter().map(|l| l.curvature.abs()).fold(0.0, f64::max);
        let mut smaller = 0;
        for k in 0..60 {
            let (at, up) = (
                -0.625 + 0.05 * f64::from(k % 12),
                0.225 + 0.05 * f64::from(k / 12),
            );
            for off in [-0.022, 0.022] {
                let c = floor(&[(at - 0.02, up - 0.02, at + 0.02, up + 0.02)]);
                let point = (at + off, up - off);
                let seen = Points::new(&c, [point]);
                if !legs_clear(&legs, &c, Some(&seen), &TAIL) || !legs_clear(&legs, &c, None, &TAIL)
                {
                    continue;
                }
                let way = round_corners(&legs, &c, Some(&seen), &TAIL);
                assert!(legs_clear(&way, &c, Some(&seen), &TAIL));
                for leg in &way {
                    let mut poses = (0..=400).map(|k| leg.at(f64::from(k) / 400.0));
                    let cell = [(0, point.0, point.1)];
                    let on = |q: Pose2| TAIL.holds_any(&cell, q.x_m, q.y_m, q.theta_rad, 0.0);
                    assert!(!poses.any(on), "{leg:?} over {point:?}");
                }
                let by_cells = bend(&round_corners(&legs, &c, None, &TAIL));
                assert!(off > 0.0 || bend(&way) == by_cells, "{way:?}");
                smaller += usize::from(bend(&way) != by_cells);
            }
        }
        assert!(smaller > 2, "{smaller}");
    }

    /// With no point seen every way is judged as without points, also from a start on something.
    #[test]
    fn no_points_change_no_leg() {
        let mut rnd = Noise::new(9);
        let (mut held, mut free) = (0, 0);
        for fp in [TAIL, Footprint::Circle { radius_m: 0.2 }] {
            for _ in 0..300 {
                let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
                let posts = [(); 4].map(|()| (draw(-0.8, 0.8), draw(-0.8, 0.8)));
                let c = floor(&posts.map(|(x, y)| (x, y, x + 0.06, y + 0.06)));
                let none = Points::new(&c, []);
                let from = Pose2::from([draw(-0.4, 0.4), draw(-0.4, 0.4), draw(-3.0, 3.0)]);
                let first = Leg::back(from, draw(0.0, 0.6), draw(-2.0, 2.0));
                let turn = Leg::turn(first.to(), draw(-2.0, 2.0));
                let legs = [first, turn, Leg::ahead(turn.to(), draw(0.0, 0.6), 0.0)];
                let hit = legs_blocked(&legs, &c, None, &fp);
                assert_eq!(legs_blocked(&legs, &c, Some(&none), &fp), hit, "{legs:?}");
                if hit.is_some() {
                    held += 1;
                } else {
                    free += 1;
                }
            }
        }
        assert!(held > 100 && free > 50, "{held} {free}");
    }

    /// An arc's points leave it by no more than was asked, and a foot on it is found again.
    #[test]
    fn points_and_feet_of_an_arc() {
        let start = Pose2::from([0.3, -0.2, 0.7]);
        for leg in [
            Leg::ahead(start, 1.2, 2.5),
            Leg::ahead(start, 4.0, -1.6),
            Leg::back(start, 1.2, 2.5),
            Leg::back(start, 0.8, 0.0),
        ] {
            for k in 0..=20 {
                let share = f64::from(k) / 20.0;
                let q = leg.at(share);
                let (s, c) = q.theta_rad.sin_cos();
                let near_m = leg.length * share - 0.05;
                let (gone, off) = leg.foot((q.x_m - 0.03 * s, q.y_m + 0.03 * c), near_m);
                assert!((gone - leg.length * share).abs() < 1e-9, "{gone} {leg:?}");
                assert!((off - 0.03).abs() < 1e-9, "{off} {leg:?}");
            }
            let points = path_of(&[leg], 0.005);
            for w in points.windows(2) {
                let mid = ((w[0].0 + w[1].0) / 2.0, (w[0].1 + w[1].1) / 2.0);
                let (_, off) = leg.foot(mid, 0.0);
                assert!(off.abs() < 0.005 + 1e-9, "{off} {leg:?}");
            }
        }
        assert_eq!(path_of(&[Leg::turn(start, 1.0)], 0.005).len(), 2);
    }
}
