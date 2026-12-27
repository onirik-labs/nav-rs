//! The way as found is made of whole steps, so it weaves about the straight line it stands for.
//! Here runs of its legs give way to one straight leg with an arc or a turn at its ends, where
//! that is clear and no slower. The search ends with one of the same kind onto the goal.

use std::f64::consts::TAU;

use crate::planner::{Gear, Leg};
use crate::{Pose2, wrap_pi};

use super::moves::{BEND, change_s};
use super::site::Site;
use super::{CurveGoal, CurveParams};

/// Shorter than this, m or rad, a leg is left out.
const NONE: f64 = 1e-7;
/// No slower by more than this, s: rounding.
const EVEN_S: f64 = 1e-6;
/// A second look finds what the first has made room for.
const PASSES: usize = 3;
/// A metre looked at takes as long as about so many states.
const STATES_A_M: f64 = 4.0;

pub(super) type Kind = (Gear, f64);

fn kind(leg: &Leg) -> Kind {
    (leg.gear, leg.curvature)
}

fn joins(a: &Leg, b: &Leg) -> bool {
    kind(a) == kind(b)
}

/// At most an arc or a turn, a straight leg and another arc or turn.
#[derive(Clone, Copy, Debug)]
pub(super) struct Few {
    legs: [Leg; 3],
    n: usize,
}

impl Few {
    fn new(from: Pose2) -> Self {
        Self {
            legs: [Leg::turn(from, 0.0); 3],
            n: 0,
        }
    }

    fn put(&mut self, leg: impl Fn(Pose2) -> Leg) {
        let from = match self.n {
            0 => self.legs[0].from,
            n => self.legs[n - 1].to(),
        };
        let leg = leg(from);
        if leg.length.abs() > NONE {
            self.legs[self.n] = leg;
            self.n += 1;
        }
    }

    pub fn all(&self) -> &[Leg] {
        &self.legs[..self.n]
    }
}

/// Turn onto the line to `to`, along it, and turn onto its heading if one is asked for.
fn by_turns(from: Pose2, to: (f64, f64), yaw: Option<f64>) -> Few {
    let (dx, dy) = (to.0 - from.x_m, to.1 - from.y_m);
    let along = dy.atan2(dx);
    let mut way = Few::new(from);
    way.put(|at| Leg::turn(at, wrap_pi(along - at.theta_rad)));
    way.put(|at| Leg::ahead(at, dx.hypot(dy), 0.0));
    if let Some(yaw) = yaw {
        way.put(|at| Leg::turn(at, wrap_pi(yaw - at.theta_rad)));
    }
    way
}

/// An arc that ends on the line to `to`, along it, and an arc onto its heading if one is asked for;
/// `sides` are those of the arcs, 1 to the left. `None` where the circles lie too near.
fn by_arcs(
    from: Pose2,
    to: (f64, f64),
    yaw: Option<f64>,
    sides: [f64; 2],
    gear: Gear,
) -> Option<Few> {
    // The way back is one ahead for a base that faces the other way.
    let flip = if gear == Gear::Back { TAU / 2.0 } else { 0.0 };
    let r = 1.0 / BEND;
    let heading = from.theta_rad + flip;
    let beside = |x: f64, y: f64, heading: f64, side: f64| {
        let (sin, cos) = heading.sin_cos();
        (x - side * r * sin, y + side * r * cos)
    };
    let a = beside(from.x_m, from.y_m, heading, sides[0]);
    // To a point the line is a tangent from it, to a circle across the two one of twice as wide.
    let (b, wide) = match yaw {
        None => (to, r),
        Some(yaw) => (
            beside(to.0, to.1, yaw + flip, sides[1]),
            if sides[0] == sides[1] { 0.0 } else { 2.0 * r },
        ),
    };
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let far = dx.hypot(dy);
    if far < wide || far <= NONE {
        return None;
    }
    let along = dy.atan2(dx) + sides[0] * (wide / far).asin();
    let turned = |side: f64, by: f64| {
        let by = (side * by).rem_euclid(TAU);
        if by > TAU - NONE { 0.0 } else { by }
    };
    let leg = |metres: f64, side: f64| {
        move |from| match gear {
            Gear::Back => Leg::back(from, metres, -side * BEND),
            _ => Leg::ahead(from, metres, side * BEND),
        }
    };
    let mut way = Few::new(from);
    way.put(leg(r * turned(sides[0], along - heading), sides[0]));
    way.put(leg((far * far - wide * wide).sqrt(), 0.0));
    if let Some(yaw) = yaw {
        way.put(leg(r * turned(sides[1], yaw + flip - along), sides[1]));
    }
    Some(way)
}

/// All that lead to `to`, ahead or all back.
fn ways(from: Pose2, to: (f64, f64), yaw: Option<f64>, gear: Gear) -> impl Iterator<Item = Few> {
    let turns = (gear != Gear::Back).then(|| by_turns(from, to, yaw));
    let second: &[f64] = if yaw.is_some() { &[1.0, -1.0] } else { &[1.0] };
    let arcs = [1.0, -1.0]
        .into_iter()
        .flat_map(move |a| second.iter().map(move |b| [a, *b]))
        .filter_map(move |sides| by_arcs(from, to, yaw, sides, gear));
    turns
        .into_iter()
        .chain(arcs)
        .filter(|way| !way.all().is_empty())
}

/// What `legs` take between a leg `before` and one `after` them, `None` over `most_s`.
fn time_s(
    site: &Site,
    p: &CurveParams,
    before: Option<Kind>,
    legs: &[Leg],
    after: Option<Kind>,
    most_s: f64,
) -> Option<f64> {
    let change = |a: Option<Kind>, b: Option<Kind>| match (a, b) {
        (Some(a), Some(b)) => change_s(a, b, p),
        _ => 0.0,
    };
    let mut time_s = change(legs.last().map(kind), after);
    let mut last = before;
    for leg in legs {
        time_s += change(last, Some(kind(leg)));
        last = Some(kind(leg));
    }
    for leg in legs {
        time_s += site.time_s(leg, p, most_s - time_s)?;
    }
    Some(time_s)
}

/// What they take longer for the rings round the outline, `None` over `most_s`.
fn beside_s(site: &Site, p: &CurveParams, legs: &[Leg], most_s: f64) -> Option<f64> {
    let mut time_s = 0.0;
    for leg in legs {
        time_s += site.beside_s(leg, p, most_s - time_s)?;
    }
    Some(time_s)
}

/// The fastest clear way ahead from a state of the search onto the goal, if it takes less than
/// `most_s`, and what it takes.
pub(super) fn onto(
    site: &Site,
    p: &CurveParams,
    before: Option<Kind>,
    from: Pose2,
    goal: &CurveGoal,
    most_s: f64,
) -> Option<(Few, f64)> {
    let mut best = None;
    let mut best_s = most_s;
    for way in ways(from, goal.at, goal.yaw, Gear::Ahead) {
        let legs = way.all();
        if let Some(way_s) = time_s(site, p, before, legs, None, best_s)
            && way_s < best_s
            && goal.will_do(legs[legs.len() - 1].to())
            && legs.iter().all(|leg| site.is_clear(leg))
            && let Some(more_s) = beside_s(site, p, legs, best_s - way_s)
        {
            let way_s = way_s + more_s;
            (best, best_s) = (Some((way, way_s)), way_s);
        }
    }
    best
}

/// So much more time is no slower: what is near counts at steps along each leg, and those lie elsewhere on other legs.
const EVEN: f64 = 1.02;
/// The legs beside a bend of more than this meet too far off.
const MOST_RAD: f64 = 2.5;
/// What of the two straight legs beside a bend is given to it, tried in this order.
const SHARES: [f64; 4] = [1.0, 0.5, 0.25, 0.125];

/// The search knows one bend, the tightest. The outer wheel makes that slow, and in a door the base
/// has to brake for where it would lead if it were kept up. So here each one ahead between two
/// straight legs gets as wide as is clear and no slower. The first `held_m` of the way stay as they are.
pub(super) fn widen(legs: &mut Vec<Leg>, held_m: f64, site: &Site, p: &CurveParams) {
    let bends = |leg: &Leg| leg.gear == Gear::Ahead && leg.curvature != 0.0;
    let straight = |leg: &Leg| leg.gear == Gear::Ahead && leg.curvature == 0.0;
    let mut gone_m = 0.0;
    for i in 1..legs.len().saturating_sub(1) {
        let [a, b, c] = [legs[i - 1], legs[i], legs[i + 1]];
        gone_m += a.metres();
        let turned = b.turned().abs();
        if !(bends(&b) && straight(&a) && straight(&c)) || turned > MOST_RAD {
            continue;
        }
        // Another bend after it needs its half of the leg between them.
        let shared = legs.get(i + 2).is_some_and(bends);
        let after_m = if shared { c.length / 2.0 } else { c.length };
        let most_m = a.length.min(gone_m - held_m).min(after_m);
        let time_s = |legs: &[Leg]| -> Option<f64> {
            let near_s = legs.iter().map(|leg| site.time_s(leg, p, f64::INFINITY));
            Some(near_s.sum::<Option<f64>>()? + beside_s(site, p, legs, f64::INFINITY)?)
        };
        let now_s = time_s(&[a, b, c]);
        let wider = SHARES.into_iter().find_map(|share| {
            let more_m = share * most_m;
            if more_m < NONE {
                return None;
            }
            let tan = (turned / 2.0).tan();
            let radius_m = 1.0 / b.curvature.abs() + more_m / tan;
            let before = Leg {
                length: a.length - more_m,
                ..a
            };
            let bend = Leg {
                from: before.to(),
                length: radius_m * turned,
                curvature: b.curvature.signum() / radius_m,
                ..b
            };
            let legs = [before, bend, c.rest(more_m)];
            let no_slower = || {
                let both = time_s(&legs).zip(now_s);
                both.is_some_and(|(t, now)| t <= EVEN * now)
            };
            (site.is_clear(&bend) && no_slower()).then_some(legs)
        });
        if let Some(wider) = wider {
            gone_m += wider[0].metres() - a.metres();
            legs[i - 1..=i + 1].copy_from_slice(&wider);
        }
    }
    legs.retain(|leg| leg.length.abs() > NONE);
}

/// The pass, in slices like the search.
#[derive(Clone, Debug, Default)]
pub(super) struct Straighten {
    /// The way as it was, and what each leg takes with the change to the next.
    raw: Vec<Leg>,
    time_s: Vec<f64>,
    out: Vec<Leg>,
    /// So many legs from the start stay.
    kept: usize,
    /// The run looked at: its first leg and its last.
    run: (usize, usize),
    pass: usize,
    has_changed: bool,
}

impl Straighten {
    pub fn clear(&mut self) {
        self.raw.clear();
        self.kept = 0;
    }

    /// The leg before those put so far. One that `is_held` stays as it is.
    pub fn put_before(&mut self, leg: Leg, is_held: bool) {
        match self.raw.last_mut() {
            Some(next) if joins(next, &leg) && (!is_held || self.kept > 0) => {
                next.from = leg.from;
                next.length += leg.length;
            }
            _ => {
                self.raw.push(leg);
                self.kept += usize::from(is_held);
            }
        }
    }

    pub fn begin(&mut self) {
        self.raw.reverse();
        self.time_s.clear();
        self.pass = 0;
        self.start();
    }

    fn start(&mut self) {
        self.out.clear();
        self.out.extend_from_slice(&self.raw[..self.kept]);
        self.run = (self.kept, self.raw.len());
        self.has_changed = false;
        self.time_s.clear();
    }

    /// The way, its neighbours of one kind joined and its bends as wide as they may be.
    pub fn legs(&self, site: &Site, p: &CurveParams) -> Vec<Leg> {
        let n = self.out.windows(2).filter(|w| !joins(&w[0], &w[1])).count();
        let mut legs: Vec<Leg> = Vec::with_capacity(n + 1);
        for leg in &self.out {
            match legs.last_mut() {
                Some(last) if joins(last, leg) => last.length += leg.length,
                _ => legs.push(*leg),
            }
        }
        let held_m = self.raw[..self.kept].iter().map(Leg::metres).sum();
        widen(&mut legs, held_m, site, p);
        legs
    }

    /// Go on for what `left` allows, and say whether it is done. Without a `goal` the way ends
    /// where it did, at any heading.
    pub fn go_on(
        &mut self,
        site: &Site,
        p: &CurveParams,
        goal: Option<&CurveGoal>,
        left: &mut usize,
    ) -> bool {
        if self.time_s.is_empty() {
            for i in 0..self.raw.len() {
                let leg = &self.raw[i];
                let change = self.raw.get(i + 1);
                let change = change.map_or(0.0, |next| change_s(kind(leg), kind(next), p));
                let near_s = site.time_s(leg, p, f64::INFINITY);
                let more_s = site.beside_s(leg, p, f64::INFINITY);
                let time_s = near_s.zip(more_s).map_or(f64::INFINITY, |(a, b)| a + b);
                self.time_s.push(time_s + change);
            }
        }
        loop {
            let (first, last) = self.run;
            if first >= self.raw.len() {
                self.pass += 1;
                if !self.has_changed || self.pass == PASSES {
                    return true;
                }
                std::mem::swap(&mut self.raw, &mut self.out);
                self.start();
                return false;
            }
            if *left == 0 {
                return false;
            }
            if last <= first + 1 {
                self.out.push(self.raw[first]);
                self.run = (first + 1, self.raw.len());
                continue;
            }
            let (way, looked_m) = self.shorter(site, p, goal, first, last);
            *left = left.saturating_sub(1 + (STATES_A_M * looked_m) as usize);
            self.run = match way {
                None => (first, last - 1),
                Some(way) => {
                    self.out.extend_from_slice(way.all());
                    self.has_changed = true;
                    (last, self.raw.len())
                }
            };
        }
    }

    /// What may stand for the legs from `first` up to `last`, the best of all that is clear and no
    /// slower, and how many metres were looked at for it.
    fn shorter(
        &self,
        site: &Site,
        p: &CurveParams,
        goal: Option<&CurveGoal>,
        first: usize,
        last: usize,
    ) -> (Option<Few>, f64) {
        let run = &self.raw[first..last];
        let before = self.out.last();
        let after = self.raw.get(last);
        let change = before.map_or(0.0, |leg| change_s(kind(leg), kind(&run[0]), p));
        let now_s = change + self.time_s[first..last].iter().sum::<f64>();
        let from = run[0].from;
        let end = run[run.len() - 1].to();
        let here = (end.x_m, end.y_m);
        // Where it may end: the goal itself first, then where the search came to.
        let is_last = after.is_none();
        let yaw = Some(end.theta_rad);
        let ends = match goal {
            _ if !is_last => [Some((here, yaw)), None, None],
            None => [Some((here, None)), None, None],
            Some(goal) => [
                Some((goal.at, goal.yaw)),
                Some((here, goal.yaw)),
                Some((here, yaw)),
            ],
        };
        let backs = run.iter().all(|leg| leg.gear == Gear::Back);
        let gear = if backs { Gear::Back } else { Gear::Ahead };
        let run_m: f64 = run.iter().map(Leg::metres).sum();
        let mut best: Option<Few> = None;
        let mut best_s = now_s + EVEN_S;
        let mut looked_m = 0.0;
        for (to, yaw) in ends.into_iter().flatten() {
            for way in ways(from, to, yaw, gear) {
                let legs = way.all();
                let metres: f64 = legs.iter().map(Leg::metres).sum();
                if backs && metres > run_m {
                    continue;
                }
                let is_there = |goal: &CurveGoal| goal.will_do(legs[legs.len() - 1].to());
                if is_last && !goal.is_none_or(is_there) {
                    continue;
                }
                let (before, after) = (before.map(kind), after.map(kind));
                let Some(way_s) = time_s(site, p, before, legs, after, best_s) else {
                    continue;
                };
                let better = |way_s: f64| {
                    way_s < best_s && (way_s < now_s - EVEN_S || legs.len() < run.len())
                };
                if !better(way_s) {
                    continue;
                }
                looked_m += metres;
                if !legs.iter().all(|leg| site.is_clear(leg)) {
                    continue;
                }
                let more_s = beside_s(site, p, legs, best_s - way_s);
                if let Some(way_s) = more_s.map(|s| way_s + s).filter(|s| better(*s)) {
                    (best, best_s) = (Some(way), way_s);
                }
            }
        }
        (best, looked_m)
    }
}
