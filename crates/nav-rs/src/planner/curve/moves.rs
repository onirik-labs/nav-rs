//! The steps of the search. An arc's step turns as far as a turn's does, so every heading is one
//! of a table's and no step needs a sine.

use std::f64::consts::TAU;

use crate::follow::Limits;
use crate::footprint::Footprint;
use crate::guard::TRIM_MARGIN_RAD;
use crate::planner::{Gear, Leg};
use crate::{Pose2, wrap_pi};

use super::CurveParams;
use super::things::Motion;

pub(super) const HEADINGS: usize = 72;
const TURN_RAD: f64 = TAU / HEADINGS as f64;
pub(super) const STEP_M: f64 = 0.06;
/// Of its one arc, 1/m: 0.69 m of radius.
pub(super) const BEND: f64 = TURN_RAD / STEP_M;
/// The centre is looked at so often in a step.
pub(super) const LOOKS: usize = 4;

pub(super) const BENDS: [f64; 3] = [0.0, BEND, -BEND];
pub(super) const AHEAD: usize = 0;
pub(super) const BACK: usize = 3;
pub(super) const LEFT: usize = 6;
pub(super) const RIGHT: usize = 7;
pub(super) const MOVES: usize = 8;

/// What a move does to the pose, seen from it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Move {
    /// From the origin.
    leg: Leg,
    /// Headings turned.
    pub turns: i32,
    /// Where the centre is along it, last at its end.
    pub looks: [(f64, f64); LOOKS],
    pub motion: Motion,
    pub time_s: f64,
}

impl Move {
    fn new(i: usize, p: &CurveParams) -> Self {
        let (gear, bend, turns) = match i {
            LEFT => (Gear::Turn, 0.0, 1),
            RIGHT => (Gear::Turn, 0.0, -1),
            _ => {
                let turns = [0, 1, -1][i % BACK];
                let gear = if i < BACK { Gear::Ahead } else { Gear::Back };
                let turns = if gear == Gear::Back { -turns } else { turns };
                (gear, BENDS[i % BACK], turns)
            }
        };
        let leg = Leg {
            from: Pose2::from([0.0; 3]),
            gear,
            length: match gear {
                Gear::Turn => f64::from(turns) * TURN_RAD,
                _ => STEP_M,
            },
            curvature: bend,
        };
        let look = |k: usize| {
            let at = leg.at((k + 1) as f64 / LOOKS as f64);
            (at.x_m, at.y_m)
        };
        Self {
            turns,
            looks: std::array::from_fn(look),
            motion: motion(&leg, &p.footprint),
            time_s: leg_time_s(&leg, p),
            leg,
        }
    }

    /// The move from there on.
    pub fn leg(&self, from: Pose2) -> Leg {
        Leg { from, ..self.leg }
    }

    pub fn kind(&self) -> (Gear, f64) {
        (self.leg.gear, self.leg.curvature)
    }

    pub fn all(p: &CurveParams) -> [Self; MOVES] {
        std::array::from_fn(|i| Self::new(i, p))
    }
}

/// A whole leg as one motion, a turn with the margin the guard sweeps it with.
pub(super) fn motion(leg: &Leg, fp: &Footprint) -> Motion {
    match leg.gear {
        Gear::Turn => Motion::turn(fp, leg.length, TRIM_MARGIN_RAD),
        Gear::Ahead => Motion::drive(fp, leg.length, leg.curvature),
        Gear::Back => Motion::drive(fp, -leg.length, leg.curvature),
    }
}

/// At its top speed.
pub(super) fn leg_time_s(leg: &Leg, p: &CurveParams) -> f64 {
    let Limits { v_max, w_max, .. } = p.limits;
    let v = match leg.gear {
        Gear::Turn => return leg.length.abs() / w_max,
        Gear::Ahead => v_max,
        Gear::Back => p.back_m_s,
    };
    leg.length * (1.0 / v).max(leg.curvature.abs() / w_max)
}

/// From one leg to the next, where neither is nothing: braking and speeding up, and on the way
/// from arc to arc the change of the turn rate.
pub(super) fn change_s(from: (Gear, f64), to: (Gear, f64), p: &CurveParams) -> f64 {
    let Limits {
        v_max,
        w_max,
        a_lin,
        a_ang,
    } = p.limits;
    let half_s = |gear| match gear {
        Gear::Turn => w_max / a_ang / 2.0,
        Gear::Ahead => v_max / a_lin / 2.0,
        Gear::Back => p.back_m_s / a_lin / 2.0,
    };
    if from.0 != to.0 {
        return half_s(from.0) + half_s(to.0) + p.change_s;
    }
    match from.0 {
        Gear::Turn => 0.0,
        Gear::Ahead => (from.1 - to.1).abs() * v_max / a_ang,
        Gear::Back => (from.1 - to.1).abs() * p.back_m_s / a_ang,
    }
}

/// The headings a search may have, by number: those of whole turns from the start's own, and as
/// many from the one asked for at the goal.
#[derive(Clone, Debug, Default)]
pub(super) struct Headings {
    base: [f64; 2],
    sin_cos: Vec<(f64, f64)>,
}

impl Headings {
    pub fn read(&mut self, start: f64, goal: f64) {
        self.base = [start, goal];
        self.sin_cos.clear();
        for i in 0..2 * HEADINGS {
            self.sin_cos.push(self.rad(i).sin_cos());
        }
    }

    pub fn rad(&self, i: usize) -> f64 {
        wrap_pi(self.base[i / HEADINGS] + (i % HEADINGS) as f64 * TURN_RAD)
    }

    pub fn sin_cos(&self, i: usize) -> (f64, f64) {
        self.sin_cos[i]
    }

    pub fn turned(&self, i: usize, by: i32) -> usize {
        let k = (i % HEADINGS) as i32 + by;
        i / HEADINGS * HEADINGS + k.rem_euclid(HEADINGS as i32) as usize
    }

    /// The nearest of the start's, for a place in the table of states. The one asked for has its
    /// own where it is none of them: it is turned to from the nearest too.
    pub fn bin(&self, i: usize) -> usize {
        if i < HEADINGS {
            return i;
        }
        let off = wrap_pi(self.rad(i) - self.base[0]) / TURN_RAD;
        if i == HEADINGS && (off - off.round()).abs() > 1e-5 {
            return i;
        }
        (off.round() as i64).rem_euclid(HEADINGS as i64) as usize
    }
}
