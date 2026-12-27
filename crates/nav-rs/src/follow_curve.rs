//! Following [`Leg`]s: straight or on an arc, forwards or back, or turned on the spot, without a
//! stop where two of them join smoothly.

use crate::check::positive;
use crate::controller::{ControlInput, ControlStep, Controller};
use crate::costmap::{INSCRIBED, NO_INFORMATION};
use crate::follow::{Base, DiffTwist, FollowParams, Limits, turn_end};
use crate::follow_legs::{Doing, LegFollower, dist, finite};
use crate::footprint::Footprint;
use crate::guard::{TRIM_MARGIN_RAD, spare};
use crate::planner::{Gear, LEG_YAW_TOL_RAD, Leg};
use crate::{Grid, Pose2, wrap};

/// A narrow place is met as if it were this much nearer, s of driving: what is seen, and what is
/// done about it, comes late.
const AHEAD_S: f64 = 0.3;
/// The speed by the room rises only once it might have for this long, s. A cell that comes and goes
/// from one crop to the next then holds the speed down, not up and down.
const HOLD_S: f64 = 0.3;
/// Of the turn rate the base has, what a bend may take: the rest brings it back onto its line.
const BEND_SHARE: f64 = 0.9;
/// Of what is clear along a leg's twist, what counts: a base off its line turns tighter than the
/// leg to come back onto it, and the guard sweeps that.
const CLEAR_SHARE: f64 = 0.8;

/// The speed by the room round the base: from `tight_mps` with `tight_m` of it or less to the top
/// speed with `open_m` or more, linear between. Room is from the outline, padding included, to the
/// centre of the nearest cell that is occupied or was never seen
/// ([`NO_INFORMATION`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct RoomSpeed {
    pub tight_m: f64,
    pub tight_mps: f64,
    pub open_m: f64,
}

impl Default for RoomSpeed {
    fn default() -> Self {
        Self {
            tight_m: 0.05,
            tight_mps: 0.10,
            open_m: 0.30,
        }
    }
}

impl RoomSpeed {
    /// Refuse a set that gives no speed, or two for one room.
    pub fn validate(&self) -> Result<(), String> {
        positive(&[("tight_mps", self.tight_mps)])?;
        let (tight, open) = (self.tight_m, self.open_m);
        if !(0.0 <= tight && tight < open && open.is_finite()) {
            return Err(format!(
                "tight_m {tight} and open_m {open} must be finite and hold 0 <= tight < open"
            ));
        }
        Ok(())
    }
}

/// What a [`CurveFollower`] needs beside [`FollowParams`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct CurveFollowParams {
    /// The top speed going back, m/s.
    pub back_mps: f64,
    /// Between the wheels, m, for a drive whose top speed is its faster wheel's: a curve is then
    /// driven, and a turn on the spot made, no faster than that wheel can. `None`: the top speed
    /// is the base's own.
    pub track_m: Option<f64>,
    /// `None`: the room round the base does not count.
    pub room: Option<RoomSpeed>,
    /// The outline that room is round, for a base driven now with more padding and now with less:
    /// one place then has one speed. `None`: the outline it is driven with.
    pub room_of: Option<Footprint>,
}

impl Default for CurveFollowParams {
    fn default() -> Self {
        Self {
            back_mps: 0.10,
            track_m: None,
            room: Some(RoomSpeed::default()),
            room_of: None,
        }
    }
}

impl CurveFollowParams {
    /// Refuse a set the follower cannot run.
    pub fn validate(&self) -> Result<(), String> {
        positive(&[("back_mps", self.back_mps)])?;
        if let Some(track_m) = self.track_m {
            positive(&[("track_m", track_m)])?;
        }
        if let Some(outline) = self.room_of {
            outline.validate()?;
        }
        self.room.map_or(Ok(()), |r| r.validate())
    }
}

/// A [`Controller`] that drives [`ControlInput::legs`] with [`FollowParams`]' gains and tolerances,
/// and turns on the spot as [`LegFollower`] does. It stops where the base turns or changes gear,
/// and nowhere else. As fast as the top speed, the bend, the way left to the next stop or to where
/// nothing was seen yet, and the room round the base allow; it slows down for each of them ahead
/// of it, at the base's own deceleration.
///
/// Given no legs it is a [`LegFollower`] on the path.
#[derive(Clone, Debug)]
pub struct CurveFollower {
    pub curve: CurveFollowParams,
    /// Turns on the spot, holds the parameters, what the base does and how fast it goes, and drives
    /// a path that came without legs.
    spot: LegFollower,
    on_legs: bool,
    /// The leg in hand...
    next: usize,
    /// ...or the way back to its end, for a base pushed off it.
    own: Option<Leg>,
    /// Driven on that leg, m, and on all of them.
    gone_m: f64,
    driven_m: f64,
    /// The way a base stopped by someone else may still roll: 1 ahead, -1 back.
    rolls: f64,
    /// The speed by the room, and for how long it might have been more, s.
    room_mps: f64,
    more_s: f64,
}

impl CurveFollower {
    /// Takes both sets as they are: their `validate` checks them.
    pub fn new(params: FollowParams, curve: CurveFollowParams) -> Self {
        Self {
            curve,
            spot: LegFollower::new(params),
            on_legs: false,
            next: 0,
            own: None,
            gone_m: 0.0,
            driven_m: 0.0,
            rolls: 0.0,
            room_mps: f64::INFINITY,
            more_s: 0.0,
        }
    }

    /// The leg in hand.
    fn leg(&self, legs: &[Leg]) -> Leg {
        self.own.unwrap_or(legs[self.next])
    }

    /// How far off its leg's heading the base may drive: a standing one trims first.
    fn off_most(&self) -> f64 {
        if self.spot.prev.v == 0.0 {
            TRIM_MARGIN_RAD
        } else {
            self.spot.params.aligned_rad.max(TRIM_MARGIN_RAD)
        }
    }

    /// Set out on the leg in hand: a turn first where the base does not face along it.
    fn set_out(&mut self, input: &ControlInput) {
        let leg = self.leg(input.legs);
        let (to, most) = if leg.gear == Gear::Turn {
            if self.next + 1 == input.legs.len() {
                let to = if input.goal_yaw.is_nan() {
                    leg.to().theta_rad
                } else {
                    input.goal_yaw
                };
                return self.spot.finish(input.pose, to);
            }
            (leg.to().theta_rad, LEG_YAW_TOL_RAD)
        } else {
            let (gone, _) = leg.foot((input.pose.x_m, input.pose.y_m), 0.0);
            let most = self.off_most();
            let standing = most <= TRIM_MARGIN_RAD;
            (
                leg.rest(gone.min(leg.length)).from.theta_rad,
                if standing { LEG_YAW_TOL_RAD } else { most },
            )
        };
        self.spot.doing = if wrap(to - input.pose.theta_rad).abs() <= most {
            Doing::Drive
        } else {
            Doing::Turn {
                to,
                left: None,
                last: false,
            }
        };
    }

    /// The twist wanted and what is left of a turn on the spot.
    fn aimed(&mut self, input: &ControlInput, limits: &Limits) -> (DiffTwist, f64) {
        let (pose, legs) = (input.pose, input.legs);
        let at = (pose.x_m, pose.y_m);
        if self.spot.doing == Doing::Begin || self.next >= legs.len() {
            (self.next, self.own) = (0, None);
            (self.gone_m, self.driven_m) = (0.0, 0.0);
            self.set_out(input);
        }
        // Each leg ended starts another or the last turn, so this ends with the legs.
        while self.spot.doing == Doing::Drive {
            let leg = self.leg(legs);
            if leg.gear != Gear::Turn {
                let gone = leg.foot(at, self.gone_m).0;
                self.driven_m += gone - self.gone_m;
                self.gone_m = gone;
                if leg.length - gone > self.spot.params.v_min * input.dt {
                    break;
                }
                let end = leg.to();
                let end = (end.x_m, end.y_m);
                if dist(at, end) > self.spot.params.xy_tol_m {
                    // Pushed off the leg, or past its end: straight back to the point, in reverse
                    // only where the leg went back.
                    let (dx, dy) = (end.0 - at.0, end.1 - at.1);
                    let (s, c) = pose.theta_rad.sin_cos();
                    let yaw = dy.atan2(dx);
                    let from = |theta_rad| Pose2 { theta_rad, ..pose };
                    let own = if leg.gear == Gear::Back && dx * c + dy * s < 0.0 {
                        Leg::back(from(wrap(yaw + std::f64::consts::PI)), dx.hypot(dy), 0.0)
                    } else {
                        Leg::ahead(from(yaw), dx.hypot(dy), 0.0)
                    };
                    self.driven_m -= own.length;
                    self.own = Some(own);
                    self.gone_m = 0.0;
                    self.set_out(input);
                    break;
                }
            }
            let joins = self.own.is_none() && joins(legs, self.next);
            self.own = None;
            self.gone_m = 0.0;
            if self.next + 1 == legs.len() {
                self.spot.finish(pose, input.goal_yaw);
            } else {
                self.next += 1;
                if !joins {
                    self.set_out(input);
                }
            }
        }
        match self.spot.doing {
            Doing::Drive => self.drive(input, limits),
            Doing::Turn { to, left, last } => self.turn(input, limits, to, left, last),
            _ => (DiffTwist::ZERO, 0.0),
        }
    }

    fn turn(
        &mut self,
        input: &ControlInput,
        limits: &Limits,
        to: f64,
        left: Option<f64>,
        last: bool,
    ) -> (DiffTwist, f64) {
        let wheel = |track: f64| limits.v_max / (track / 2.0);
        let w_max = self.curve.track_m.map_or(f64::INFINITY, wheel);
        let limits = Limits {
            w_max: limits.w_max.min(w_max),
            ..*limits
        };
        self.spot.turn(input, &limits, to, left, last)
    }

    /// Along the leg in hand.
    fn drive(&mut self, input: &ControlInput, limits: &Limits) -> (DiffTwist, f64) {
        let leg = self.leg(input.legs);
        let (pose, way, prev) = (input.pose, leg.way(), self.spot.prev);
        // The other gear only from rest.
        if prev.v * way < 0.0 || self.spot.rolls_mps > 0.0 && self.rolls * way < 0.0 {
            return (DiffTwist::ZERO, 0.0);
        }
        let (gone, off) = leg.foot((pose.x_m, pose.y_m), self.gone_m);
        let on = leg.rest(gone.min(leg.length)).from.theta_rad;
        if wrap(on - pose.theta_rad).abs() > self.off_most() {
            return self.turn(input, limits, on, None, false);
        }
        let want = self.speed(input, limits, &leg, gone);
        let d = limits.a_lin * input.dt;
        let ramp = |to: f64| prev.v + (way * to - prev.v).clamp(-d, d);
        let mut k = leg.curvature;
        if self.own.is_none() && joins(input.legs, self.next) {
            // The next leg's bend, begun early by half of what the turn rate takes to change to it
            // at the speed it is driven with: a base still on the brakes is no reason to begin it
            // earlier.
            let next = &input.legs[self.next + 1];
            let v = ramp(want).abs().min(self.top(next, limits));
            if leg.length - gone < v * v * (next.curvature - k).abs() / (2.0 * limits.a_ang) {
                k = next.curvature;
            }
        }
        // Back onto the leg's line, never farther off its heading than a leg may start.
        let look = self.spot.params.lookahead_m(prev.v);
        let back = (-off * way / look).clamp(-LEG_YAW_TOL_RAD, LEG_YAW_TOL_RAD);
        let bend = k + way * 2.0 * wrap(on + back - pose.theta_rad).sin() / look;
        let v = ramp(want.min(limits.v_max / self.outer(bend)));
        // What the faster wheel has left, and all that the bend takes: the base stays on it.
        let left = |track: f64| 2.0 * (limits.v_max - v.abs()) / track;
        let wheel = self.curve.track_m.map_or(f64::INFINITY, left);
        let most = limits.w_max.min(wheel).max((v * k).abs());
        let w = (v * bend).clamp(-most, most);
        (DiffTwist { v, w }, 0.0)
    }

    /// How much faster than the base its faster wheel goes on a bend of `curvature`.
    fn outer(&self, curvature: f64) -> f64 {
        1.0 + curvature.abs() * self.curve.track_m.unwrap_or(0.0) / 2.0
    }

    /// As fast as `leg` may be driven for itself.
    fn top(&self, leg: &Leg, limits: &Limits) -> f64 {
        let gear = if leg.gear == Gear::Back {
            self.curve.back_mps
        } else {
            f64::INFINITY
        };
        (limits.v_max / self.outer(leg.curvature))
            .min(gear)
            .min(BEND_SHARE * limits.w_max / leg.curvature.abs().max(1e-9))
    }

    /// How fast to go, `gone` along `leg`: no faster than lets the base be as slow as each thing on
    /// the way asks for by the time it is there.
    fn speed(&mut self, input: &ControlInput, limits: &Limits, leg: &Leg, gone: f64) -> f64 {
        let (a, dt) = (limits.a_lin, input.dt);
        // The speed now for `v` in `d` metres, the braking begun `late` seconds from now.
        let by = |v: f64, d: f64, late: f64| {
            let lost = a * late;
            ((lost * lost + v * v + 2.0 * a * d).sqrt() - lost).max(v)
        };
        let (legs, late) = (input.legs, dt + AHEAD_S);
        // With `d` metres clear along a twist: the guard sweeps it to a stop and on for a while,
        // also past the end of the leg.
        let clear = |d: f64| a / 2.0 * ((late * late + 4.0 * CLEAR_SHARE * d / a).sqrt() - late);
        // With as much clear the base may go at the top speed; to slow down takes less.
        let far = limits.v_max * (limits.v_max / a + late) / CLEAR_SHARE;
        let own = self.top(leg, limits);
        let (mut most, mut by_room) = (own, limits.v_max);
        let (mut on, mut i, mut start) = (*leg, self.next, -gone.min(leg.length));
        let mut seen = 0.0;
        'way: loop {
            if let Some(crop) = input.crop {
                let step =
                    crop.res / (1.0 + on.curvature.abs() * input.footprint.circumscribed_m());
                let n = (on.length / step).ceil().max(1.0);
                let first = (-start / on.length * n).max(0.0).floor() as usize;
                for t in (first..=n as usize).map(|k| k as f64 / n) {
                    let d = (start + t * on.length).max(0.0);
                    if d > far {
                        break 'way;
                    }
                    let q = on.at(t);
                    if crop.at_xy(q.x_m, q.y_m).is_none_or(|c| c == NO_INFORMATION) {
                        let near = limits.v_max * seen / self.spot.params.approach_dist_m;
                        most = most.min(clear(seen).min(near));
                        break 'way;
                    }
                    seen = d;
                    if let Some(p) = self.curve.room {
                        let round = self.curve.room_of.unwrap_or(input.footprint);
                        let room = round.room(crop, q, p.open_m);
                        by_room = by_room.min(by(p.speed(room, limits.v_max), d, late));
                    }
                }
            }
            if let Some(crop) = input.crop {
                let past = self.past(&on, crop, input, far);
                let v = clear(past + on.length + start.min(0.0));
                most = most.min(by(v, start.max(0.0), dt));
            }
            start += on.length;
            if start > far {
                break;
            }
            if self.own.is_some() || !joins(legs, i) {
                most = most.min(by(0.0, start, dt));
                break;
            }
            i += 1;
            on = legs[i];
            most = most.min(by(self.top(&on, limits), start, dt));
        }
        self.hold(by_room, dt);
        most.min(self.room_mps).max(self.spot.params.v_min.min(own))
    }

    /// How far `leg`'s twist may be kept up past its end before the outline is on something or the
    /// centre in the inscribed ring, looked at for `most_m`.
    fn past(&self, leg: &Leg, crop: &Grid<u8>, input: &ControlInput, most_m: f64) -> f64 {
        let on = Leg {
            from: leg.to(),
            length: most_m,
            ..*leg
        };
        let fp = spare(input.footprint, crop);
        let mut free = 0.0;
        for t in on.shares(&fp, crop.res) {
            let q = on.at(t);
            // The guard's own two checks: a goal may be nearer to the second than to the first.
            let ring = crop.at_xy(q.x_m, q.y_m).is_some_and(|c| c >= INSCRIBED);
            if ring || fp.first_hit(crop, q.x_m, q.y_m, q.theta_rad).is_some() {
                return free;
            }
            free = t * most_m;
        }
        f64::INFINITY
    }

    /// Take the speed by the room: less at once, more only after a while.
    fn hold(&mut self, now: f64, dt: f64) {
        self.more_s = if now <= self.room_mps {
            0.0
        } else {
            self.more_s + dt
        };
        if now < self.room_mps || self.more_s >= HOLD_S {
            self.room_mps = now;
        }
    }
}

/// Whether leg `i` runs on into the next one without a stop.
fn joins(legs: &[Leg], i: usize) -> bool {
    legs.get(i + 1).is_some_and(|next| {
        let leg = &legs[i];
        let turned = wrap(next.from.theta_rad - leg.to().theta_rad);
        leg.gear != Gear::Turn && leg.gear == next.gear && turned.abs() <= LEG_YAW_TOL_RAD
    })
}

impl RoomSpeed {
    fn speed(&self, room_m: f64, top_mps: f64) -> f64 {
        let open = ((room_m - self.tight_m) / (self.open_m - self.tight_m)).clamp(0.0, 1.0);
        let tight = self.tight_mps.min(top_mps);
        tight + open * (top_mps - tight)
    }
}

impl Controller for CurveFollower {
    fn new_path(&mut self) {
        self.spot.new_path();
    }

    fn note_stopped(&mut self) {
        if self.spot.prev.v != 0.0 {
            self.rolls = self.spot.prev.v.signum();
        }
        self.spot.note_stopped();
    }

    fn done(&self) -> bool {
        self.spot.done()
    }

    fn remaining(&self, pose: Pose2, path: &[(f64, f64)]) -> Vec<(f64, f64)> {
        if !self.on_legs || self.spot.doing == Doing::Begin {
            return self.spot.remaining(pose, path);
        }
        // The legs' points, so as many metres of them are behind.
        let mut gone = self.driven_m.max(0.0);
        for (i, w) in path.windows(2).enumerate() {
            let len = dist(w[0], w[1]);
            if gone < len {
                let t = gone / len;
                let foot = (
                    w[0].0 + t * (w[1].0 - w[0].0),
                    w[0].1 + t * (w[1].1 - w[0].1),
                );
                return std::iter::once(foot)
                    .chain(path[i + 1..].iter().copied())
                    .collect();
            }
            gone -= len;
        }
        path.last().map(|&end| vec![end; 2]).unwrap_or_default()
    }

    fn step<B: Base>(&mut self, base: &B, input: &ControlInput) -> ControlStep {
        self.on_legs = !input.legs.is_empty();
        if !self.on_legs {
            return self.spot.step(base, input);
        }
        if !finite(input.pose) {
            self.note_stopped();
            return ControlStep::default();
        }
        let limits = base.limits();
        let (want, left) = self.aimed(input, &limits);
        let d = (limits.a_lin * input.dt, limits.a_ang * input.dt);
        let spot = &mut self.spot;
        spot.rolls_mps = (spot.rolls_mps - d.0).max(0.0);
        // A limit lowered under way is come down to, not jumped to.
        spot.prev = DiffTwist {
            v: spot.prev.v + (want.v - spot.prev.v).clamp(-d.0, d.0),
            w: spot.prev.w + (want.w - spot.prev.w).clamp(-d.1, d.1),
        };
        spot.turn_to = turn_end(input.pose.theta_rad, left, spot.prev, input.dt, &limits);
        ControlStep {
            cmd: spot.prev,
            ..ControlStep::default()
        }
    }

    fn turning_to(&self) -> Option<f64> {
        self.spot.turning_to()
    }

    fn follows_legs(&self) -> bool {
        true
    }

    fn legs_ahead(&self, pose: Pose2, legs: &[Leg]) -> Vec<Leg> {
        if self.spot.doing == Doing::Begin || self.next >= legs.len() {
            return legs.to_vec();
        }
        if self.done() {
            return Vec::new();
        }
        let leg = self.leg(legs);
        let first = match self.spot.doing {
            Doing::Turn { to, left, .. } if leg.gear == Gear::Turn => {
                Leg::turn(pose, left.unwrap_or(wrap(to - pose.theta_rad)))
            }
            _ => leg.rest(leg.foot((pose.x_m, pose.y_m), self.gone_m).0),
        };
        std::iter::once(first)
            .chain(legs[self.next + 1..].iter().copied())
            .collect()
    }
}

#[cfg(test)]
mod tests;
