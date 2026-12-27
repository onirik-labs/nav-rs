//! Following a path leg by leg, for a base that needs its corners made where they were planned:
//! [`LegFollower`] drives each leg straight, stops at the corner and turns on the spot onto the
//! next one, as [`SpinAStar`](crate::planner::SpinAStar) plans it. Where the outline has room
//! on the whole way round a corner it goes round by regulated pure pursuit, which stops for a turn
//! only at a sharp one ([`FollowParams::rotate_to_heading_rad`]).

use crate::controller::{ControlInput, ControlStep, Controller};
use crate::follow::{
    Base, DiffDriveBase, DiffTwist, FollowParams, Follower, Limits, project_on_segment, ramp,
    turn_end,
};
use crate::footprint::lethal_within;
use crate::guard::{TRIM_MARGIN_RAD, spare, turn_clear};
use crate::planner::{LEG_YAW_TOL_RAD, both_ways};
use crate::{Pose2, wrap};

/// The way round a corner is worked out in steps of this, s, and for no longer than this, s.
const ROUND_DT_S: f64 = 0.1;
const ROUND_MAX_S: f64 = 20.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Doing {
    /// A new path: nothing looked at yet.
    Begin,
    /// Stopping, then turning on the spot onto `to`. `left` is what is left of the turn, signed,
    /// once the base stands and the way round is chosen.
    Turn {
        to: f64,
        left: Option<f64>,
        last: bool,
    },
    Drive,
    /// Round a corner with room about it.
    Corner,
    Done,
}

/// A [`Controller`] that drives a path's legs straight and turns on the spot at its corners,
/// with [`FollowParams`]' speeds, gains and tolerances. It turns the short way round unless the
/// guard would let it turn only the long way.
#[derive(Clone, Debug)]
pub struct LegFollower {
    pub params: FollowParams,
    pub(crate) doing: Doing,
    /// The path's point the leg in hand ends on...
    next: usize,
    /// ...and where it starts: the point before, or where a base pushed off the leg set out again.
    from: (f64, f64),
    /// Drives round the corners with room.
    corner: Follower,
    pub(crate) prev: DiffTwist,
    /// After a stop that was not this controller's: how fast the base may still roll.
    pub(crate) rolls_mps: f64,
    pub(crate) turn_to: Option<f64>,
}

impl LegFollower {
    /// Takes `params` as they are: [`FollowParams::validate`] checks them.
    pub fn new(params: FollowParams) -> Self {
        Self {
            params,
            doing: Doing::Begin,
            next: 0,
            from: (0.0, 0.0),
            corner: Follower::new(params),
            prev: DiffTwist::ZERO,
            rolls_mps: 0.0,
            turn_to: None,
        }
    }

    /// Whether the base may go round the corner at `path[next]` without a stop: it comes onto the
    /// leg after it before that ends, and no occupied cell is where the outline could reach, or
    /// else none under it on the way it will drive, begun at `start` with `v`.
    fn open(
        &self,
        input: &ControlInput,
        limits: &Limits,
        (start, v): (Pose2, f64),
        reach_m: f64,
    ) -> bool {
        let Some(&after) = input.path.get(self.next + 1) else {
            return false;
        };
        let at = input.path[self.next];
        let r = input.footprint.circumscribed_m() + reach_m;
        let seen = |c: &&crate::Grid<u8>| c.cell_of(at.0, at.1).is_some();
        input.crop.filter(seen).is_some_and(|c| {
            dist(at, after) >= 2.0 * reach_m
                && (lethal_within(c, at.0, at.1, r).is_none()
                    || self.goes_round(input, c, limits, start, v))
        })
    }

    /// Drives the corner ahead of time, up to where [`Self::leave_corner`] ends it.
    fn goes_round(
        &self,
        input: &ControlInput,
        crop: &crate::Grid<u8>,
        limits: &Limits,
        start: Pose2,
        v: f64,
    ) -> bool {
        let legs = [self.from, input.path[self.next], input.path[self.next + 1]];
        // The guard sweeps with a margin; so does this.
        let outline = spare(input.footprint, crop);
        let mut corner = Follower::new(self.params);
        corner.set_prev(DiffTwist { v, w: 0.0 });
        let mut at = start;
        for _ in 0..(ROUND_MAX_S / ROUND_DT_S) as usize {
            if outline
                .first_hit(crop, at.x_m, at.y_m, at.theta_rad)
                .is_some()
            {
                return false;
            }
            let look = self.params.lookahead_m(corner.prev().v);
            let (left, on) = onto(legs[1], legs[2], at, look);
            if on || left <= look {
                return on;
            }
            let cost = crop.at_xy(at.x_m, at.y_m).unwrap_or(0);
            let yaw = bearing(legs[1], legs[2]);
            let cmd = corner.step(at, &legs, yaw, cost, limits, ROUND_DT_S);
            // Turned on the spot in the bend, it had better turn at the corner.
            if cmd.v <= 0.0 {
                return false;
            }
            at = DiffDriveBase { limits: *limits }.step(at, cmd, ROUND_DT_S);
        }
        false
    }

    /// Set out for `path[next]` from `from`: a turn first where the leg is off the heading.
    fn set_out(&mut self, pose: Pose2, to: (f64, f64)) {
        // The same point twice is a leg with no heading.
        let none = self.from == to;
        let to = bearing(self.from, to);
        self.doing = if none || wrap(to - pose.theta_rad).abs() <= LEG_YAW_TOL_RAD {
            Doing::Drive
        } else {
            Doing::Turn {
                to,
                left: None,
                last: false,
            }
        };
    }

    /// At the end of the path: the turn onto the goal's heading, if there is one to make.
    pub(crate) fn finish(&mut self, pose: Pose2, goal_yaw: f64) {
        let off = wrap(goal_yaw - pose.theta_rad).abs();
        // A NaN heading compares false: any will do.
        self.doing = if off >= self.params.yaw_tol_rad {
            Doing::Turn {
                to: goal_yaw,
                left: None,
                last: true,
            }
        } else {
            Doing::Done
        };
    }

    /// The twist wanted, before the acceleration limits, and what is left of a turn on the spot.
    fn aimed(&mut self, input: &ControlInput, limits: &Limits) -> (DiffTwist, f64) {
        let (pose, path) = (input.pose, input.path);
        let at = (pose.x_m, pose.y_m);
        if path.is_empty() {
            self.doing = Doing::Done;
        } else if self.doing == Doing::Begin || self.next >= path.len() {
            // One point: a leg from wherever the base stands.
            (self.next, self.from) = if path.len() > 1 {
                (1, path[0])
            } else {
                (0, at)
            };
            self.set_out(pose, path[self.next]);
            if path.len() == 1 && dist(at, path[0]) <= self.params.xy_tol_m {
                self.finish(pose, input.goal_yaw);
            }
        }
        if self.doing == Doing::Corner {
            self.leave_corner(pose, path);
        }
        // Each leg ended starts another or the last turn, so this ends with the path.
        while self.doing == Doing::Drive {
            let to = path[self.next];
            let (left, _) = along(self.from, to, at);
            if left > self.params.v_min * input.dt {
                break;
            }
            if dist(at, to) > self.params.xy_tol_m {
                // Pushed off the leg, or past its end: straight back to the point.
                self.from = at;
                self.set_out(pose, to);
                break;
            }
            if self.next + 1 == path.len() {
                self.finish(pose, input.goal_yaw);
            } else {
                self.next += 1;
                self.from = to;
                self.set_out(pose, path[self.next]);
            }
        }
        match self.doing {
            Doing::Begin | Doing::Done => (DiffTwist::ZERO, 0.0),
            Doing::Corner => self.round_corner(input, limits),
            Doing::Drive => self.drive(input, limits),
            Doing::Turn { to, left, last } => self.turn(input, limits, to, left, last),
        }
    }

    /// Straight along the leg, slowing to stop on its end unless its corner has room.
    fn drive(&mut self, input: &ControlInput, limits: &Limits) -> (DiffTwist, f64) {
        let p = self.params;
        let pose = input.pose;
        let to = input.path[self.next];
        let yaw = bearing(self.from, to);
        if wrap(yaw - pose.theta_rad).abs() > TRIM_MARGIN_RAD {
            return self.turn(input, limits, yaw, None, false);
        }
        let (left, off) = along(self.from, to, (pose.x_m, pose.y_m));
        let reach = p.lookahead_m(limits.v_max);
        let start = if left <= reach {
            (pose, self.prev.v)
        } else {
            let before = Pose2 {
                x_m: to.0 - reach * yaw.cos(),
                y_m: to.1 - reach * yaw.sin(),
                theta_rad: yaw,
            };
            (before, limits.v_max)
        };
        // Farther off nothing hangs on it.
        let open = left <= reach + p.approach_dist_m && self.open(input, limits, start, reach);
        if open && left <= reach {
            self.doing = Doing::Corner;
            self.corner.reset();
            self.corner.set_prev(self.prev);
            return self.round_corner(input, limits);
        }
        let cost_here = input.crop.and_then(|c| c.at_xy(pose.x_m, pose.y_m));
        let mut v = limits.v_max * p.cost_scale(cost_here.unwrap_or(0));
        if !open {
            // As pure pursuit slows for a goal, and no faster than the base may keep to for as
            // long as it takes to stop: the guard sweeps that far.
            v = v
                .min(limits.v_max * left / p.approach_dist_m)
                .min((limits.a_lin * left).sqrt());
        }
        v = v.max(p.v_min);
        // Back onto the leg's line, never farther off its heading than a leg may start.
        let look = p.lookahead_m(self.prev.v);
        let back = (-off / look).clamp(-LEG_YAW_TOL_RAD, LEG_YAW_TOL_RAD);
        let w = 2.0 * v * wrap(yaw + back - pose.theta_rad).sin() / look;
        let w = w.clamp(-limits.w_max, limits.w_max);
        (DiffTwist { v, w }, 0.0)
    }

    /// Stop, then turn on the spot onto `to`.
    pub(crate) fn turn(
        &mut self,
        input: &ControlInput,
        limits: &Limits,
        to: f64,
        left: Option<f64>,
        last: bool,
    ) -> (DiffTwist, f64) {
        self.doing = Doing::Turn { to, left, last };
        if self.prev.v != 0.0 || self.rolls_mps > 0.0 {
            return (DiffTwist::ZERO, 0.0);
        }
        let pose = input.pose;
        let [short, long] = both_ways(pose.theta_rad, to);
        let left = match left {
            // The same way round as before, by the heading now.
            Some(l) if (l - short).abs() > (l - long).abs() => long,
            Some(_) => short,
            None => {
                let crop = input.crop.filter(|_| !input.footprint.is_circle());
                // With some room to spare first, so that the guard lets the whole turn pass.
                let ways = crop.and_then(|c| {
                    [spare(input.footprint, c), input.footprint]
                        .into_iter()
                        .flat_map(|fp| [(fp, short), (fp, long)])
                        .find(|(fp, by)| turn_clear(fp, c, pose, *by, *by))
                });
                ways.map_or(short, |(_, by)| by)
            }
        };
        let tol = if last {
            self.params.yaw_tol_rad
        } else {
            LEG_YAW_TOL_RAD
        };
        if left.abs() < tol {
            self.doing = if last { Doing::Done } else { Doing::Drive };
            return (DiffTwist::ZERO, 0.0);
        }
        self.doing = Doing::Turn {
            to,
            left: Some(left),
            last,
        };
        // The floor of the rate is no reason to go past the limit.
        let w = self.params.turn_rate(left, limits.w_max);
        let w = w.clamp(-limits.w_max, limits.w_max);
        (DiffTwist { v: 0.0, w }, left)
    }

    /// Pure pursuit over the corner's two legs. The twist it gives is ramped already.
    fn round_corner(&mut self, input: &ControlInput, limits: &Limits) -> (DiffTwist, f64) {
        let pose = input.pose;
        let legs = [self.from, input.path[self.next], input.path[self.next + 1]];
        let cost_here = input.crop.and_then(|c| c.at_xy(pose.x_m, pose.y_m));
        let cmd = self.corner.step(
            pose,
            &legs,
            bearing(legs[1], legs[2]),
            cost_here.unwrap_or(0),
            limits,
            input.dt,
        );
        let to = self.corner.turning_to();
        (cmd, to.map_or(0.0, |to| wrap(to - pose.theta_rad)))
    }

    /// Take the leg after the corner once the base is on it, or once what is left of it is short.
    fn leave_corner(&mut self, pose: Pose2, path: &[(f64, f64)]) {
        let Some(&to) = path.get(self.next + 1) else {
            self.doing = Doing::Drive;
            return;
        };
        let from = path[self.next];
        let look = self.params.lookahead_m(self.prev.v);
        let (left, on) = onto(from, to, pose, look);
        if on || left <= look {
            self.next += 1;
            self.from = from;
            self.doing = Doing::Drive;
        }
    }
}

impl Controller for LegFollower {
    fn new_path(&mut self) {
        self.doing = Doing::Begin;
        self.turn_to = None;
    }

    fn note_stopped(&mut self) {
        self.rolls_mps = self.rolls_mps.max(self.prev.v.abs());
        self.prev = DiffTwist::ZERO;
        self.corner.note_stopped();
        self.turn_to = None;
        // What stopped a turn may leave the other way round clear.
        if let Doing::Turn { left, .. } = &mut self.doing {
            *left = None;
        }
    }

    fn done(&self) -> bool {
        self.doing == Doing::Done
    }

    fn remaining(&self, pose: Pose2, path: &[(f64, f64)]) -> Vec<(f64, f64)> {
        if path.len() < 2 {
            return path.to_vec();
        }
        let (next, from) = if self.doing == Doing::Begin || self.next >= path.len() {
            (1, path[0])
        } else {
            (self.next, self.from)
        };
        let (_, foot) = project_on_segment(pose, from, path[next]);
        let mut out = vec![foot];
        out.extend_from_slice(&path[next..]);
        out
    }

    fn step<B: Base>(&mut self, base: &B, input: &ControlInput) -> ControlStep {
        if !finite(input.pose) {
            self.note_stopped();
            return ControlStep::default();
        }
        let limits = base.limits();
        let d = (limits.a_lin * input.dt, limits.a_ang * input.dt);
        let (want, left) = self.aimed(input, &limits);
        self.rolls_mps = (self.rolls_mps - d.0).max(0.0);
        self.prev = ramp(self.prev, want, d, &limits);
        self.turn_to = turn_end(input.pose.theta_rad, left, self.prev, input.dt, &limits);
        ControlStep {
            cmd: self.prev,
            ..ControlStep::default()
        }
    }

    fn turning_to(&self) -> Option<f64> {
        self.turn_to
    }
}

/// Whether `pose` says where the base is. To one that does not every comparison is false, and the
/// leg in hand would count as driven.
pub(crate) fn finite(pose: Pose2) -> bool {
    let Pose2 {
        x_m,
        y_m,
        theta_rad,
    } = pose;
    [x_m, y_m, theta_rad].into_iter().all(f64::is_finite)
}

pub(crate) fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    (b.0 - a.0).hypot(b.1 - a.1)
}

fn bearing(a: (f64, f64), b: (f64, f64)) -> f64 {
    (b.1 - a.1).atan2(b.0 - a.0)
}

/// The metres left of the leg `a`-`b`, and whether the base is on it: past its start, in line.
fn onto(a: (f64, f64), b: (f64, f64), pose: Pose2, look_m: f64) -> (f64, bool) {
    let (left, off) = along(a, b, (pose.x_m, pose.y_m));
    let on = left > 0.0
        && left < dist(a, b)
        && (off / look_m).abs() <= LEG_YAW_TOL_RAD
        && wrap(bearing(a, b) - pose.theta_rad).abs() <= LEG_YAW_TOL_RAD;
    (left, on)
}

/// Of the leg `a`-`b` seen from `p`: the metres left along it, negative past its end, and how far
/// `p` is to its left.
fn along(a: (f64, f64), b: (f64, f64), p: (f64, f64)) -> (f64, f64) {
    let (s, c) = bearing(a, b).sin_cos();
    (
        (b.0 - p.0) * c + (b.1 - p.1) * s,
        (p.1 - a.1) * c - (p.0 - a.0) * s,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Grid;
    use crate::costmap::{CostParams, costmap};
    use crate::follow::DiffDriveBase;
    use crate::footprint::{Footprint, REFERENCE_BOX, REFERENCE_BOX_M};
    use crate::sim::room;
    use crate::test_support::pose;

    const BASE: DiffDriveBase = DiffDriveBase {
        limits: Limits {
            v_max: 0.2,
            w_max: 0.5,
            a_lin: 0.4,
            a_ang: 1.5,
        },
    };

    fn floor(walls: &[(f64, f64, f64, f64)]) -> Grid<u8> {
        let cost = CostParams {
            footprint: REFERENCE_BOX,
            ..CostParams::default()
        };
        costmap(&room(4.0, 0.05, walls), &cost)
    }

    /// The first twist that is not zero, and the target of its turn.
    fn sets_off(
        legs: &mut LegFollower,
        crop: &Grid<u8>,
        at: Pose2,
        path: &[(f64, f64)],
    ) -> (DiffTwist, Option<f64>) {
        let input = ControlInput {
            pose: at,
            path,
            legs: &[],
            goal_yaw: f64::NAN,
            crop: Some(crop),
            movers: &[],
            dt: 0.05,
            footprint: REFERENCE_BOX,
        };
        for _ in 0..12 {
            let cmd = legs.step(&BASE, &input).cmd;
            if !cmd.is_zero() {
                return (cmd, legs.turning_to());
            }
        }
        panic!("it never set off");
    }

    /// A turn of 105 deg goes the short way on open floor, and the other way round a post that
    /// only the short way sweeps, also when the post comes after it began.
    #[test]
    fn a_turn_goes_the_long_way_round_only_where_the_short_one_is_blocked() {
        let (at, path) = (pose(0.0, 0.0, 0.0), [(0.0, 0.0), (-0.3, 1.1)]);
        let to = bearing(path[0], path[1]);
        let c = floor(&[(0.25, 0.35, 0.3, 0.4)]);
        let fp = REFERENCE_BOX;
        assert!(!turn_clear(&fp, &c, at, to, to), "the post blocks it");
        assert!(turn_clear(&fp, &c, at, to - std::f64::consts::TAU, -1.0));
        let mut legs = LegFollower::new(FollowParams::default());
        let (cmd, target) = sets_off(&mut legs, &floor(&[]), at, &path);
        assert!(cmd.v == 0.0 && cmd.w > 0.0, "{cmd:?}");
        assert!(wrap(target.unwrap() - to).abs() < 1e-9);
        legs.note_stopped();
        let (cmd, _) = sets_off(&mut legs, &c, at, &path);
        assert!(cmd.v == 0.0 && cmd.w < 0.0, "{cmd:?}");
    }

    /// A pose that is not finite says nothing of the way driven: the base rests for that tick, and
    /// neither the leg nor the path ends.
    #[test]
    fn a_pose_that_is_not_finite_ends_no_leg() {
        let (c, path) = (floor(&[]), [(0.0, 0.0), (1.0, 0.0)]);
        let mut legs = LegFollower::new(FollowParams::default());
        let mut step = |at: Pose2| {
            let input = ControlInput {
                pose: at,
                path: &path,
                legs: &[],
                goal_yaw: f64::NAN,
                crop: Some(&c),
                movers: &[],
                dt: 0.05,
                footprint: REFERENCE_BOX,
            };
            (legs.step(&BASE, &input).cmd, legs.done())
        };
        let (cmd, _) = step(pose(0.0, 0.0, 0.0));
        assert!(cmd.v > 0.0);
        for lost in [pose(f64::NAN, 0.0, 0.0), pose(0.0, 0.0, f64::INFINITY)] {
            assert_eq!(step(lost), (DiffTwist::ZERO, false));
        }
        let (cmd, _) = step(pose(0.0, 0.0, 0.0));
        assert!(cmd.v > 0.0);
    }

    /// Off its leg's heading by more than 3 deg the base turns on the spot again; by less it
    /// drives. A point given twice is no reason to turn.
    #[test]
    fn it_drives_within_three_degrees_of_the_leg_and_turns_again_past_that() {
        let c = floor(&[]);
        let path = [(0.0, 0.0), (0.0, 0.0), (1.0, 0.0)];
        let mut legs = LegFollower::new(FollowParams::default());
        let (cmd, _) = sets_off(&mut legs, &c, pose(0.0, 0.0, 1.0), &path);
        assert!(cmd.v > 0.0, "{cmd:?}");
        let (cmd, _) = sets_off(&mut legs, &c, pose(0.1, 0.0, 2.9), &path);
        assert!(cmd.v > 0.0 && cmd.w < 0.0, "{cmd:?}");
        legs.note_stopped();
        let (cmd, target) = sets_off(&mut legs, &c, pose(0.1, 0.0, 3.1), &path);
        assert!(cmd.v == 0.0 && cmd.w < 0.0, "{cmd:?}");
        assert!(target.unwrap().abs() < 1e-9);
    }

    /// A thing beside the corner that the outline passes by is no reason to stop; one on the inside
    /// of the bend is.
    #[test]
    fn it_stops_at_a_corner_only_where_the_bend_has_no_room() {
        let path = [(-1.5, 0.0), (0.0, 0.0), (1.4, 0.7)];
        let fp = REFERENCE_BOX;
        let [x_min_m, x_max_m, y_min_m, y_max_m] = REFERENCE_BOX_M;
        let bare = Footprint::Rect {
            x_min_m,
            x_max_m,
            y_min_m,
            y_max_m,
        };
        // Whether it stops, and whether it touches.
        let drives = |walls: &[(f64, f64, f64, f64)]| {
            let c = floor(walls);
            let mut legs = LegFollower::new(FollowParams::default());
            let mut at = pose(-1.5, 0.0, 0.0);
            let (mut fast, mut stops, mut hit) = (false, false, false);
            for _ in 0..600 {
                let input = ControlInput {
                    pose: at,
                    path: &path,
                    legs: &[],
                    goal_yaw: f64::NAN,
                    crop: Some(&c),
                    movers: &[],
                    dt: 0.05,
                    footprint: fp,
                };
                let cmd = legs.step(&BASE, &input).cmd;
                if legs.done() || dist((at.x_m, at.y_m), path[2]) < 0.4 {
                    return (stops, hit);
                }
                fast |= cmd.v > 0.1;
                stops |= fast && cmd.v == 0.0;
                at = BASE.step(at, cmd, 0.05);
                hit |= bare.first_hit(&c, at.x_m, at.y_m, at.theta_rad).is_some();
            }
            panic!("it never got there");
        };
        assert_eq!(drives(&[]), (false, false));
        // Within the outline's reach of the corner, and off the bend.
        let beside = [(0.0, -0.55, 0.1, -0.5)];
        let r = fp.circumscribed_m() + FollowParams::default().lookahead_min_m;
        assert!(lethal_within(&floor(&beside), 0.0, 0.0, r).is_some());
        assert_eq!(drives(&beside), (false, false));
        // The inside of the bend, clear of both legs.
        assert_eq!(drives(&[(-0.1, 0.3, -0.05, 0.35)]), (true, false));
    }

    /// Wherever a post stands beside a corner whose legs and turn have room, the bend it takes has
    /// room too, and it never stops to turn anywhere but at the corner.
    #[test]
    fn no_bend_is_begun_that_it_cannot_drive_to_the_end() {
        let fp = REFERENCE_BOX;
        let (mut bends, mut turns) = (0, 0);
        for (deg, leg) in [(30.0f64, 1.0), (60.0, 1.0), (90.0, 1.0), (90.0, 0.3)] {
            let yaw = deg.to_radians();
            let path = [(-1.2, 0.0), (0.0, 0.0), (leg * yaw.cos(), leg * yaw.sin())];
            for i in 0..120 {
                let (px, py) = (
                    -0.6 + 0.1 * f64::from(i % 12),
                    -0.45 + 0.1 * f64::from(i / 12),
                );
                let c = floor(&[(px, py, px + 0.04, py + 0.04)]);
                let free = |q: Pose2| fp.first_hit(&c, q.x_m, q.y_m, q.theta_rad).is_none();
                let on_legs = (0..=48).all(|k| free(pose(-1.2 + 0.025 * f64::from(k), 0.0, 0.0)))
                    && (0..=20).all(|k| {
                        let d = leg * f64::from(k) / 20.0;
                        free(pose(d * yaw.cos(), d * yaw.sin(), yaw))
                    })
                    && (0..=20).all(|k| free(pose(0.0, 0.0, yaw * f64::from(k) / 20.0)));
                if !on_legs {
                    continue;
                }
                let mut legs = LegFollower::new(FollowParams::default());
                let (mut at, mut fast, mut turned) = (pose(-1.2, 0.0, 0.0), false, false);
                for _ in 0..500 {
                    let input = ControlInput {
                        pose: at,
                        path: &path,
                        legs: &[],
                        goal_yaw: f64::NAN,
                        crop: Some(&c),
                        movers: &[],
                        dt: 0.05,
                        footprint: fp,
                    };
                    let cmd = legs.step(&BASE, &input).cmd;
                    if legs.done() || dist((at.x_m, at.y_m), path[2]) < 0.1 {
                        break;
                    }
                    fast |= cmd.v > 0.1;
                    if fast && cmd.v == 0.0 && cmd.w.abs() > 0.05 {
                        turned = true;
                        let off = dist((at.x_m, at.y_m), path[1]);
                        assert!(
                            off < 0.05,
                            "turns {off} m from the corner: {deg} {leg} {px} {py}"
                        );
                    }
                    at = BASE.step(at, cmd, 0.05);
                    let bare = Footprint::Rect {
                        x_min_m: REFERENCE_BOX_M[0],
                        x_max_m: REFERENCE_BOX_M[1],
                        y_min_m: REFERENCE_BOX_M[2],
                        y_max_m: REFERENCE_BOX_M[3],
                    };
                    let hit = bare.first_hit(&c, at.x_m, at.y_m, at.theta_rad);
                    // A turn a little short of its corner is for the guard to judge.
                    assert!(turned || hit.is_none(), "{deg} {leg} {px} {py}");
                }
                (bends, turns) = (bends + u32::from(!turned), turns + u32::from(turned));
            }
        }
        assert!(bends > 30 && turns > 30, "{bends} {turns}");
    }

    /// Stopped by something else at speed, it lets the base come to rest before it turns.
    #[test]
    fn no_turn_begins_while_the_base_may_still_roll() {
        let c = floor(&[]);
        let mut legs = LegFollower::new(FollowParams::default());
        let input = |path| ControlInput {
            pose: pose(0.0, 0.0, 0.0),
            path,
            legs: &[],
            goal_yaw: f64::NAN,
            crop: Some(&c),
            movers: &[],
            dt: 0.05,
            footprint: REFERENCE_BOX,
        };
        let ahead = [(0.0, 0.0), (1.5, 0.0)];
        let speed = (0..20)
            .map(|_| legs.step(&BASE, &input(&ahead)).cmd.v)
            .last();
        assert!(speed.unwrap() > 0.19);
        legs.note_stopped();
        legs.new_path();
        let left = [(0.0, 0.0), (0.0, 1.5)];
        let rests = (0..100).take_while(|_| legs.step(&BASE, &input(&left)).cmd.is_zero());
        // 0.2 m/s at 0.4 m/s2.
        assert!((10..=11).contains(&rests.count()));
    }
}
