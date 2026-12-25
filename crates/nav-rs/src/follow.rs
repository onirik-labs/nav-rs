//! Path following for a base behind a small [`Base`] trait: regulated pure pursuit for the
//! diff-drive one, with a turn in place toward the path at the start and onto the goal's heading
//! at the end. A legged base implements [`Base`] and keeps the rest.

use crate::check::{non_negative, positive};
use crate::costmap::INSCRIBED;
use crate::guard::SPIN_V_EPS;
use crate::{Pose2, wrap};
use std::f64::consts::PI;

/// A diff-drive body twist: `v` m/s forward, `w` rad/s CCW.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DiffTwist {
    pub v: f64,
    pub w: f64,
}

impl From<DiffTwist> for crate::Twist2 {
    /// A diff-drive base has no sideways speed.
    fn from(t: DiffTwist) -> Self {
        Self {
            vx: t.v,
            vy: 0.0,
            wz: t.w,
        }
    }
}

impl DiffTwist {
    pub const ZERO: Self = Self { v: 0.0, w: 0.0 };

    pub fn is_zero(&self) -> bool {
        self.v == 0.0 && self.w == 0.0
    }
}

/// The base's speed and acceleration limits: the follower's caps and the guard's stop time.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct Limits {
    pub v_max: f64,
    pub w_max: f64,
    /// m/s^2, both ways.
    pub a_lin: f64,
    /// rad/s^2, both ways.
    pub a_ang: f64,
}

impl Default for Limits {
    /// A small indoor base's accelerations, at a cautious top speed.
    fn default() -> Self {
        Self {
            v_max: 0.30,
            w_max: 0.8,
            a_lin: 0.8,
            a_ang: 3.0,
        }
    }
}

impl Limits {
    /// Refuse limits the follower and the guard cannot use.
    pub fn validate(&self) -> Result<(), String> {
        positive(&[
            ("v_max", self.v_max),
            ("w_max", self.w_max),
            ("a_lin", self.a_lin),
            ("a_ang", self.a_ang),
        ])
    }
}

/// `want`, inside the speed limits and one `dt_s` ramp (`d`: m/s and rad/s) from `prev`: the
/// follower's step and every MPPI rollout step.
pub(crate) fn ramp(prev: DiffTwist, want: DiffTwist, d: (f64, f64), lim: &Limits) -> DiffTwist {
    DiffTwist {
        v: (prev.v + (want.v - prev.v).clamp(-d.0, d.0)).clamp(-lim.v_max, lim.v_max),
        w: (prev.w + (want.w - prev.w).clamp(-d.1, d.1)).clamp(-lim.w_max, lim.w_max),
    }
}

/// What the follower and the guard need to know about the body that moves. Its footprint is
/// not here: it is the cost model's (`CostParams::footprint`), which the guard is handed too.
pub trait Base {
    fn limits(&self) -> Limits;
    /// The pose after holding `cmd` for `dt` from `pose`. The guard judges a box between its
    /// samples on the occupied cells `cmd` can reach, so it takes `step` to be deterministic and
    /// no faster than the twist (speed at most |v|, yaw rate at most |w|); each sample pose is
    /// judged against the whole crop whatever `step` does.
    fn step(&self, pose: Pose2, cmd: DiffTwist, dt: f64) -> Pose2;
    /// Seconds to brake from `cmd` to rest at the limits. NaN when there is no such time
    /// (an acceleration limit that is not a positive number): the guard stops a command it
    /// cannot sweep that far ([`StopReason::Unsweepable`](crate::guard::StopReason::Unsweepable)).
    fn stop_time(&self, cmd: DiffTwist) -> f64;
}

/// A differential drive: a unicycle with acceleration limits.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct DiffDriveBase {
    pub limits: Limits,
}

impl Base for DiffDriveBase {
    fn limits(&self) -> Limits {
        self.limits
    }

    fn step(&self, p: Pose2, cmd: DiffTwist, dt: f64) -> Pose2 {
        // Exact arc integration; a straight line when the turn rate vanishes.
        let th = p.theta_rad;
        let (x, y) = if cmd.w.abs() < 1e-9 {
            (p.x_m + cmd.v * dt * th.cos(), p.y_m + cmd.v * dt * th.sin())
        } else {
            let r = cmd.v / cmd.w;
            let th2 = th + cmd.w * dt;
            (
                p.x_m + r * (th2.sin() - th.sin()),
                p.y_m - r * (th2.cos() - th.cos()),
            )
        };
        Pose2 {
            x_m: x,
            y_m: y,
            theta_rad: wrap(th + cmd.w * dt),
        }
    }

    fn stop_time(&self, cmd: DiffTwist) -> f64 {
        let Limits { a_lin, a_ang, .. } = self.limits;
        // `max` drops a negative or NaN term: limits that brake nothing give no stop time.
        if !(a_lin > 0.0 && a_ang > 0.0) {
            return f64::NAN;
        }
        (cmd.v.abs() / a_lin).max(cmd.w.abs() / a_ang)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct FollowParams {
    pub v_min: f64,
    /// The turn rate floor in place: below it a servo base stalls short of the heading.
    pub w_min_rot: f64,
    /// Turn-in-place gain, 1/s.
    pub k_rot: f64,
    pub lookahead_min_m: f64,
    pub lookahead_max_m: f64,
    /// Lookahead = speed * this, clamped.
    pub lookahead_time_s: f64,
    /// Turn in place when the carrot is further off the nose than this...
    pub rotate_to_heading_rad: f64,
    /// ...until it is within this.
    pub aligned_rad: f64,
    /// Curvature regulation: a tighter turn than this radius scales the speed down.
    pub min_turn_radius_m: f64,
    /// Cost regulation: above this cost under the robot the speed scales down...
    pub cost_slow_start: u8,
    /// ...to this fraction at the inscribed cost.
    pub cost_slow_min_frac: f64,
    /// Slow linearly within this of the goal.
    pub approach_dist_m: f64,
    pub xy_tol_m: f64,
    pub yaw_tol_rad: f64,
}

impl Default for FollowParams {
    fn default() -> Self {
        Self {
            v_min: 0.04,
            w_min_rot: 0.12,
            k_rot: 1.5,
            lookahead_min_m: 0.30,
            lookahead_max_m: 0.80,
            lookahead_time_s: 1.5,
            rotate_to_heading_rad: 0.6,
            aligned_rad: 0.15,
            min_turn_radius_m: 0.6,
            cost_slow_start: 120,
            cost_slow_min_frac: 0.4,
            approach_dist_m: 0.5,
            xy_tol_m: 0.08,
            yaw_tol_rad: 5f64.to_radians(),
        }
    }
}

impl FollowParams {
    /// Refuse a set the follower cannot run.
    pub fn validate(&self) -> Result<(), String> {
        non_negative(&[
            ("v_min", self.v_min),
            ("w_min_rot", self.w_min_rot),
            ("lookahead_time_s", self.lookahead_time_s),
            ("min_turn_radius_m", self.min_turn_radius_m),
            ("approach_dist_m", self.approach_dist_m),
        ])?;
        positive(&[
            ("k_rot", self.k_rot),
            ("xy_tol_m", self.xy_tol_m),
            ("yaw_tol_rad", self.yaw_tol_rad),
        ])?;
        let (lo, hi) = (self.lookahead_min_m, self.lookahead_max_m);
        if !(0.0 < lo && lo <= hi && hi.is_finite()) {
            return Err(format!(
                "lookahead_min_m {lo} and lookahead_max_m {hi} must be finite and hold \
                 0 < min <= max"
            ));
        }
        let (aligned, rotate) = (self.aligned_rad, self.rotate_to_heading_rad);
        if !(0.0 < aligned && aligned <= rotate && rotate <= PI) {
            return Err(format!(
                "aligned_rad {aligned} and rotate_to_heading_rad {rotate} must hold \
                 0 < aligned <= rotate <= pi"
            ));
        }
        if !(0.0..=1.0).contains(&self.cost_slow_min_frac) {
            return Err(format!(
                "cost_slow_min_frac {} must be finite and in 0..=1",
                self.cost_slow_min_frac
            ));
        }
        Ok(())
    }

    /// The carrot's distance at speed `v`.
    pub(crate) fn lookahead_m(&self, v: f64) -> f64 {
        (v.abs() * self.lookahead_time_s).clamp(self.lookahead_min_m, self.lookahead_max_m)
    }

    /// What the speed is scaled by with this cost under the robot.
    pub(crate) fn cost_scale(&self, cost_here: u8) -> f64 {
        if cost_here > self.cost_slow_start && cost_here < INSCRIBED {
            let f = f64::from(cost_here - self.cost_slow_start)
                / f64::from(INSCRIBED - 1 - self.cost_slow_start).max(1.0);
            1.0 - f.min(1.0) * (1.0 - self.cost_slow_min_frac)
        } else {
            1.0
        }
    }

    /// The rate of a turn in place with `err` left of it.
    pub(crate) fn turn_rate(&self, err: f64, w_max: f64) -> f64 {
        let w = (self.k_rot * err).clamp(-w_max, w_max);
        if w.abs() < self.w_min_rot {
            self.w_min_rot.copysign(err)
        } else {
            w
        }
    }
}

/// Where the turn in place `cmd` stops, `by` left of it (signed), from heading `theta`: what the
/// guard sweeps a blocked turn to. `None` for a twist the guard does not judge as a turn in
/// place. The target is always ahead of its turn: one behind is swept the long way round. Winding
/// down (to rest, or reversing), or faster than `by` allows, the turn runs on as far as this tick
/// and braking take it.
pub(crate) fn turn_end(
    theta: f64,
    by: f64,
    cmd: DiffTwist,
    dt: f64,
    limits: &Limits,
) -> Option<f64> {
    let DiffTwist { v, w } = cmd;
    if v.abs() >= SPIN_V_EPS || w == 0.0 {
        return None;
    }
    let brake = (w.abs() * dt + w * w / (2.0 * limits.a_ang.max(1e-9))).copysign(w);
    let by = if by * w > 0.0 && by.abs() > brake.abs() {
        by
    } else {
        brake
    };
    Some(wrap(theta + by))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Turning in place toward the path.
    Align,
    Track,
    /// At the goal's position, turning onto its heading.
    FinalTurn,
    Done,
}

/// Two legs of a folded path this much apart are one place to stand on.
const FOLD_EPS_M: f64 = 0.01;

/// Pure pursuit with its progress along one path. [`Follower::reset`] on a new path.
#[derive(Clone, Debug)]
pub struct Follower {
    pub params: FollowParams,
    phase: Phase,
    /// Index of the path segment the robot was last projected onto (monotone).
    seg: usize,
    prev: DiffTwist,
    /// Where the last step's twist, a turn in place, stops; `None` for any other twist.
    turn_to: Option<f64>,
}

impl Follower {
    /// Takes `params` as they are: [`FollowParams::validate`] checks them.
    pub fn new(params: FollowParams) -> Self {
        Self {
            params,
            phase: Phase::Align,
            seg: 0,
            prev: DiffTwist::ZERO,
            turn_to: None,
        }
    }

    /// A new path: start over at its first segment, aligning first. The speed carries on.
    pub fn reset(&mut self) {
        self.phase = Phase::Align;
        self.seg = 0;
        self.turn_to = None;
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Where the turn in place the last step commanded stops: what the guard sweeps a blocked
    /// turn to. Read off that twist, not the phase: the opening or a mid-path alignment stops on
    /// the carrot's bearing, the final turn on the goal's heading, and a turn the acceleration
    /// limit is still winding down where its braking ends. `None` for any other twist (a
    /// standstill, a twist with forward speed) and after a new path or a stop.
    pub fn turning_to(&self) -> Option<f64> {
        self.turn_to
    }

    /// The path still ahead: the robot's projection onto its current segment, then the rest.
    /// What a blocked-path check must judge; the part behind the robot no longer matters.
    pub fn remaining(&self, pose: Pose2, path: &[(f64, f64)]) -> Vec<(f64, f64)> {
        if path.len() < 2 {
            return path.to_vec();
        }
        let i = self.seg_on(path);
        let (_, foot) = project_on_segment(pose, path[i], path[i + 1]);
        let mut out = vec![foot];
        out.extend_from_slice(&path[i + 1..]);
        out
    }

    /// The carrot's bearing off the heading and its distance, the projection advanced.
    fn bearing(
        &mut self,
        pose: Pose2,
        path: &[(f64, f64)],
        goal: (f64, f64),
        dist_goal: f64,
    ) -> (f64, f64) {
        let p = self.params;
        if path.len() < 2 {
            let a = wrap((goal.1 - pose.y_m).atan2(goal.0 - pose.x_m) - pose.theta_rad);
            return (a, dist_goal);
        }
        let (seg, t) = self.project(pose, path);
        let c = Self::carrot(path, seg, t, p.lookahead_m(self.prev.v));
        let a = wrap((c.1 - pose.y_m).atan2(c.0 - pose.x_m) - pose.theta_rad);
        (a, (c.0 - pose.x_m).hypot(c.1 - pose.y_m))
    }

    /// Whether [`Phase::Align`] would turn in place here: aligning, the carrot more than
    /// `aligned_rad` off the heading. The phase is left as it is.
    pub(crate) fn would_align(&mut self, pose: Pose2, path: &[(f64, f64)]) -> bool {
        self.phase == Phase::Align
            && self.carrot_bearing(pose, path).abs() > self.params.aligned_rad
    }

    /// The carrot's bearing off the heading, signed, the projection advanced: what
    /// [`Phase::Align`] turns on. 0 on an empty path.
    pub(crate) fn carrot_bearing(&mut self, pose: Pose2, path: &[(f64, f64)]) -> f64 {
        let Some(&goal) = path.last() else {
            return 0.0;
        };
        let dist_goal = (goal.0 - pose.x_m).hypot(goal.1 - pose.y_m);
        self.bearing(pose, path, goal, dist_goal).0
    }

    /// Tell the follower the base was stopped by someone else (the guard, a blocked path).
    pub fn note_stopped(&mut self) {
        self.prev = DiffTwist::ZERO;
        self.turn_to = None;
    }

    /// Advance the projection onto `path` (a monotone search, as [`Follower::step`] does) and
    /// return it: the segment and the fraction along it. For a controller that only borrows it.
    pub(crate) fn track(&mut self, pose: Pose2, path: &[(f64, f64)]) -> (usize, f64) {
        if path.len() < 2 {
            return (0, 0.0);
        }
        self.project(pose, path)
    }

    pub(crate) fn prev(&self) -> DiffTwist {
        self.prev
    }

    /// The twist the base is taken to be at: another controller drove the last step.
    pub(crate) fn set_prev(&mut self, t: DiffTwist) {
        self.prev = t;
    }

    /// The segment of `path` (two points or more) the projection is on: from the start of a path
    /// shorter than the one followed, handed over without `reset`.
    fn seg_on(&self, path: &[(f64, f64)]) -> usize {
        if self.seg + 1 < path.len() {
            self.seg
        } else {
            0
        }
    }

    /// The point `along` metres down the path from the robot's projection onto it.
    fn project(&mut self, pose: Pose2, path: &[(f64, f64)]) -> (usize, f64) {
        // Both callers pass two points or more.
        let seg = self.seg_on(path);
        // Search forward only, a few segments: the projection must not jump back onto a part of
        // the path that loops near the robot.
        let mut best = (seg, 0.0, f64::INFINITY);
        let fold = self.params.lookahead_min_m;
        for i in seg..(seg + 8).min(path.len() - 1) {
            let (t, foot) = project_on_segment(pose, path[i], path[i + 1]);
            let d = (foot.0 - pose.x_m).hypot(foot.1 - pose.y_m);
            // Where the path folds back over itself (a lead-out's turn) both legs are as near:
            // within a lookahead of the first's end, the next one is the one ahead.
            let (a, b) = (path[best.0], path[best.0 + 1]);
            let left = (1.0 - best.1) * (b.0 - a.0).hypot(b.1 - a.1);
            let folds = i == best.0 + 1 && d <= best.2 + FOLD_EPS_M && left < fold;
            if d < best.2 || folds {
                best = (i, t, d);
            }
        }
        self.seg = best.0;
        (best.0, best.1)
    }

    fn carrot(path: &[(f64, f64)], seg: usize, t: f64, along: f64) -> (f64, f64) {
        let (a, b) = (path[seg], path[seg + 1]);
        let mut left = along + t * (b.0 - a.0).hypot(b.1 - a.1);
        for i in seg..path.len() - 1 {
            let (a, b) = (path[i], path[i + 1]);
            let l = (b.0 - a.0).hypot(b.1 - a.1);
            if left <= l && l > 0.0 {
                let f = left / l;
                return (a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1));
            }
            left -= l;
        }
        path[path.len() - 1]
    }

    /// One control step. `cost_here` is the cost under the robot (0 unknown to the caller).
    #[must_use]
    pub fn step(
        &mut self,
        pose: Pose2,
        path: &[(f64, f64)],
        goal_yaw: f64,
        cost_here: u8,
        limits: &Limits,
        dt: f64,
    ) -> DiffTwist {
        let (want, aim) = self.aimed(pose, path, goal_yaw, cost_here, limits);
        // Acceleration limits, both ways, so the command is one the base can follow.
        let d = (limits.a_lin * dt, limits.a_ang * dt);
        self.prev = ramp(self.prev, want, d, limits);
        let by = aim.map_or(0.0, |a| wrap(a - pose.theta_rad));
        self.turn_to = turn_end(pose.theta_rad, by, self.prev, dt, limits);
        self.prev
    }

    #[cfg(test)]
    fn command(
        &mut self,
        pose: Pose2,
        path: &[(f64, f64)],
        goal_yaw: f64,
        cost_here: u8,
        limits: &Limits,
    ) -> DiffTwist {
        self.aimed(pose, path, goal_yaw, cost_here, limits).0
    }

    /// The twist wanted, before the acceleration limits, and where it stops if it turns in place.
    fn aimed(
        &mut self,
        pose: Pose2,
        path: &[(f64, f64)],
        goal_yaw: f64,
        cost_here: u8,
        limits: &Limits,
    ) -> (DiffTwist, Option<f64>) {
        let p = self.params;
        let Some(&goal) = path.last() else {
            self.phase = Phase::Done;
            return (DiffTwist::ZERO, None);
        };
        if self.phase == Phase::Done {
            return (DiffTwist::ZERO, None);
        }
        let dist_goal = (goal.0 - pose.x_m).hypot(goal.1 - pose.y_m);
        if self.phase != Phase::FinalTurn && dist_goal < p.xy_tol_m {
            self.phase = Phase::FinalTurn;
        }
        if self.phase == Phase::FinalTurn {
            let err = wrap(goal_yaw - pose.theta_rad);
            if err.abs() < p.yaw_tol_rad {
                self.phase = Phase::Done;
                return (DiffTwist::ZERO, None);
            }
            let w = p.turn_rate(err, limits.w_max);
            return (DiffTwist { v: 0.0, w }, Some(goal_yaw));
        }
        let (alpha, l) = self.bearing(pose, path, goal, dist_goal);
        if alpha.abs() > p.rotate_to_heading_rad {
            self.phase = Phase::Align;
        }
        if self.phase == Phase::Align {
            if alpha.abs() > p.aligned_rad {
                // It stops `aligned_rad` short of the carrot's bearing: the bearing bounds it.
                let w = p.turn_rate(alpha, limits.w_max);
                return (DiffTwist { v: 0.0, w }, Some(wrap(pose.theta_rad + alpha)));
            }
            self.phase = Phase::Track;
        }
        let curvature = 2.0 * alpha.sin() / l.max(1e-3);
        let mut v = limits.v_max;
        if curvature.abs() * p.min_turn_radius_m > 1.0 {
            v /= curvature.abs() * p.min_turn_radius_m;
        }
        v *= p.cost_scale(cost_here);
        if dist_goal < p.approach_dist_m {
            v *= dist_goal / p.approach_dist_m;
        }
        v = v.max(p.v_min);
        let mut w = v * curvature;
        if w.abs() > limits.w_max {
            w = limits.w_max.copysign(w);
            v = limits.w_max / curvature.abs();
        }
        (DiffTwist { v, w }, None)
    }
}

/// The foot of `pose` on segment `a`-`b`: its fraction along the segment, and the point.
pub(crate) fn project_on_segment(pose: Pose2, a: (f64, f64), b: (f64, f64)) -> (f64, (f64, f64)) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 {
        (((pose.x_m - a.0) * dx + (pose.y_m - a.1) * dy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (t, (a.0 + t * dx, a.1 + t * dy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::base;

    #[test]
    fn a_diff_twist_is_a_planar_twist_with_no_sideways_speed() {
        let t: crate::Twist2 = DiffTwist { v: 0.3, w: -0.5 }.into();
        assert_eq!(t, crate::Twist2::new(0.3, 0.0, -0.5));
    }

    /// Drive the follower in a kinematic loop at 20 Hz; the final pose and the time it took.
    fn drive(path: &[(f64, f64)], goal_yaw: f64, start: Pose2) -> (Pose2, f64, Follower) {
        let b = base();
        let mut f = Follower::new(FollowParams::default());
        let mut pose = start;
        let dt = 0.05;
        let mut t = 0.0;
        while !f.done() && t < 120.0 {
            let cmd = f.step(pose, path, goal_yaw, 0, &b.limits, dt);
            pose = b.step(pose, cmd, dt);
            t += dt;
        }
        (pose, t, f)
    }

    #[test]
    fn a_straight_path_is_driven_to_its_end_and_heading() {
        let path = [(0.0, 0.0), (3.0, 0.0)];
        let (end, t, f) = drive(&path, std::f64::consts::FRAC_PI_2, Pose2::default());
        assert!(f.done(), "not done after {t} s at {end:?}");
        assert!((end.x_m - 3.0).hypot(end.y_m) < 0.08, "{end:?}");
        assert!(wrap(end.theta_rad - std::f64::consts::FRAC_PI_2).abs() < 5f64.to_radians());
        // 3 m at 0.3 m/s is 10 s; the approach slowdown and the final turn add a few.
        assert!(t < 20.0, "{t} s");
    }

    #[test]
    fn a_path_behind_the_robot_is_turned_to_first() {
        let path = [(0.0, 0.0), (-2.0, 0.0)];
        let b = base();
        let mut f = Follower::new(FollowParams::default());
        let cmd = f.step(Pose2::default(), &path, 0.0, 0, &b.limits, 0.05);
        assert_eq!(cmd.v, 0.0);
        assert!(cmd.w.abs() > 0.0);
        assert_eq!(f.phase(), Phase::Align);
        let (end, _, f) = drive(&path, 0.0, Pose2::default());
        assert!(f.done());
        assert!((end.x_m + 2.0).hypot(end.y_m) < 0.08, "{end:?}");
    }

    /// A quarter circle of radius 1.5 m, as a dense polyline; the robot must stay on it.
    #[test]
    fn a_curved_path_is_tracked_within_a_few_centimetres() {
        let r = 1.5;
        let path: Vec<(f64, f64)> = (0..=60)
            .map(|k| {
                let a = k as f64 / 60.0 * std::f64::consts::FRAC_PI_2;
                (r * a.sin(), r * (1.0 - a.cos()))
            })
            .collect();
        let b = base();
        let mut f = Follower::new(FollowParams::default());
        let mut pose = Pose2::default();
        let mut worst: f64 = 0.0;
        for _ in 0..2400 {
            if f.done() {
                break;
            }
            let cmd = f.step(pose, &path, std::f64::consts::FRAC_PI_2, 0, &b.limits, 0.05);
            pose = b.step(pose, cmd, 0.05);
            let off = ((pose.x_m).hypot(pose.y_m - r) - r).abs();
            worst = worst.max(off);
        }
        assert!(f.done(), "{pose:?}");
        assert!((pose.x_m - r).hypot(pose.y_m - r) < 0.08, "{pose:?}");
        // Pure pursuit cuts inside a curve by about L^2 / 2R: 0.45^2 / 3 = 0.07 m.
        assert!(worst < 0.10, "strayed {worst} m off the arc");
    }

    /// Tracking, then the path swings behind (a new plan, a hairpin): turn in place, not an arc.
    #[test]
    fn a_carrot_far_off_the_nose_mid_path_turns_in_place_again() {
        let mut f = Follower::new(FollowParams::default());
        f.phase = Phase::Track;
        let cmd = f.command(
            Pose2::default(),
            &[(0.0, 0.0), (0.0, 1.0)],
            0.0,
            0,
            &Limits::default(),
        );
        assert_eq!(cmd.v, 0.0, "{cmd:?}");
        assert!(cmd.w > 0.0);
        assert_eq!(f.phase(), Phase::Align);
    }

    #[test]
    fn a_tight_turn_and_high_cost_both_slow_the_base() {
        let mut f = Follower::new(FollowParams::default());
        f.phase = Phase::Track;
        let straight = f.command(
            Pose2::default(),
            &[(0.0, 0.0), (3.0, 0.0)],
            0.0,
            0,
            &Limits::default(),
        );
        assert!((straight.v - 0.30).abs() < 1e-9);
        let mut f = Follower::new(FollowParams::default());
        f.phase = Phase::Track;
        let costly = f.command(
            Pose2::default(),
            &[(0.0, 0.0), (3.0, 0.0)],
            0.0,
            230,
            &Limits::default(),
        );
        assert!(costly.v < 0.2 && costly.v > 0.1, "{costly:?}");
        let mut f = Follower::new(FollowParams::default());
        f.phase = Phase::Track;
        // The carrot 0.3 m out and 0.15 m left: curvature 2 sin(a) / l = 2.98, radius 0.34 m.
        let tight = f.command(
            Pose2::default(),
            &[(0.0, 0.0), (0.26, 0.15), (3.0, 0.15)],
            0.0,
            0,
            &Limits::default(),
        );
        assert!(tight.v < 0.2, "{tight:?}");
        assert!(tight.w > 0.0);
    }

    #[test]
    fn the_diff_drive_integrates_an_arc_exactly() {
        let b = base();
        // Half a turn on a 1 m radius: v = 0.5, w = 0.5, t = 2 pi.
        let p = b.step(
            Pose2::default(),
            DiffTwist { v: 0.5, w: 0.5 },
            std::f64::consts::TAU,
        );
        assert!(p.x_m.abs() < 1e-9 && (p.y_m - 2.0).abs() < 1e-9, "{p:?}");
        assert!((b.stop_time(DiffTwist { v: 0.4, w: 0.3 }) - 0.5).abs() < 1e-12);
    }

    /// The opening turn reports the carrot's bearing, the heading it stops short of, while it
    /// turns in place, and nothing once it drives.
    #[test]
    fn an_opening_turn_reports_the_carrot_bearing_until_it_drives() {
        use std::f64::consts::FRAC_PI_2;
        let b = base();
        let mut f = Follower::new(FollowParams::default());
        let path = [(0.0, 0.0), (0.0, 2.0)];
        let mut pose = Pose2::default();
        let mut cmd = f.step(pose, &path, FRAC_PI_2, 0, &b.limits, 0.05);
        assert!(cmd.v == 0.0 && cmd.w > 0.0, "{cmd:?}");
        // The carrot 0.3 m up the path, square to the nose.
        let to = f.turning_to().expect("an opening turn");
        assert!((to - FRAC_PI_2).abs() < 1e-9, "{to}");
        for _ in 0..200 {
            pose = b.step(pose, cmd, 0.05);
            cmd = f.step(pose, &path, FRAC_PI_2, 0, &b.limits, 0.05);
            if cmd.v > 0.0 {
                break;
            }
            assert!(f.turning_to().is_some(), "{pose:?}");
        }
        assert!(cmd.v > 0.0, "never drove");
        assert_eq!(f.turning_to(), None);
        // A stop, or a new path, before the next step leaves no target either.
        let mut g = Follower::new(FollowParams::default());
        let cmd = g.step(Pose2::default(), &path, FRAC_PI_2, 0, &b.limits, 0.05);
        assert!(cmd.v == 0.0 && cmd.w > 0.0, "{cmd:?}");
        g.note_stopped();
        assert_eq!(g.turning_to(), None);
        let cmd = g.step(Pose2::default(), &path, FRAC_PI_2, 0, &b.limits, 0.05);
        assert!(cmd.v == 0.0 && cmd.w > 0.0, "{cmd:?}");
        g.reset();
        assert_eq!(g.turning_to(), None);
    }

    /// At a slow 0.5 rad/s^2 the final turn winds down over ticks after it is done: each reports
    /// where its braking ends, a little ahead the way it turns; at rest, nothing, for good.
    #[test]
    fn a_final_turn_winds_down_ahead_then_reports_nothing() {
        let b = DiffDriveBase {
            limits: Limits {
                a_ang: 0.5,
                ..Limits::default()
            },
        };
        let mut f = Follower::new(FollowParams::default());
        let path = [(0.0, 0.0), (0.01, 0.0)];
        let mut pose = Pose2::default();
        let (mut wind_down, mut rest) = (0, 0);
        for n in 0..400 {
            let cmd = f.step(pose, &path, 0.6, 0, &b.limits, 0.05);
            let to = f.turning_to();
            if n == 0 {
                assert_eq!(to, Some(0.6));
            }
            if !f.done() {
                // The goal's heading, or past it where braking from this speed ends.
                let past = wrap(to.expect("turning") - 0.6);
                assert!(cmd.v == 0.0 && cmd.w > 0.0 && past >= 0.0, "{cmd:?} {past}");
            } else if !cmd.is_zero() {
                wind_down += 1;
                let ahead = wrap(to.expect("winding down") - pose.theta_rad);
                assert!(ahead > 0.0 && ahead < 0.05, "{ahead}");
            } else {
                rest += 1;
                assert_eq!(to, None, "{pose:?}");
            }
            pose = b.step(pose, cmd, 0.05);
        }
        assert!(wind_down >= 2 && rest > 100, "{wind_down} {rest}");
    }

    /// At 0.8 rad/s 0.1 rad short of the goal, braking at 0.5 rad/s^2, the turn runs on past
    /// the goal: the target is where braking ends (0.5 + 0.039 + 0.601), and the turn stays short
    /// of it.
    #[test]
    fn a_turn_too_fast_to_stop_on_its_goal_reports_where_braking_ends() {
        let limits = Limits {
            a_ang: 0.5,
            ..Limits::default()
        };
        let b = DiffDriveBase { limits };
        let mut f = Follower::new(FollowParams::default());
        f.prev = DiffTwist { v: 0.0, w: 0.8 };
        let path = [(0.0, 0.0), (0.01, 0.0)];
        let mut pose = Pose2 {
            theta_rad: 0.5,
            ..Pose2::default()
        };
        let mut cmd = f.step(pose, &path, 0.6, 0, &limits, 0.05);
        let to = f.turning_to().expect("turning");
        assert!((to - 1.14).abs() < 0.01, "{to}");
        let mut furthest = pose.theta_rad;
        for _ in 0..200 {
            if cmd.w <= 0.0 {
                break;
            }
            pose = b.step(pose, cmd, 0.05);
            furthest = furthest.max(pose.theta_rad);
            cmd = f.step(pose, &path, 0.6, 0, &limits, 0.05);
        }
        assert!(furthest > 0.9 && furthest <= to, "{furthest} {to}");
    }

    /// Handed the final turn still spinning the other way (0.3 rad/s clockwise, 0.1 rad short
    /// of the goal anticlockwise): this tick only brakes, so its target is where that braking
    /// ends, 0.5 - 0.0075 - 0.00375, ahead of the twist and not the goal behind it.
    #[test]
    fn a_turn_still_braking_the_other_way_reports_where_that_ends() {
        let limits = Limits::default();
        let mut f = Follower::new(FollowParams::default());
        f.prev = DiffTwist { v: 0.0, w: -0.3 };
        let path = [(0.0, 0.0), (0.01, 0.0)];
        let pose = Pose2 {
            theta_rad: 0.5,
            ..Pose2::default()
        };
        let cmd = f.step(pose, &path, 0.6, 0, &limits, 0.05);
        assert!((cmd.w + 0.15).abs() < 1e-9, "{cmd:?}");
        let to = f.turning_to().expect("turning");
        assert!((to - 0.48875).abs() < 1e-9, "{to}");
    }

    /// The opening turn's target is the carrot's bearing, whatever heading the goal asks for.
    #[test]
    fn an_opening_turn_aims_at_the_carrot_not_the_goal_heading() {
        use std::f64::consts::FRAC_PI_2;
        let b = base();
        let path = [(0.0, 0.0), (0.0, 2.0)];
        for goal_yaw in [0.0, -FRAC_PI_2] {
            let mut f = Follower::new(FollowParams::default());
            let mut pose = Pose2::default();
            for _ in 0..5 {
                let cmd = f.step(pose, &path, goal_yaw, 0, &b.limits, 0.05);
                assert!(cmd.v == 0.0 && cmd.w > 0.0, "{cmd:?}");
                let to = f.turning_to().expect("an opening turn");
                assert!((to - FRAC_PI_2).abs() < 1e-6, "goal {goal_yaw}: {to}");
                pose = b.step(pose, cmd, 0.05);
            }
        }
    }

    /// A caller that hands over a shorter path without `reset` gets a command, not a panic: the
    /// projection's segment is held inside the new path.
    #[test]
    fn a_shorter_path_without_a_reset_is_followed_from_its_start() {
        use crate::test_support::pose;
        let b = base();
        let long: Vec<(f64, f64)> = (0..=10).map(|i| (0.2 * i as f64, 0.0)).collect();
        let mut f = Follower::new(FollowParams::default());
        let at = pose(1.7, 0.0, 0.0);
        for _ in 0..2 {
            let cmd = f.step(at, &long, 0.0, 0, &b.limits, 0.05);
            assert!(cmd.v.is_finite(), "{cmd:?}");
        }
        // A replan from where the base stands, with corners: its first leg is ahead, not the
        // last one, so no corner is cut to the goal.
        let short = [(1.7, 0.0), (1.7, 0.6), (1.7, 1.2), (2.3, 1.2)];
        let cmd = f.step(at, &short, 0.0, 0, &b.limits, 0.05);
        assert!(cmd.v.is_finite(), "{cmd:?}");
        assert_eq!(
            f.remaining(at, &short).len(),
            short.len(),
            "on its first segment"
        );
    }
}
