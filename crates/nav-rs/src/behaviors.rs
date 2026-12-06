//! One guarded base move relative to where the base stands: the primitive a blocked goal's
//! reasoner composes (push, nudge, back out, re-approach) and the control loop carries out. What
//! no request can change lives here: the speed cap while contact is allowed, the per-call caps,
//! the stall rule, and the one place a contact mask comes from ([`MoveRun::mask`]). The guard
//! itself is the control loop's: every twist [`MoveRun::cmd`] returns still goes through it.

use crate::follow::{DiffTwist, FollowParams, Follower, Limits};
use crate::{Pose2, wrap};

/// The base's speed cap whenever contact is allowed, m/s: no request and no key raises it.
pub const CONTACT_V_MAX: f64 = 0.1;
/// The longest one move may run, s.
pub const ACT_MAX_S: f64 = 60.0;
/// The most never-seen space round its start a standalone move may cross, m: sensors may never see
/// the floor close round the base, so after a restart it can be ringed by unknown. A blind ring,
/// not leave to explore.
pub const ALLOW_UNKNOWN_MAX_M: f64 = 1.0;
/// The largest turn one move may ask for, rad.
pub(crate) const MAX_DYAW_RAD: f64 = std::f64::consts::PI;
/// A contact mask's steps and the margin round each box, m: depth paints an object's cells a
/// cell or two past its box. The crop builder applies them.
pub const MASK_STEP_M: f64 = 0.05;
pub const MASK_MARGIN_M: f64 = 0.10;
/// The stall rule: this much commanded with under [`MOVED_MIN_M`] of progress ends the move.
pub const STALL_AFTER_M: f64 = 0.3;
pub const MOVED_MIN_M: f64 = 0.05;
/// The guard holding the base this long ends the move, s.
pub(crate) const HELD_S: f64 = 2.0;
/// A contact move's commanded metres count toward the stall only once the base is within this
/// of the object's near face (centre to face): free travel up to it is no stall. The default
/// footprint's 0.42 m radius plus a margin.
pub(crate) const CONTACT_REACH_M: f64 = 0.45;
/// A straight move is done this close to its end, m.
const DONE_TOL_M: f64 = 0.01;
/// Heading-hold (1/s) and cross-track (rad/s per m) gains of a straight move, and its turn cap.
const K_HEADING: f64 = 1.5;
const K_CROSS: f64 = 2.0;
const W_HOLD_MAX: f64 = 0.4;
/// The slowest a straight move creeps toward its end, m/s.
const V_CREEP: f64 = 0.02;

/// The object a move may touch, as the crop carried it when the move was accepted.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Contact {
    pub id: u32,
    pub center: (f64, f64),
    /// Floor half-extents, m.
    pub half: (f64, f64),
    /// Where the stack first saw it this blocked episode: the mask sweeps from there. Its cells
    /// stay in the grid where the odometry put them then, and the odometry drifts as the base
    /// moves (in simulation, 0.1 m over a 2 m approach, enough for the guard to hold the push on
    /// them).
    pub first_seen: (f64, f64),
}

/// What a move asks for, in the base's frame at acceptance: x forward, y left, yaw CCW.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct ActParams {
    pub dx_m: f64,
    pub dy_m: f64,
    pub dyaw_rad: f64,
    /// `None`: the base's own cap.
    pub v_max: Option<f64>,
    pub contact: Option<Contact>,
    /// `None`: twice the time at speed, plus 5 s.
    pub max_s: Option<f64>,
}

impl ActParams {
    /// Why the stack refuses this move outright, if it does: refused, never clamped, so the asker
    /// learns the cap. `max_m` caps `dx_m` and `dy_m`.
    pub fn refusal(&self, max_m: f64) -> Option<&'static str> {
        let finite = [self.dx_m, self.dy_m, self.dyaw_rad]
            .iter()
            .chain(self.v_max.iter())
            .chain(self.max_s.iter())
            .all(|v| v.is_finite());
        if !finite {
            return Some("a number is not finite");
        }
        if self.dx_m.abs() > max_m || self.dy_m.abs() > max_m {
            return Some("dx_m and dy_m are at most max_m each");
        }
        if self.dyaw_rad.abs() > MAX_DYAW_RAD + 1e-9 {
            return Some("dyaw_rad is at most pi");
        }
        if self.v_max.is_some_and(|v| v <= 0.0) {
            return Some("v_max must be > 0");
        }
        if self.max_s.is_some_and(|s| s <= 0.0 || s > ACT_MAX_S) {
            return Some("max_s is in (0, 60]");
        }
        if self.contact.is_some() && (self.dy_m != 0.0 || self.dyaw_rad != 0.0) {
            return Some("a contact move is straight: dy_m = dyaw_rad = 0");
        }
        if self.dx_m == 0.0 && self.dy_m == 0.0 && self.dyaw_rad == 0.0 {
            return Some("nothing to move");
        }
        None
    }
}

/// How a move ended. [`Outcome::name`] is what the report says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Done,
    /// The guard held the base `HELD_S`: something else is in the way, or no usable crop.
    Held,
    /// [`STALL_AFTER_M`] commanded with under [`MOVED_MIN_M`] of progress.
    Stalled,
    TimedOut,
    /// The caller stopped the move.
    Canceled,
    /// A new goal, a cancel or an operator ended it.
    Preempted,
    /// The blocked budget ran out mid-move.
    Budget,
}

impl Outcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Held => "held",
            Self::Stalled => "stalled",
            Self::TimedOut => "timed_out",
            Self::Canceled => "canceled",
            Self::Preempted => "preempted",
            Self::Budget => "budget",
        }
    }
}

/// The contact object's swept footprint from where it was first seen to where it is now: what
/// the crop builder lifts out of the guard's crop. Fixed-size so it rides a `Copy` cell.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactMask {
    pub object_id: u32,
    pub from: [f64; 2],
    pub to: [f64; 2],
    pub half: [f64; 2],
}

impl ContactMask {
    /// The footprint's AABBs `[x0, y0, x1, y1]` from `from` to `to`, `step` metres apart, each
    /// grown by `margin`: their union is the swept footprint.
    pub fn boxes(&self, step: f64, margin: f64) -> Vec<[f64; 4]> {
        let (dx, dy) = (self.to[0] - self.from[0], self.to[1] - self.from[1]);
        let n = (dx.hypot(dy) / step.max(1e-3)).ceil() as usize;
        (0..=n)
            .map(|i| {
                let t = if n == 0 { 0.0 } else { i as f64 / n as f64 };
                let (x, y) = (self.from[0] + t * dx, self.from[1] + t * dy);
                let (hx, hy) = (self.half[0] + margin, self.half[1] + margin);
                [x - hx, y - hy, x + hx, y + hy]
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
enum Mode {
    /// `dy == dyaw == 0`: forward or back along the start heading, held on its line.
    Straight { prev_v: f64 },
    /// Anything else: the follower on a two-point path, its final turn the asked yaw.
    Follow {
        follower: Box<Follower>,
        path: [(f64, f64); 2],
    },
}

/// One move from its acceptance to its outcome.
#[derive(Clone, Debug)]
pub struct MoveRun {
    pub ask: ActParams,
    pub start: Pose2,
    pub target: Pose2,
    /// The speed cap it runs at: the asked one within the base's, and [`CONTACT_V_MAX`] with
    /// contact.
    pub v_max: f64,
    pub max_s: f64,
    limits: Limits,
    mode: Mode,
    /// Travel before a contact object can be touched, m: no stall counts until then.
    free_m: f64,
    /// The contact object is ahead of the travel: progress is its displacement, else the base's.
    pushing: bool,
    elapsed_s: f64,
    /// Commanded and progressed metres at the stall rule's last mark.
    commanded_m: f64,
    mark: (f64, f64),
    held_s: f64,
    /// The contact object's last sighting and the base's progress along the move then.
    seen: ((f64, f64), f64),
    object_now: (f64, f64),
    outcome: Option<Outcome>,
}

impl MoveRun {
    /// `limits` and `follow` are the caller's; `ask` must have passed [`ActParams::refusal`].
    pub fn new(start: Pose2, ask: ActParams, limits: Limits, follow: FollowParams) -> Self {
        let mut v_max = ask.v_max.unwrap_or(limits.v_max).min(limits.v_max);
        if ask.contact.is_some() {
            v_max = v_max.min(CONTACT_V_MAX);
        }
        let (s, c) = start.theta_rad.sin_cos();
        let target = Pose2 {
            x_m: start.x_m + c * ask.dx_m - s * ask.dy_m,
            y_m: start.y_m + s * ask.dx_m + c * ask.dy_m,
            theta_rad: wrap(start.theta_rad + ask.dyaw_rad),
        };
        let dist = ask.dx_m.hypot(ask.dy_m);
        let default_s = 2.0 * (dist / v_max.max(1e-3) + ask.dyaw_rad.abs() / limits.w_max) + 5.0;
        let max_s = ask.max_s.unwrap_or(default_s).min(ACT_MAX_S);
        let mode = if ask.dy_m == 0.0 && ask.dyaw_rad == 0.0 {
            Mode::Straight { prev_v: 0.0 }
        } else {
            let mut follower = Follower::new(follow);
            follower.note_stopped();
            Mode::Follow {
                follower: Box::new(follower),
                path: [(start.x_m, start.y_m), (target.x_m, target.y_m)],
            }
        };
        let object = ask.contact.map_or((0.0, 0.0), |o| o.center);
        let (s, c) = (s * ask.dx_m.signum(), c * ask.dx_m.signum());
        let ahead = ask.contact.map_or(0.0, |o| {
            (o.center.0 - start.x_m) * c + (o.center.1 - start.y_m) * s
        });
        let free_m = ask.contact.map_or(0.0, |o| {
            let half = (o.half.0 * c).abs() + (o.half.1 * s).abs();
            (ahead - half - CONTACT_REACH_M).max(0.0)
        });
        Self {
            ask,
            start,
            target,
            v_max,
            max_s,
            limits: Limits { v_max, ..limits },
            mode,
            free_m,
            pushing: ask.contact.is_some() && ahead > 0.0,
            elapsed_s: 0.0,
            commanded_m: 0.0,
            mark: (0.0, 0.0),
            held_s: 0.0,
            seen: (object, 0.0),
            object_now: object,
            outcome: None,
        }
    }

    #[cfg(test)]
    pub fn outcome(&self) -> Option<Outcome> {
        self.outcome
    }

    pub fn elapsed_s(&self) -> f64 {
        self.elapsed_s
    }

    /// The unit vector of a straight move's travel (back for `dx < 0`).
    fn dir(&self) -> (f64, f64) {
        let (s, c) = self.start.theta_rad.sin_cos();
        let k = if self.ask.dx_m < 0.0 { -1.0 } else { 1.0 };
        (k * c, k * s)
    }

    /// The base's progress along a straight move's travel.
    fn along(&self, pose: Pose2) -> f64 {
        let (c, s) = self.dir();
        (pose.x_m - self.start.x_m) * c + (pose.y_m - self.start.y_m) * s
    }

    /// Metres from `pose` to the move's end.
    pub fn remaining_m(&self, pose: Pose2) -> f64 {
        match self.mode {
            Mode::Straight { .. } => (self.ask.dx_m.abs() - self.along(pose)).max(0.0),
            Mode::Follow { .. } => (self.target.x_m - pose.x_m).hypot(self.target.y_m - pose.y_m),
        }
    }

    /// The contact object's displacement from where it was accepted, sighted or carried forward.
    pub fn object_moved_m(&self) -> f64 {
        self.ask.contact.map_or(0.0, |o| {
            (self.object_now.0 - o.center.0).hypot(self.object_now.1 - o.center.1)
        })
    }

    pub fn object_now(&self) -> Option<(f64, f64)> {
        self.ask.contact.map(|_| self.object_now)
    }

    /// Where the contact object is: `sighting` when the crop has it, else the last one carried
    /// forward by the base's travel since (never back: the base does not pull).
    pub fn observe(&mut self, pose: Pose2, sighting: Option<(f64, f64)>) {
        if self.ask.contact.is_none() {
            return;
        }
        let along = self.along(pose);
        if let Some(c) = sighting {
            self.seen = (c, along);
            self.object_now = c;
        } else {
            let (c, s) = self.dir();
            let d = (along - self.seen.1).max(0.0);
            self.object_now = (self.seen.0.0 + d * c, self.seen.0.1 + d * s);
        }
    }

    /// The mask the guard's crop must carry: the contact object's footprint from where it was
    /// first seen to where it is, until the move ends. `None` without contact.
    pub fn mask(&self) -> Option<ContactMask> {
        let o = self.ask.contact.filter(|_| self.outcome.is_none())?;
        Some(ContactMask {
            object_id: o.id,
            from: [o.first_seen.0, o.first_seen.1],
            to: [self.object_now.0, self.object_now.1],
            half: [o.half.0, o.half.1],
        })
    }

    /// The twist the move wants from `pose`, before the guard; `cost_here` is the crop's cost
    /// under the base (0 unknown).
    pub fn cmd(&mut self, pose: Pose2, cost_here: u8, dt: f64) -> DiffTwist {
        let l = self.limits;
        let remaining = self.remaining_m(pose);
        let (c, s) = self.dir();
        let line = (self.start.x_m, self.start.y_m);
        let back = self.ask.dx_m < 0.0;
        let hold = wrap(self.start.theta_rad - pose.theta_rad);
        match &mut self.mode {
            Mode::Straight { prev_v } => {
                // Braking distance at a_lin: slow toward the end, never below a creep.
                let want = l.v_max.min((2.0 * l.a_lin * remaining).sqrt()).max(V_CREEP);
                let want = if remaining <= DONE_TOL_M { 0.0 } else { want };
                let dv = l.a_lin * dt;
                let v = (*prev_v + (want - *prev_v).clamp(-dv, dv)).clamp(0.0, l.v_max);
                *prev_v = v;
                // Left of the TRAVEL is positive, so one law steers back onto the line both ways.
                let cross = -(pose.x_m - line.0) * s + (pose.y_m - line.1) * c;
                let w = (K_HEADING * hold - K_CROSS * cross).clamp(-W_HOLD_MAX, W_HOLD_MAX);
                DiffTwist {
                    v: if back { -v } else { v },
                    w: if v == 0.0 { 0.0 } else { w },
                }
            }
            Mode::Follow { follower, path } => {
                follower.step(pose, &path[..], self.target.theta_rad, cost_here, &l, dt)
            }
        }
    }

    /// The guard stopped the base: the next command ramps up from rest.
    pub fn note_stopped(&mut self) {
        match &mut self.mode {
            Mode::Straight { prev_v } => *prev_v = 0.0,
            Mode::Follow { follower, .. } => follower.note_stopped(),
        }
    }

    /// The tick's result: `out` is what the guard let through over `dt`, `stopped` whether it
    /// stopped the base. Sets and returns the outcome once there is one.
    pub fn account(
        &mut self,
        pose: Pose2,
        out: DiffTwist,
        stopped: bool,
        dt: f64,
    ) -> Option<Outcome> {
        if self.outcome.is_some() {
            return self.outcome;
        }
        self.elapsed_s += dt;
        if !self.pushing || self.along(pose) >= self.free_m {
            self.commanded_m += out.v.abs() * dt;
        }
        self.held_s = if stopped { self.held_s + dt } else { 0.0 };
        let progress = if self.pushing {
            self.object_moved_m()
        } else {
            (pose.x_m - self.start.x_m).hypot(pose.y_m - self.start.y_m)
        };
        if progress - self.mark.1 >= MOVED_MIN_M {
            self.mark = (self.commanded_m, progress);
        }
        let done = match &self.mode {
            Mode::Straight { .. } => self.remaining_m(pose) <= DONE_TOL_M,
            Mode::Follow { follower, .. } => follower.done(),
        };
        self.outcome = if done {
            Some(Outcome::Done)
        } else if self.commanded_m - self.mark.0 >= STALL_AFTER_M {
            Some(Outcome::Stalled)
        } else if self.held_s >= HELD_S {
            Some(Outcome::Held)
        } else if self.elapsed_s >= self.max_s {
            Some(Outcome::TimedOut)
        } else {
            None
        };
        self.outcome
    }

    /// Ended from outside the move (a stop, a preemption, the budget).
    pub fn end(&mut self, why: Outcome) {
        self.outcome.get_or_insert(why);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::follow::{Base, DiffDriveBase};

    fn at(x: f64, y: f64, th: f64) -> Pose2 {
        Pose2 {
            x_m: x,
            y_m: y,
            theta_rad: th,
        }
    }

    fn ask(dx: f64, dy: f64, dyaw_deg: f64) -> ActParams {
        ActParams {
            dx_m: dx,
            dy_m: dy,
            dyaw_rad: dyaw_deg.to_radians(),
            v_max: None,
            contact: None,
            max_s: None,
        }
    }

    fn box_at(x: f64) -> Contact {
        Contact {
            id: 7,
            center: (x, 0.0),
            half: (0.175, 0.175),
            first_seen: (x, 0.0),
        }
    }

    /// Drive `r` on a kinematic base with no guard until it ends; every twist it sent.
    fn drive(
        r: &mut MoveRun,
        mut pose: Pose2,
        object: impl Fn(Pose2) -> Option<(f64, f64)>,
    ) -> (Pose2, Vec<DiffTwist>) {
        let b = DiffDriveBase {
            limits: Limits::default(),
        };
        let mut sent = Vec::new();
        for _ in 0..4000 {
            let t = r.cmd(pose, 0, 0.05);
            sent.push(t);
            pose = b.step(pose, t, 0.05);
            r.observe(pose, object(pose));
            if r.account(pose, t, false, 0.05).is_some() {
                break;
            }
        }
        (pose, sent)
    }

    #[test]
    fn a_straight_move_goes_its_distance_forward_or_back_and_holds_its_line() {
        for dx in [0.8, -1.2] {
            let start = at(1.0, 0.5, 0.3);
            let mut r = MoveRun::new(
                start,
                ask(dx, 0.0, 0.0),
                Limits::default(),
                FollowParams::default(),
            );
            let (end, sent) = drive(&mut r, start, |_| None);
            assert_eq!(r.outcome(), Some(Outcome::Done), "{dx}");
            let (s, c) = 0.3f64.sin_cos();
            let want = (1.0 + c * dx, 0.5 + s * dx);
            assert!(
                (end.x_m - want.0).hypot(end.y_m - want.1) < 0.02,
                "{dx}: {end:?}"
            );
            assert!(
                sent.iter()
                    .all(|t| t.v.abs() <= 0.3 + 1e-12 && t.v * dx >= 0.0)
            );
        }
    }

    /// Off its line and turned, a move back steers toward the line like one forward does.
    #[test]
    fn a_straight_move_back_steers_onto_its_line_too() {
        for dx in [1.0, -1.0] {
            let start = at(0.0, 0.0, 0.0);
            let mut r = MoveRun::new(
                start,
                ask(dx, 0.0, 0.0),
                Limits::default(),
                FollowParams::default(),
            );
            let b = DiffDriveBase {
                limits: Limits::default(),
            };
            let mut pose = at(0.0, 0.1, 0.0);
            for _ in 0..200 {
                let t = r.cmd(pose, 0, 0.05);
                pose = b.step(pose, t, 0.05);
                if r.account(pose, t, false, 0.05).is_some() {
                    break;
                }
            }
            assert!(pose.y_m.abs() < 0.05, "{dx}: {pose:?}");
        }
    }

    #[test]
    fn a_sideways_or_turning_move_follows_to_its_pose_and_heading() {
        let start = at(0.0, 0.0, 0.0);
        let mut r = MoveRun::new(
            start,
            ask(0.5, 0.6, -90.0),
            Limits::default(),
            FollowParams::default(),
        );
        let (end, _) = drive(&mut r, start, |_| None);
        assert_eq!(r.outcome(), Some(Outcome::Done));
        assert!((end.x_m - 0.5).hypot(end.y_m - 0.6) < 0.1, "{end:?}");
        assert!(wrap(end.theta_rad + std::f64::consts::FRAC_PI_2).abs() < 6f64.to_radians());
        // A pure turn: in place.
        let mut r = MoveRun::new(
            start,
            ask(0.0, 0.0, 120.0),
            Limits::default(),
            FollowParams::default(),
        );
        let (end, _) = drive(&mut r, start, |_| None);
        assert_eq!(r.outcome(), Some(Outcome::Done));
        assert!(end.x_m.hypot(end.y_m) < 1e-9);
        assert!(wrap(end.theta_rad - 120f64.to_radians()).abs() < 6f64.to_radians());
    }

    /// Asked 0.5 m/s with contact, the move never commands past 0.1, in either mode's limits.
    #[test]
    fn contact_caps_every_command_at_the_contact_speed() {
        let start = at(0.0, 0.0, 0.0);
        let mut a = ask(0.8, 0.0, 0.0);
        a.v_max = Some(0.5);
        a.contact = Some(box_at(0.7));
        let mut r = MoveRun::new(start, a, Limits::default(), FollowParams::default());
        assert_eq!(r.v_max, CONTACT_V_MAX);
        let (_, sent) = drive(&mut r, start, |p| Some((p.x_m + 0.6, 0.0)));
        assert!(
            sent.iter().all(|t| t.v <= CONTACT_V_MAX + 1e-12),
            "{sent:?}"
        );
        assert!(sent.iter().any(|t| t.v > 0.09));
        assert_eq!(r.outcome(), Some(Outcome::Done));
        // Without contact, the base's own cap, and never above it whatever is asked.
        a.contact = None;
        a.v_max = Some(5.0);
        assert_eq!(
            MoveRun::new(start, a, Limits::default(), FollowParams::default()).v_max,
            0.3
        );
    }

    #[test]
    fn an_object_that_does_not_move_stalls_the_move_after_a_third_of_a_metre() {
        let start = at(0.0, 0.0, 0.0);
        let mut a = ask(1.0, 0.0, 0.0);
        a.contact = Some(box_at(0.65));
        let mut r = MoveRun::new(start, a, Limits::default(), FollowParams::default());
        // The wheels slip against it: the odometry runs on, the box is seen where it was.
        let (_, sent) = drive(&mut r, start, |_| Some((0.65, 0.0)));
        assert_eq!(r.outcome(), Some(Outcome::Stalled));
        let commanded: f64 = sent.iter().map(|t| t.v * 0.05).sum();
        // Counted from where it can be touched: its face less the reach.
        let free = 0.65 - 0.175 - CONTACT_REACH_M;
        assert!(
            (commanded - free - STALL_AFTER_M).abs() < 0.01,
            "{commanded}"
        );
        // Progress resets the rule: a box pushed 0.33 m that then stops (against a wall, say)
        // stalls the move 0.3 m of commanding after its last 0.05 m of progress.
        a.contact = Some(box_at(0.47));
        let mut r = MoveRun::new(start, a, Limits::default(), FollowParams::default());
        let (end, _) = drive(&mut r, start, |p| Some(((p.x_m + 0.47).min(0.8), 0.0)));
        assert_eq!(r.outcome(), Some(Outcome::Stalled));
        assert!((0.57..0.66).contains(&end.x_m), "{end:?}");
        // A box a metre off is no stall on the way to it: 0.3 m past where it can be touched.
        (a.dx_m, a.contact) = (1.4, Some(box_at(1.5)));
        let mut r = MoveRun::new(start, a, Limits::default(), FollowParams::default());
        let (end, _) = drive(&mut r, start, |_| Some((1.5, 0.0)));
        assert_eq!(r.outcome(), Some(Outcome::Stalled));
        let reach = 1.5 - 0.175 - CONTACT_REACH_M;
        assert!((end.x_m - (reach + STALL_AFTER_M)).abs() < 0.02, "{end:?}");
        // Backing away from it, contact allowed, the progress is the base's own.
        a.dx_m = -0.5;
        let mut r = MoveRun::new(start, a, Limits::default(), FollowParams::default());
        let (end, _) = drive(&mut r, start, |_| Some((1.5, 0.0)));
        assert_eq!(r.outcome(), Some(Outcome::Done));
        assert!((end.x_m + 0.5).abs() < 0.02, "{end:?}");
        // Without contact the progress is the base's own.
        let mut r = MoveRun::new(
            start,
            ask(1.0, 0.0, 0.0),
            Limits::default(),
            FollowParams::default(),
        );
        let mut n = 0;
        while r
            .account(start, DiffTwist { v: 0.3, w: 0.0 }, false, 0.05)
            .is_none()
        {
            n += 1;
        }
        assert_eq!((r.outcome(), n), (Some(Outcome::Stalled), 19));
    }

    #[test]
    fn a_guard_holding_the_base_two_seconds_ends_it_held_and_the_clock_times_it_out() {
        let start = at(0.0, 0.0, 0.0);
        let mut r = MoveRun::new(
            start,
            ask(1.0, 0.0, 0.0),
            Limits::default(),
            FollowParams::default(),
        );
        let mut n = 0;
        while r.account(start, DiffTwist::ZERO, true, 0.05).is_none() {
            n += 1;
        }
        assert_eq!((r.outcome(), n), (Some(Outcome::Held), 39));
        let mut a = ask(1.0, 0.0, 0.0);
        a.max_s = Some(1.0);
        let mut r = MoveRun::new(start, a, Limits::default(), FollowParams::default());
        let mut n = 0;
        while r
            .account(start, DiffTwist::ZERO, n % 2 == 0, 0.05)
            .is_none()
        {
            n += 1;
        }
        assert_eq!(r.outcome(), Some(Outcome::TimedOut));
        // 1 m at 0.3 m/s: twice that plus 5 s by default, capped at a minute.
        let r = MoveRun::new(
            start,
            ask(1.0, 0.0, 0.0),
            Limits::default(),
            FollowParams::default(),
        );
        assert!((r.max_s - (2.0 * (1.0 / 0.3) + 5.0)).abs() < 1e-9);
        // Ended from outside: the first reason stays.
        let mut r = MoveRun::new(
            start,
            ask(1.0, 0.0, 0.0),
            Limits::default(),
            FollowParams::default(),
        );
        r.end(Outcome::Canceled);
        r.end(Outcome::Budget);
        assert_eq!(r.outcome(), Some(Outcome::Canceled));
    }

    /// The mask is the contact object's alone, from where it started to where it is (seen, or
    /// carried forward where the sensors no longer see it), and only while the move runs.
    #[test]
    fn the_mask_follows_the_contact_object_and_ends_with_the_move() {
        let start = at(0.0, 0.0, 0.0);
        assert_eq!(
            MoveRun::new(
                start,
                ask(1.0, 0.0, 0.0),
                Limits::default(),
                FollowParams::default()
            )
            .mask(),
            None,
            "no contact, no mask"
        );
        let mut a = ask(1.0, 0.0, 0.0);
        a.contact = Some(box_at(0.65));
        let mut r = MoveRun::new(start, a, Limits::default(), FollowParams::default());
        let m = r.mask().unwrap();
        let mut seen_earlier = a;
        seen_earlier.contact = Some(Contact {
            first_seen: (0.6, -0.1),
            ..box_at(0.65)
        });
        let early = MoveRun::new(
            start,
            seen_earlier,
            Limits::default(),
            FollowParams::default(),
        );
        assert_eq!(
            early.mask().unwrap().from,
            [0.6, -0.1],
            "swept from the first sighting"
        );
        assert_eq!(
            (m.object_id, m.from, m.to, m.half),
            (7, [0.65, 0.0], [0.65, 0.0], [0.175, 0.175])
        );
        r.observe(at(0.2, 0.0, 0.0), Some((0.8, 0.0)));
        r.observe(at(0.3, 0.0, 0.0), None);
        let m = r.mask().unwrap();
        assert!((m.to[0] - 0.9).abs() < 1e-9 && m.to[1] == 0.0, "{m:?}");
        assert!((r.object_moved_m() - 0.25).abs() < 1e-9);
        r.end(Outcome::Done);
        assert_eq!(r.mask(), None);
    }

    #[test]
    fn the_swept_mask_is_the_footprint_stepped_from_start_to_now() {
        let m = ContactMask {
            object_id: 1,
            from: [0.0, 0.0],
            to: [0.3, 0.0],
            half: [0.1, 0.2],
        };
        let b = m.boxes(0.1, 0.05);
        assert_eq!(b.len(), 4);
        let want = [-0.15, -0.25, 0.15, 0.25];
        assert!(
            b[0].iter().zip(want).all(|(a, w)| (a - w).abs() < 1e-12),
            "{b:?}"
        );
        assert!((b[3][2] - 0.45).abs() < 1e-12);
    }

    #[test]
    fn caps_are_refused_not_clamped() {
        let ok = ask(1.5, -1.5, 180.0);
        assert_eq!(ok.refusal(1.5), None);
        assert!(ask(1.51, 0.0, 0.0).refusal(1.5).is_some());
        assert!(ask(0.0, -2.0, 0.0).refusal(1.5).is_some());
        assert!(ask(0.0, 0.0, 181.0).refusal(1.5).is_some());
        assert!(ask(0.0, 0.0, 0.0).refusal(1.5).is_some());
        let mut a = ask(0.3, 0.0, 0.0);
        a.contact = Some(box_at(1.0));
        assert_eq!(a.refusal(1.5), None);
        a.dy_m = 0.1;
        assert!(a.refusal(1.5).is_some(), "a contact move is straight");
        let mut a = ask(0.3, 0.0, 0.0);
        a.max_s = Some(61.0);
        assert!(a.refusal(1.5).is_some());
        a.max_s = Some(f64::NAN);
        assert!(a.refusal(1.5).is_some());
    }
}
