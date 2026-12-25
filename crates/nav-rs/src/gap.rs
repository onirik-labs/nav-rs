//! Steering through a gap with a few centimetres to spare, by what the range sensors see now: the
//! map and the pose in it may each be off by more than the room there is.
//!
//! [`steer`] picks the bend that keeps the outline farthest from the points ahead; [`Drift`]
//! learns the turn rate the base adds by itself, which in a gap costs the room on one side. Both
//! only propose: the twist still goes through the [`guard`](crate::guard).

use std::collections::VecDeque;

use crate::check::{non_negative, positive};
use crate::follow::DiffTwist;
use crate::footprint::Footprint;
use crate::{Pose2, wrap};

/// Curvatures tried for each of the two bends, 1/m, to both sides.
const BENDS: [f64; 9] = [0.0, 0.05, 0.1, 0.16, 0.24, 0.35, 0.5, 0.7, 1.0];
/// The outline is judged every so far along a way; each bend holds for [`BEND_STEPS`] of them.
const STEP_M: f64 = 0.06;
const BEND_STEPS: usize = 5;
/// Room beyond this is worth nothing more.
const ROOM_MAX_M: f64 = 0.15;
/// A way with this much less room than the best so far is not looked at further.
const WORSE_M: f64 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct GapParams {
    /// How far ahead the outline is judged, metres. Shorter once the narrow place is passed:
    /// what stands behind it is not the gap's.
    pub look_m: f64,
    /// Worth of the mean room along the way against the least: it centres the base before the
    /// narrowest place.
    pub mean: f64,
    /// Pull back to the line, per metre off it at the end of the way. Small: between two jambs
    /// the points know better than the line.
    pub pull: f64,
    /// The highest turn rate proposed, rad/s.
    pub w_max: f64,
}

impl Default for GapParams {
    fn default() -> Self {
        Self {
            look_m: 1.2,
            mean: 0.1,
            pull: 0.02,
            w_max: 0.2,
        }
    }
}

impl GapParams {
    /// Refuse a set [`steer`] cannot use.
    pub fn validate(&self) -> Result<(), String> {
        positive(&[("look_m", self.look_m), ("w_max", self.w_max)])?;
        non_negative(&[("mean", self.mean), ("pull", self.pull)])?;
        if self.look_m > 5.0 {
            return Err(format!("look_m {} must be at most 5", self.look_m));
        }
        Ok(())
    }
}

/// The way [`steer`] chose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Steered {
    /// The turn rate to hold until the next points, rad/s, before [`Drift`] is taken off.
    pub w: f64,
    /// The bend it stands for, 1/m: hand it back as `bend` on the next call.
    pub bend: f64,
    /// The least room between the outline and a point along the way, at most 0.15 m. 0: every way
    /// touches something, and the caller has to stop.
    pub room_m: f64,
}

/// Metres, at most [`ROOM_MAX_M`], from the outline at `at` to the nearest of `points`; 0 inside it.
fn room(fp: &Footprint, at: Pose2, points: &[(f64, f64)]) -> f64 {
    let (s, c) = at.theta_rad.sin_cos();
    // The outline's middle and half sizes; a circle is a point grown by its radius.
    let (mx, my, hx, hy, r) = match *fp {
        Footprint::Circle { radius_m } => (0.0, 0.0, 0.0, 0.0, radius_m),
        Footprint::Rect {
            x_min_m,
            x_max_m,
            y_min_m,
            y_max_m,
        } => (
            (x_min_m + x_max_m) / 2.0,
            (y_min_m + y_max_m) / 2.0,
            (x_max_m - x_min_m) / 2.0,
            (y_max_m - y_min_m) / 2.0,
            0.0,
        ),
    };
    let far = r + ROOM_MAX_M;
    let mut least = far * far;
    for (px, py) in points {
        let (dx, dy) = (px - at.x_m, py - at.y_m);
        let ex = (c * dx + s * dy - mx).abs() - hx;
        let ey = (c * dy - s * dx - my).abs() - hy;
        if ex < far && ey < far {
            let (ex, ey) = (ex.max(0.0), ey.max(0.0));
            least = least.min(ex * ex + ey * ey);
        }
    }
    (least.sqrt() - r).max(0.0)
}

/// The turn rate that takes the base at `v` m/s along the way with the most room, over two bends
/// and then straight on.
///
/// `points` are what the sensors see now, in the base's frame and at the time of its pose; one
/// that is not finite is no point. `line` is the base's pose on the leg it drives: `x_m` along it,
/// `y_m` left of it, its heading against it. `bend` is the last call's, 0 at first.
#[must_use]
pub fn steer(
    points: impl IntoIterator<Item = (f64, f64)>,
    fp: &Footprint,
    line: Pose2,
    v: f64,
    bend: f64,
    p: &GapParams,
) -> Steered {
    let reach = fp.circumscribed_m() + ROOM_MAX_M;
    let near: Vec<(f64, f64)> = points
        .into_iter()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .filter(|(x, y)| *x > -reach && *x < p.look_m + reach && y.abs() < p.look_m + reach)
        .collect();
    let steps = (p.look_m / STEP_M).round().max(1.0) as usize;
    let bends = || BENDS.iter().flat_map(|k| [*k, -*k]).skip(1);
    // On from `from`, its pose, least room and sum of room, along the bend `k`.
    let along = |from: (Pose2, f64, f64), k: f64, n: usize, floor: f64| {
        let (mut at, mut least, mut sum) = from;
        for _ in 0..n {
            at.theta_rad += k * STEP_M;
            at.x_m += STEP_M * at.theta_rad.cos();
            at.y_m += STEP_M * at.theta_rad.sin();
            let here = room(fp, at, &near);
            least = least.min(here);
            sum += here;
            if least < floor {
                return None;
            }
        }
        Some((at, least, sum))
    };
    let one = steps.min(BEND_STEPS);
    let two = (steps - one).min(BEND_STEPS);
    let mut best: Option<(f64, Steered)> = None;
    for first in bends().filter(|k| (k * v).abs() <= p.w_max) {
        let floor = |best: &Option<(f64, Steered)>| best.map_or(0.0, |(_, b)| b.room_m - WORSE_M);
        // Every second bend goes on from the same end of the first.
        let Some(bent) = along(
            (Pose2::default(), ROOM_MAX_M, 0.0),
            first,
            one,
            floor(&best),
        ) else {
            continue;
        };
        for second in bends() {
            let floor = floor(&best);
            let Some((at, least, sum)) = along(bent, second, two, floor)
                .and_then(|on| along(on, 0.0, steps - one - two, floor))
            else {
                continue;
            };
            let (s, c) = line.theta_rad.sin_cos();
            let off = line.y_m + at.x_m * s + at.y_m * c;
            let yaw = wrap(line.theta_rad + at.theta_rad);
            let cost = p.pull * (off.abs() + yaw.abs())
                + 0.004 * (first - bend).abs()
                + 0.002 * first.abs()
                - least
                - p.mean * sum / steps as f64;
            if best.is_none_or(|(b, _)| cost < b) {
                let way = Steered {
                    w: first * v,
                    bend: first,
                    room_m: least,
                };
                best = Some((cost, way));
            }
        }
    }
    best.map_or(
        Steered {
            w: 0.0,
            bend: 0.0,
            room_m: 0.0,
        },
        |(_, way)| way,
    )
}

/// Yaw rates are compared over this long: over less, the pose's own noise is the most of it.
const WINDOW_NS: u64 = 1_000_000_000;
/// A twist shows in the pose this much later.
const LAG_NS: u64 = 150_000_000;
/// The base must have rolled this long: its start pulls to a side of its own.
const ROLLING_NS: u64 = 1_700_000_000;
/// The time constant of the learning, seconds.
const LEARN_S: f64 = 2.5;
/// One window never counts for more than this, rad/s...
const STEP_RAD_S: f64 = 0.06;
/// ...and no more than this is ever taken off.
const DRIFT_MAX_RAD_S: f64 = 0.08;

/// The turn rate the base has beyond what is asked of it while it rolls forward: one wheel a
/// little larger, a caster, a slope.
#[derive(Clone, Debug, Default)]
pub struct Drift {
    /// `(ns, unwrapped heading, turn rate sent)`, oldest first.
    seen: VecDeque<(u64, f64, f64)>,
    rolling_since: Option<u64>,
    rad_s: f64,
}

impl Drift {
    /// The base's heading at `now_ns` and the twist sent to it from then on, the drift taken off
    /// already. A twist that does not roll forward keeps what is learned and starts the wait anew;
    /// so must a pose that jumped, by [`Drift::pause`].
    pub fn note(&mut self, now_ns: u64, yaw_rad: f64, sent: DiffTwist) {
        let last = self.seen.back().copied();
        // Not finite, or time ran backwards.
        if !(yaw_rad.is_finite() && sent.v.is_finite() && sent.w.is_finite())
            || last.is_some_and(|(t, ..)| now_ns <= t)
            || sent.v <= 0.0
        {
            self.pause();
            return;
        }
        let since = *self.rolling_since.get_or_insert(now_ns);
        let yaw = last.map_or(yaw_rad, |(_, y, _)| y + wrap(yaw_rad - y));
        self.seen.push_back((now_ns, yaw, sent.w));
        // One older than the window stays, for its heading.
        while self.seen.len() > 2 && now_ns - self.seen[1].0 >= WINDOW_NS + LAG_NS {
            self.seen.pop_front();
        }
        if now_ns - since < ROLLING_NS {
            return;
        }
        let Some(&(t0, y0, _)) = self.seen.iter().rfind(|s| now_ns - s.0 >= WINDOW_NS) else {
            return;
        };
        let turned = (yaw - y0) / ((now_ns - t0) as f64 * 1e-9);
        let error = turned - self.sent_between(t0 - LAG_NS.min(t0), now_ns - LAG_NS) - self.rad_s;
        let dt = last.map_or(0.0, |(t, ..)| (now_ns - t) as f64 * 1e-9);
        self.rad_s += (dt / LEARN_S).min(1.0) * error.clamp(-STEP_RAD_S, STEP_RAD_S);
        self.rad_s = self.rad_s.clamp(-DRIFT_MAX_RAD_S, DRIFT_MAX_RAD_S);
    }

    /// The mean turn rate sent from `from` to `to`, each held until the next.
    fn sent_between(&self, from: u64, to: u64) -> f64 {
        let ends = self.seen.iter().skip(1).map(|s| s.0).chain([u64::MAX]);
        let (mut sum, mut held) = (0.0, 0.0);
        for (s, end) in self.seen.iter().zip(ends) {
            let ns = end.min(to).saturating_sub(s.0.max(from)) as f64;
            sum += ns * s.2;
            held += ns;
        }
        if held > 0.0 { sum / held } else { 0.0 }
    }

    /// The base stopped, turned on the spot or its pose jumped: what is learned stays.
    pub fn pause(&mut self) {
        self.seen.clear();
        self.rolling_since = None;
    }

    /// The drift, rad/s, CCW: take it off the turn rate of a forward twist.
    pub fn rad_s(&self) -> f64 {
        self.rad_s
    }
}

#[cfg(test)]
mod tests;
