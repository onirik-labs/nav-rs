//! The last check before a twist reaches the mux: the footprint swept over the time it takes to
//! stop must stay off obstacles in the local crop, the speed drops near cost, and a costmap that
//! is old or missing stops the base. It judges the command, never the plan.
//!
//! A box footprint is checked at every sample pose, heading included, and between samples
//! wherever an occupied cell is in reach, so no point of its outline moves more than a quarter cell
//! between two checked poses. Where that would take more than 32 poses a sample, a box in contact
//! with a cell (one under it, or within the rest of the step of it) is slowed on the same arc
//! until 32 do, then checked at each of them, and the verdict is [`Verdict::Slowed`]: the grown
//! outline would hold it on a cell it may slide along or leave, and a check every quarter cell
//! costs too much. Any other box is checked at 32 with the outline grown by the rest of the step.
//! A cell already under the box is then followed a quarter cell at a time until it leaves. The
//! occupied cells in reach are read once a command.
//! A turn in place must also find its circumscribed circle free of occupied cells (Nav2's rule: a
//! corner swings through all of it), or, where it stops is known ([`Aimed`]), the outline swept
//! over that arc alone.
//! A circle footprint is judged on the crop's inscribed cells alone.
//!
//! A command that cannot be swept stops the base: see [`StopReason::Unsweepable`].

use crate::costmap::{
    Circle, INSCRIBED, MAX_NON_INSCRIBED, UnknownPolicy, centre_blocked, nearest_lethal_m,
};
use crate::follow::{Base, DiffTwist};
use crate::footprint::{Cell, Footprint, Pressed, SWEEP_STEP_CELLS, lethal_in};
use crate::zones::SpeedZones;
use crate::{Grid, Pose2};

/// Where to look for the obstacle a centre inside the inscribed ring is pressed against: past
/// any footprint radius this base could have.
const INSIDE_REACH_M: f64 = 1.0;
/// Sliding along a wall moves the nearest cell CENTRE by under 1 mm at 0.05 m cells; an approach
/// is judged against the START's distance, so even a creep accumulates past it.
const SHRINK_EPS_M: f64 = 1e-3;
/// Under this forward speed a twist with any turn is a turn in place: `follow` sends exactly 0.
pub(crate) const SPIN_V_EPS: f64 = 1e-3;
/// A trim's sweep runs this much past both ends: the yaw estimate's error. 3 deg moves the box's
/// corner (0.4714 m out) 2.5 cm, on top of the padding, which only covers whole cells.
/// The planner sweeps the turns it plans with it too, so a plan the guard would hold is not made.
pub(crate) const TRIM_MARGIN_RAD: f64 = 3.0 * std::f64::consts::PI / 180.0;
/// A sweep longer than this many samples is not one: its stop time or sample period is not
/// a real one (an infinite twist, a zero period). Far past any base: 500 s at the default period.
const MAX_SWEEP_SAMPLES: f64 = 10_000.0;
/// A box is judged at most at this many poses a sample period: see the module doc.
const MAX_SWEEP_PARTS: usize = 32;
/// Rounding room on the reach that picks the cells judged between samples.
const NEAR_SLACK_M: f64 = 1e-6;
/// Rounding room on a period's quarter-cell count: a twist slowed to exactly 32 of them is not
/// counted 33.
const PARTS_EPS: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct GuardParams {
    /// A crop older than this stops the base: the world may have changed under it.
    pub max_costmap_age_ms: u64,
    /// Seconds swept past the stop time: the control loop's own latency and a tick of
    /// margin.
    pub extra_horizon_s: f64,
    /// Sweep sample period: keep-outs, the crop's edge and the cost slow-down are read at each
    /// sample. A box is also checked between samples: see the [module doc](crate::guard).
    pub sample_s: f64,
    /// Above this cost anywhere on the sweep the speed scales down...
    pub slow_cost_start: u8,
    /// ...to this fraction at the inscribed cost.
    pub slow_min_frac: f64,
    /// Under `Forbid` a sweep sample off the crop is a stop. Unknown cells INSIDE the crop stop
    /// through the crop's own cost: build it with the same policy.
    pub unknown_policy: UnknownPolicy,
    /// The outline swept; the crop must be inflated to its inscribed radius (the crop builder supplies both).
    pub footprint: Footprint,
}

impl Default for GuardParams {
    fn default() -> Self {
        Self {
            max_costmap_age_ms: 1500,
            extra_horizon_s: 0.3,
            sample_s: 0.05,
            slow_cost_start: 180,
            slow_min_frac: 0.5,
            unknown_policy: UnknownPolicy::Traverse,
            footprint: Footprint::default(),
        }
    }
}

impl GuardParams {
    /// Refuse a set the guard cannot sweep with. The guard checks it on every command too: a
    /// command judged with a set this refuses stops the base ([`StopReason::Unsweepable`]).
    pub fn validate(&self) -> Result<(), String> {
        if !(self.sample_s.is_finite() && self.sample_s > 0.0) {
            return Err(format!("sample_s {} must be finite and > 0", self.sample_s));
        }
        if !(self.extra_horizon_s.is_finite() && self.extra_horizon_s >= 0.0) {
            return Err(format!(
                "extra_horizon_s {} must be finite and >= 0",
                self.extra_horizon_s
            ));
        }
        if !(0.0..=1.0).contains(&self.slow_min_frac) {
            return Err(format!(
                "slow_min_frac {} must be in 0..=1",
                self.slow_min_frac
            ));
        }
        self.footprint.validate()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopReason {
    NoCostmap,
    StaleCostmap,
    /// The sweep reaches an obstacle, or, under [`UnknownPolicy::Forbid`], leaves the crop.
    Collision,
    /// A turn in place with an occupied cell inside the circumscribed circle (or, aimed, inside
    /// the outline's own sweep to where it stops): a corner would swing into it. Distinct, so a
    /// held turn is reported as that and not as a sweep.
    TurnBlocked,
    /// The sweep takes the centre into, or deeper into, a person's keep-out.
    Keepout,
    /// The command cannot be swept: the twist or the pose is not finite, a keep-out is not
    /// [`Circle::is_valid`], the base gives no stop time (a negative or NaN one: an acceleration
    /// limit that is not positive), the sweep is too long to sample, or the parameters are a set
    /// [`GuardParams::validate`] refuses.
    Unsweepable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Verdict {
    Admit,
    /// Cost on the sweep scaled the command down, or a box in contact past the pose cap was
    /// slowed to fit it ([module doc](crate::guard)); a speed zone may have limited it too.
    Slowed,
    /// A speed zone on the sweep held the command to its limit, and nothing else scaled it.
    Limited,
    Stopped(StopReason),
}

/// The areas a command is judged against besides the crop.
#[derive(Clone, Copy, Debug, Default)]
pub struct Areas<'a> {
    /// Discs the centre may not enter or close on.
    pub keepouts: &'a [Circle],
    /// Top speeds by area; `None` or empty: nothing is limited.
    pub speed: Option<&'a SpeedZones>,
}

/// A twist and, for a turn in place, the heading it stops at (`Controller::turning_to`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aimed {
    pub cmd: DiffTwist,
    pub turn_to: Option<f64>,
}

/// Admit, slow or stop `cmd` from `pose`. A stop is [`DiffTwist::ZERO`]. `keepouts` are checked on
/// every sample before cost: the crop they are painted into can be a publish old. A command that
/// cannot be swept is a [`StopReason::Unsweepable`] stop.
#[must_use]
pub fn guard(
    cmd: DiffTwist,
    pose: Pose2,
    crop: Option<&Grid<u8>>,
    age_ms: u64,
    keepouts: &[Circle],
    base: &impl Base,
    p: &GuardParams,
) -> (DiffTwist, Verdict) {
    let aimed = Aimed { cmd, turn_to: None };
    guard_aimed(aimed, pose, crop, age_ms, keepouts, base, p)
}

/// [`guard`], told where a turn in place stops: one whose circumscribed circle is blocked is
/// still admitted when the outline swept from the heading now to `turn_to`, the way `cmd` turns,
/// covers no occupied cell. A trim of a few degrees in a doorway (a controller may arrive
/// several degrees off) sweeps little of the circle. As in [`guard`], a command it cannot sweep
/// is a [`StopReason::Unsweepable`] stop.
#[must_use]
pub fn guard_aimed(
    aimed: Aimed,
    pose: Pose2,
    crop: Option<&Grid<u8>>,
    age_ms: u64,
    keepouts: &[Circle],
    base: &impl Base,
    p: &GuardParams,
) -> (DiffTwist, Verdict) {
    let areas = Areas {
        keepouts,
        speed: None,
    };
    guard_zoned(aimed, pose, crop, age_ms, areas, base, p)
}

/// [`guard_aimed`], with speed zones. The limit is read along the asked command's own sweep
/// (the centre at `pose` and at every sample to where it stops), so the base is already at the
/// limit when its centre enters a zone. The command is scaled to it before anything else is
/// judged, `v` and `w` together (the same arc, only slower); a turn in place is never limited.
/// The collision sweep and the cost slow-down then run on the limited command. Verdicts rank
/// `Stopped` over `Slowed` over [`Verdict::Limited`] over `Admit`. With no zone in reach the
/// command and the verdict are [`guard_aimed`]'s.
#[must_use]
pub fn guard_zoned(
    aimed: Aimed,
    pose: Pose2,
    crop: Option<&Grid<u8>>,
    age_ms: u64,
    areas: Areas<'_>,
    base: &impl Base,
    p: &GuardParams,
) -> (DiffTwist, Verdict) {
    let keepouts = areas.keepouts;
    let mut cmd = aimed.cmd;
    let stop = |r| (DiffTwist::ZERO, Verdict::Stopped(r));
    let Some(crop) = crop else {
        return stop(StopReason::NoCostmap);
    };
    if age_ms > p.max_costmap_age_ms {
        return stop(StopReason::StaleCostmap);
    }
    if cmd.is_zero() {
        return (cmd, Verdict::Admit);
    }
    // A twist or a pose that is not finite cannot be swept: no sample of it lands on a cell, so
    // nothing would show it blocked.
    let finite = |q: Pose2| q.x_m.is_finite() && q.y_m.is_finite() && q.theta_rad.is_finite();
    if !(cmd.v.is_finite() && cmd.w.is_finite() && finite(pose)) {
        return stop(StopReason::Unsweepable);
    }
    // Nor a keep-out that contains no point: it would be ignored.
    if !keepouts.iter().all(Circle::is_valid) {
        return stop(StopReason::Unsweepable);
    }
    // Nor can a set `validate` refuses: a sample period that is not positive samples once, or
    // backwards; a negative horizon cuts the sweep short; a slow-down outside 0..=1 grows or
    // reverses a command after its sweep.
    if p.validate().is_err() {
        return stop(StopReason::Unsweepable);
    }
    let mut limited = false;
    if let Some(zones) = areas.speed.filter(|z| !z.is_empty())
        && cmd.v.abs() >= SPIN_V_EPS
    {
        let Some(limit) = sweep_limit(zones, cmd, pose, base, p) else {
            return stop(StopReason::Unsweepable);
        };
        if let Some(limit) = limit {
            let k = limit / cmd.v.abs();
            if k < 1.0 {
                // `v` lands on the limit exactly; `w` keeps the arc's curvature.
                cmd = DiffTwist {
                    v: limit.copysign(cmd.v),
                    w: cmd.w * k,
                };
                limited = true;
            }
        }
    }
    // Off the crop is unknown: free under Traverse (as always), a stop under Forbid (checked in
    // the sweep below).
    let cost_at = |q: Pose2| crop.at_xy(q.x_m, q.y_m).unwrap_or(0);
    let fp = &p.footprint;
    let boxed = !fp.is_circle();
    if boxed && cmd.v.abs() < SPIN_V_EPS && fp.turn_hit(crop, pose.x_m, pose.y_m).is_some() {
        let trim_clear = aimed.turn_to.filter(|to| to.is_finite()).is_some_and(|to| {
            turn_clear(fp, crop, pose, turn_arc(pose.theta_rad, to, cmd.w), cmd.w)
        });
        if !trim_clear {
            return stop(StopReason::TurnBlocked);
        }
    }
    // A box judges each cell it is already on: none may go deeper, and a new one may come under
    // it only along the left or right side where a contact runs, no deeper ([`Footprint::keeps_off`]).
    let pressed = if boxed {
        fp.pressed(crop, pose.x_m, pose.y_m, pose.theta_rad)
    } else {
        Default::default()
    };
    // Inside the ring every cell reads INSCRIBED, so cost cannot tell toward from away: from
    // there a circle's sample may not bring the centre closer to the nearest obstacle.
    let inside = cost_at(pose) >= INSCRIBED || !pressed.is_empty();
    let d0 = if inside && !boxed {
        nearest_lethal_m(crop, pose.x_m, pose.y_m, INSIDE_REACH_M)
    } else {
        0.0
    };
    let Some(fit) = sweep_parts(cmd, fp, crop.res, p) else {
        return stop(StopReason::Unsweepable);
    };
    // A box in contact past the cap is slowed until it fits: see the module doc.
    let fitted = fit.1 > 0.0 && in_contact(fp, crop, pose, &pressed, fit.1);
    let (parts, grow) = if fitted {
        let Some((slowed, fit)) = fit_contact(cmd, fp, crop.res, p) else {
            return stop(StopReason::Unsweepable);
        };
        cmd = slowed;
        fit
    } else {
        fit
    };
    // The stop time is the slowed command's.
    let Some(n) = sweep_samples(cmd, base, p) else {
        return stop(StopReason::Unsweepable);
    };
    // In collision at the sample `q`: the centre in the inscribed ring, or the outline on an
    // occupied cell of the crop. Exact, so a box has left what it starts on as soon as nothing is
    // under it, whatever is still within `grow` of it.
    let hit = |q: Pose2, c: u8| {
        c >= INSCRIBED || (boxed && fp.first_hit(crop, q.x_m, q.y_m, q.theta_rad).is_some())
    };
    let e = near_reach(cmd, fp, grow, p);
    // A reach that is not finite picks no cell near the outline (a NaN one matches none), so
    // nothing would be judged between samples.
    if boxed && !e.is_finite() {
        return stop(StopReason::Unsweepable);
    }
    // One pass over the samples for the centres' bounds, then one read of the cells in reach. A
    // circle reads none: the crop's cost is its whole check.
    let cells = if boxed {
        let pad = fp.circumscribed_m() + 2.0 * e;
        lethal_in(crop, sweep_box(cmd, pose, n, base, p, pad))
    } else {
        Vec::new()
    };
    let mut under: Vec<Cell> = Vec::new();
    let mut near: Vec<Cell> = Vec::new();
    let mut worst = 0u8;
    let mut q = pose;
    let mut left_ring = !inside;
    let to = |c: &Circle, q: Pose2| (q.x_m - c.x).hypot(q.y_m - c.y);
    for _ in 0..n {
        let from = q;
        under.clear();
        near.clear();
        for (cell, lx, ly) in fp.held(&cells, from.x_m, from.y_m, from.theta_rad, e) {
            let into = if fp.contains_local(lx, ly) {
                &mut under
            } else {
                &mut near
            };
            into.push(cell);
        }
        // Between samples only the outline is judged, and only near an occupied cell; whether
        // the base has left what it starts on is read at the samples.
        if !(under.is_empty() && near.is_empty()) {
            let poses =
                (1..parts).map(|j| base.step(from, cmd, p.sample_s * j as f64 / parts as f64));
            // Off everything, or past the cap (a box not in contact where it starts), the outline
            // grown by the rest of the step: it only adds stops.
            let grown_by = (left_ring || grow > 0.0).then_some(grow);
            if crosses_between(fp, &pressed, poses, grown_by, &under, &near) {
                return stop(StopReason::Collision);
            }
        }
        // The sample itself is judged against the crop, as the cells near it assume `base`
        // moves no faster than `cmd`; a base that does is still judged here.
        q = base.step(from, cmd, p.sample_s);
        // Inside a disc only a sample that does not close on its centre passes: leaving is fine.
        if keepouts
            .iter()
            .any(|c| c.contains(q.x_m, q.y_m) && to(c, q) < to(c, pose) - SHRINK_EPS_M)
        {
            return stop(StopReason::Keepout);
        }
        if p.unknown_policy == UnknownPolicy::Forbid && crop.cell_of(q.x_m, q.y_m).is_none() {
            return stop(StopReason::Collision);
        }
        let c = cost_at(q);
        // Past the cap the last capped step ends here.
        let grown_q = grow > 0.0 && fp.holds_any(&near, q.x_m, q.y_m, q.theta_rad, grow);
        let blocked = if left_ring {
            hit(q, c) || grown_q
        } else if !hit(q, c) {
            left_ring = true;
            grown_q
        } else if boxed {
            centre_blocked(c) || !fp.keeps_off(&pressed, crop, q.x_m, q.y_m, q.theta_rad) || grown_q
        } else {
            centre_blocked(c) || nearest_lethal_m(crop, q.x_m, q.y_m, d0 + 0.1) < d0 - SHRINK_EPS_M
        };
        if blocked {
            return stop(StopReason::Collision);
        }
        worst = worst.max(c);
    }
    let k = if inside {
        // Pressed against something: whatever may leave leaves slowly.
        p.slow_min_frac
    } else if worst > p.slow_cost_start && worst < INSCRIBED {
        let f = f64::from(worst - p.slow_cost_start)
            / f64::from(MAX_NON_INSCRIBED - p.slow_cost_start).max(1.0);
        1.0 - f.min(1.0) * (1.0 - p.slow_min_frac)
    } else {
        1.0
    };
    if k < 1.0 {
        return (
            DiffTwist {
                v: cmd.v * k,
                w: cmd.w * k,
            },
            Verdict::Slowed,
        );
    }
    if fitted {
        return (cmd, Verdict::Slowed);
    }
    if limited {
        return (cmd, Verdict::Limited);
    }
    (cmd, Verdict::Admit)
}

/// Whether a box at `pose` is on a cell (`pressed` holds those under it) or within `grow` of one.
fn in_contact(fp: &Footprint, crop: &Grid<u8>, pose: Pose2, pressed: &Pressed, grow: f64) -> bool {
    let pad = fp.circumscribed_m() + grow;
    let (x, y) = (pose.x_m, pose.y_m);
    let around = lethal_in(crop, [x - pad, x + pad, y - pad, y + pad]);
    !pressed.is_empty() || fp.holds_any(&around, x, y, pose.theta_rad, grow)
}

/// A box in contact past the cap, slowed on the same arc until a sample period needs at most
/// [`MAX_SWEEP_PARTS`] poses: the slowed command with its [`sweep_parts`]. `None` when it does not
/// fit.
fn fit_contact(
    mut cmd: DiffTwist,
    fp: &Footprint,
    res: f64,
    p: &GuardParams,
) -> Option<(DiffTwist, (usize, f64))> {
    // A sample period's travel scales with the twist; the ceiling may want a second pass.
    for _ in 0..2 {
        let k =
            MAX_SWEEP_PARTS as f64 / wanted_parts(sweep_travel(cmd, fp, p), SWEEP_STEP_CELLS * res);
        cmd = DiffTwist {
            v: cmd.v * k,
            w: cmd.w * k,
        };
        let fit = sweep_parts(cmd, fp, res, p)?;
        if fit.1 == 0.0 {
            return Some((cmd, fit));
        }
    }
    None
}

/// Whether the outline crosses one of `under` or `near` at one of `poses`: the outline grown by
/// `grown_by` when it is given, else a cell `pressed` does not allow
/// ([`Footprint::keeps_off_among`]).
fn crosses_between(
    fp: &Footprint,
    pressed: &Pressed,
    mut poses: impl Iterator<Item = Pose2>,
    grown_by: Option<f64>,
    under: &[Cell],
    near: &[Cell],
) -> bool {
    poses.any(|m| match grown_by {
        Some(grow) => {
            let grown = |cells: &[Cell]| fp.holds_any(cells, m.x_m, m.y_m, m.theta_rad, grow);
            grown(under) || grown(near)
        }
        None => {
            let deeper =
                |cells: &[Cell]| !fp.keeps_off_among(pressed, cells, m.x_m, m.y_m, m.theta_rad);
            deeper(under) || deeper(near)
        }
    })
}

/// How many samples sweep `cmd` to where it stops, `None` when that is no real count.
fn sweep_samples(cmd: DiffTwist, base: &impl Base, p: &GuardParams) -> Option<usize> {
    // A stop time that is negative or NaN (a base that brakes nothing) would cut the sweep short.
    let stop = base.stop_time(cmd);
    if stop.is_nan() || stop < 0.0 {
        return None;
    }
    let samples = ((stop + p.extra_horizon_s) / p.sample_s).ceil();
    // NaN compares false both ways: name it, or a NaN sample period would sweep one sample and
    // pass.
    if samples.is_nan() || samples > MAX_SWEEP_SAMPLES {
        return None;
    }
    Some(samples.max(1.0) as usize)
}

/// How many poses each sample period of a box sweep is judged at, and how far the outline is
/// grown at them: no point of the outline moves more than [`SWEEP_STEP_CELLS`] of a `res` cell
/// between two of them, or, past [`MAX_SWEEP_PARTS`], the outline is grown by the rest of the step.
/// `None` when that is no real count. A circle is judged at the samples alone.
fn sweep_parts(cmd: DiffTwist, fp: &Footprint, res: f64, p: &GuardParams) -> Option<(usize, f64)> {
    if fp.is_circle() {
        return Some((1, 0.0));
    }
    let travel = sweep_travel(cmd, fp, p);
    let step = SWEEP_STEP_CELLS * res;
    // NaN before `max`, which would take 1 over it.
    let wanted = wanted_parts(travel, step);
    if wanted.is_nan() {
        return None;
    }
    let wanted = wanted.max(1.0);
    if wanted <= MAX_SWEEP_PARTS as f64 {
        return Some((wanted as usize, 0.0));
    }
    // Every point the outline passes over within a step is within the step of the outline at its
    // end; the quarter cell is already allowed. An infinite travel (a sample period `validate`
    // takes, at a top speed) grows it past any cell: no real growth.
    let grow = travel / MAX_SWEEP_PARTS as f64 - step;
    grow.is_finite().then_some((MAX_SWEEP_PARTS, grow))
}

/// How far the outline's farthest point moves in a sample period.
fn sweep_travel(cmd: DiffTwist, fp: &Footprint, p: &GuardParams) -> f64 {
    // A point r from the turn centre moves at most |v| + |w| r: the corner is the farthest.
    (cmd.v.abs() + cmd.w.abs() * fp.circumscribed_m()) * p.sample_s
}

/// How many steps of `step` a period's `travel` takes, rounded up.
fn wanted_parts(travel: f64, step: f64) -> f64 {
    (travel / step - PARTS_EPS).ceil()
}

/// How far an occupied cell may be from the outline (grown by `grow`) at a sample and still come
/// under it before the next one.
fn near_reach(cmd: DiffTwist, fp: &Footprint, grow: f64, p: &GuardParams) -> f64 {
    let r = fp.circumscribed_m();
    // A cell under the (grown) outline at any time in a sample period is within this of it at the
    // period's start: in the base frame it moves at most |v| + |w| |p|, and |p| changes by |v|
    // alone.
    let reach =
        (cmd.v.abs() + cmd.w.abs() * (r + 2.0 * grow + cmd.v.abs() * p.sample_s)) * p.sample_s;
    reach + grow + NEAR_SLACK_M
}

/// The box `[x0, x1, y0, y1]` round the centre at `pose` and at each of `cmd`'s `n` samples,
/// padded by `pad`.
fn sweep_box(
    cmd: DiffTwist,
    pose: Pose2,
    n: usize,
    base: &impl Base,
    p: &GuardParams,
    pad: f64,
) -> [f64; 4] {
    let mut q = pose;
    let mut b = [pose.x_m, pose.x_m, pose.y_m, pose.y_m];
    for _ in 0..n {
        q = base.step(q, cmd, p.sample_s);
        b = [
            b[0].min(q.x_m),
            b[1].max(q.x_m),
            b[2].min(q.y_m),
            b[3].max(q.y_m),
        ];
    }
    [b[0] - pad, b[1] + pad, b[2] - pad, b[3] + pad]
}

/// The lowest speed limit on `cmd`'s sweep from `pose` (the centre at `pose` and at every
/// sample): `Some(None)` with no zone on it, `None` when the sweep cannot be sampled.
fn sweep_limit(
    zones: &SpeedZones,
    cmd: DiffTwist,
    pose: Pose2,
    base: &impl Base,
    p: &GuardParams,
) -> Option<Option<f64>> {
    let n = sweep_samples(cmd, base, p)?;
    let mut limit = zones.limit_at(pose.x_m, pose.y_m);
    let mut q = pose;
    for _ in 0..n {
        q = base.step(q, cmd, p.sample_s);
        if let Some(l) = zones.limit_at(q.x_m, q.y_m) {
            limit = Some(limit.map_or(l, |m: f64| m.min(l)));
        }
    }
    Some(limit)
}

/// The first occupied cell `fp` covers turning in place at `(x, y)` from `from` through `by`
/// radians (signed; `w` says which way a zero turn goes), the sweep run [`TRIM_MARGIN_RAD`] past
/// both ends. What the guard admits a known turn on and the planner plans one on.
pub(crate) fn arc_hit(
    fp: &Footprint,
    cost: &Grid<u8>,
    x: f64,
    y: f64,
    from: f64,
    by: f64,
    w: f64,
) -> Option<crate::footprint::Hit> {
    let m = TRIM_MARGIN_RAD.copysign(if by == 0.0 { w } else { by });
    fp.sweep_hit(cost, x, y, from - m, by + 2.0 * m)
}

/// Whether a turn in place at `pose` through `by` radians (`w` says which way a zero turn goes)
/// sweeps no occupied cell: what the guard admits a turn with a target on where the corner circle
/// is blocked, and what MPPI hands RPP only when it holds.
pub(crate) fn turn_clear(fp: &Footprint, crop: &Grid<u8>, pose: Pose2, by: f64, w: f64) -> bool {
    arc_hit(fp, crop, pose.x_m, pose.y_m, pose.theta_rad, by, w).is_none()
}

/// The signed turn from `from` to `to` the way `w` turns: the long way round if `w` points so.
fn turn_arc(from: f64, to: f64, w: f64) -> f64 {
    let d = crate::wrap(to - from);
    if d * w < 0.0 {
        d - std::f64::consts::TAU.copysign(d)
    } else {
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::costmap::{CostParams, costmap};
    use crate::follow::{DiffDriveBase, Limits};
    use crate::test_support::base;

    /// 4 x 4 m at 0.05, centred on the origin, with a wall cell at `(x, 0)`.
    fn crop_with_wall_at(x: f64) -> Grid<u8> {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        let (ix, _) = g.cell_of(x, 0.0).unwrap();
        for iy in 30..50 {
            g.data[iy * 80 + ix] = 54;
        }
        costmap(&g, &CostParams::default())
    }

    #[test]
    fn a_twist_into_a_wall_inside_the_stop_sweep_is_stopped() {
        let fwd = DiffTwist { v: 0.3, w: 0.0 };
        // Stop time 0.375 s + 0.3 s at 0.3 m/s sweeps 0.2 m; the inscribed ring starts 0.42 m
        // before the wall.
        let near = crop_with_wall_at(0.55);
        let (out, v) = guard(
            fwd,
            Pose2::default(),
            Some(&near),
            0,
            &[],
            &base(),
            &GuardParams::default(),
        );
        assert_eq!(v, Verdict::Stopped(StopReason::Collision));
        assert_eq!(out, DiffTwist::ZERO);
        let far = crop_with_wall_at(1.5);
        let (out, v) = guard(
            fwd,
            Pose2::default(),
            Some(&far),
            0,
            &[],
            &base(),
            &GuardParams::default(),
        );
        assert_eq!(v, Verdict::Admit);
        assert_eq!(out, fwd);
        // Backing away from the near wall is fine.
        let back = DiffTwist { v: -0.2, w: 0.0 };
        assert_eq!(
            guard(
                back,
                Pose2::default(),
                Some(&near),
                0,
                &[],
                &base(),
                &GuardParams::default()
            )
            .1,
            Verdict::Admit
        );
    }

    /// Centre 0.40 m from a wall, inside the 0.42 m ring: every cell of a sweep toward it reads
    /// 253, so cost alone admitted it at full speed.
    #[test]
    fn from_inside_the_ring_only_motion_that_does_not_close_on_the_obstacle_is_admitted() {
        let c = crop_with_wall_at(0.40);
        assert_eq!(c.at_xy(0.0, 0.0), Some(INSCRIBED));
        let p = GuardParams::default();
        let fwd = DiffTwist { v: 0.3, w: 0.0 };
        assert_eq!(
            guard(fwd, Pose2::default(), Some(&c), 0, &[], &base(), &p),
            (DiffTwist::ZERO, Verdict::Stopped(StopReason::Collision))
        );
        // A slow creep is caught too: the distance is judged against the start's.
        let creep = DiffTwist { v: 0.02, w: 0.0 };
        assert_eq!(
            guard(creep, Pose2::default(), Some(&c), 0, &[], &base(), &p).1,
            Verdict::Stopped(StopReason::Collision)
        );
        // An arc that still closes on the wall is refused.
        let arc = DiffTwist { v: 0.3, w: 0.4 };
        assert_eq!(
            guard(arc, Pose2::default(), Some(&c), 0, &[], &base(), &p).1,
            Verdict::Stopped(StopReason::Collision)
        );
        // Backing away and turning in place leave, at the slow fraction.
        let back = DiffTwist { v: -0.2, w: 0.0 };
        assert_eq!(
            guard(back, Pose2::default(), Some(&c), 0, &[], &base(), &p),
            (DiffTwist { v: -0.1, w: 0.0 }, Verdict::Slowed)
        );
        let spin = DiffTwist { v: 0.0, w: 0.6 };
        assert_eq!(
            guard(spin, Pose2::default(), Some(&c), 0, &[], &base(), &p),
            (DiffTwist { v: 0.0, w: 0.3 }, Verdict::Slowed)
        );
        // Sliding along the wall (facing +y) neither closes nor is refused.
        let along = Pose2 {
            theta_rad: std::f64::consts::FRAC_PI_2,
            ..Pose2::default()
        };
        assert_eq!(
            guard(
                DiffTwist { v: 0.1, w: 0.0 },
                along,
                Some(&c),
                0,
                &[],
                &base(),
                &p
            )
            .1,
            Verdict::Slowed
        );
    }

    #[test]
    fn a_stale_or_missing_costmap_stops_the_base() {
        let fwd = DiffTwist { v: 0.3, w: 0.0 };
        let far = crop_with_wall_at(1.5);
        let p = GuardParams::default();
        assert_eq!(
            guard(fwd, Pose2::default(), Some(&far), 1501, &[], &base(), &p).1,
            Verdict::Stopped(StopReason::StaleCostmap)
        );
        assert_eq!(
            guard(fwd, Pose2::default(), Some(&far), 1500, &[], &base(), &p).1,
            Verdict::Admit
        );
        assert_eq!(
            guard(fwd, Pose2::default(), None, 0, &[], &base(), &p).1,
            Verdict::Stopped(StopReason::NoCostmap)
        );
    }

    #[test]
    fn a_sweep_into_a_keepout_is_stopped_and_one_leaving_it_admitted() {
        let free = crop_with_wall_at(1.9);
        let p = GuardParams::default();
        let fwd = DiffTwist { v: 0.3, w: 0.0 };
        let ahead = Circle {
            x: 0.5,
            y: 0.0,
            r: 0.4,
        };
        // The sweep (0.2 m) reaches the disc's edge at 0.1 m: stopped, though the cost is free.
        assert_eq!(
            guard(fwd, Pose2::default(), Some(&free), 0, &[ahead], &base(), &p),
            (DiffTwist::ZERO, Verdict::Stopped(StopReason::Keepout))
        );
        // A disc behind is not in the way.
        let behind = Circle { x: -0.5, ..ahead };
        assert_eq!(
            guard(
                fwd,
                Pose2::default(),
                Some(&free),
                0,
                &[behind],
                &base(),
                &p
            )
            .1,
            Verdict::Admit
        );
        // Already inside (an operator drove in): backing out passes, going deeper does not.
        let around = Circle { x: 0.2, ..ahead };
        let back = DiffTwist { v: -0.2, w: 0.0 };
        assert_eq!(
            guard(
                back,
                Pose2::default(),
                Some(&free),
                0,
                &[around],
                &base(),
                &p
            )
            .1,
            Verdict::Admit
        );
        assert_eq!(
            guard(
                fwd,
                Pose2::default(),
                Some(&free),
                0,
                &[around],
                &base(),
                &p
            )
            .1,
            Verdict::Stopped(StopReason::Keepout)
        );
    }

    #[test]
    fn the_speed_drops_near_cost() {
        // The wall cell centred at 0.675 m: the 0.21 m sweep ends 0.45 m from it, in its
        // inflation (cost 223) but short of its inscribed ring.
        let c = crop_with_wall_at(0.68);
        let fwd = DiffTwist { v: 0.3, w: 0.1 };
        let (out, v) = guard(
            fwd,
            Pose2::default(),
            Some(&c),
            0,
            &[],
            &base(),
            &GuardParams::default(),
        );
        assert_eq!(v, Verdict::Slowed);
        assert!(out.v < 0.3 && out.v >= 0.15, "{out:?}");
        assert!(
            (out.w / out.v - fwd.w / fwd.v).abs() < 1e-9,
            "curvature kept"
        );
    }

    /// A 4 x 4 m crop with nothing in it but an unknown strip at x in [0.2, 0.4).
    fn crop_with_unknown_strip(policy: crate::costmap::UnknownPolicy) -> Grid<u8> {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        for iy in 0..80 {
            for ix in 44..48 {
                g.data[iy * 80 + ix] = crate::cells::GRID_UNKNOWN;
            }
        }
        costmap(
            &g,
            &CostParams {
                unknown_policy: policy,
                ..CostParams::default()
            },
        )
    }

    #[test]
    fn unknown_ahead_stops_only_under_forbid() {
        use crate::costmap::UnknownPolicy::{Forbid, Traverse};
        let fwd = DiffTwist { v: 0.3, w: 0.0 };
        let run = |policy| {
            let crop = crop_with_unknown_strip(policy);
            let p = GuardParams {
                unknown_policy: policy,
                ..GuardParams::default()
            };
            guard(fwd, Pose2::default(), Some(&crop), 0, &[], &base(), &p).1
        };
        assert_eq!(run(Forbid), Verdict::Stopped(StopReason::Collision));
        assert_ne!(run(Traverse), Verdict::Stopped(StopReason::Collision));
    }

    #[test]
    fn leaving_the_crop_stops_only_under_forbid() {
        use crate::costmap::UnknownPolicy::{Forbid, Traverse};
        let fwd = DiffTwist { v: 0.3, w: 0.0 };
        // A 1 m crop, the base 0.1 m from its +x edge: the sweep (about 0.2 m) leaves it.
        let crop = Grid::new(-0.9, -0.5, 0.05, 20, 20, 0u8);
        let run = |policy| {
            let p = GuardParams {
                unknown_policy: policy,
                ..GuardParams::default()
            };
            guard(fwd, Pose2::default(), Some(&crop), 0, &[], &base(), &p).1
        };
        assert_eq!(run(Forbid), Verdict::Stopped(StopReason::Collision));
        assert_eq!(run(Traverse), Verdict::Admit);
    }

    /// The planner's 0.7 m corridor as a crop: wall cells' centres 0.375 m either side of y = 0.
    fn corridor_crop(fp: Footprint) -> Grid<u8> {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        for iy in (0..33).chain(47..80) {
            for ix in 0..80 {
                g.data[iy * 80 + ix] = 54;
            }
        }
        costmap(
            &g,
            &CostParams {
                footprint: fp,
                ..CostParams::default()
            },
        )
    }

    fn boxed() -> GuardParams {
        GuardParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..GuardParams::default()
        }
    }

    /// Jambs along x at y = +-0.425 m, as in a 0.8 m doorway, and `extra` cells: the corner
    /// circle (0.4714 m) at the origin reaches the jambs, the box (half-width 0.315 m) does not.
    fn doorway_crop(extra: &[(f64, f64)]) -> Grid<u8> {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        for ix in 34..46 {
            g.data[48 * 80 + ix] = 54;
            g.data[31 * 80 + ix] = 54;
        }
        for &(x, y) in extra {
            let (ix, iy) = g.cell_of(x, y).unwrap();
            g.data[iy * 80 + ix] = 54;
        }
        costmap(
            &g,
            &CostParams {
                footprint: crate::footprint::REFERENCE_BOX,
                ..CostParams::default()
            },
        )
    }

    /// The trim onto the goal's heading in a doorway, 0.15 rad back to 0: admitted when the box
    /// swept over that arc is clear though the circle is not; refused with no known stop, and when
    /// a cell (centre (0.325, -0.275)) is under the box at the end of the arc but not at its start.
    #[test]
    fn a_trim_turn_needs_only_its_own_arc_clear() {
        let p = boxed();
        let trim = DiffTwist { v: 0.0, w: -0.2 };
        let pose = Pose2 {
            theta_rad: 0.15,
            ..Pose2::default()
        };
        let aimed = Aimed {
            cmd: trim,
            turn_to: Some(0.0),
        };
        let clear = doorway_crop(&[]);
        let bx = crate::footprint::REFERENCE_BOX;
        assert!(
            bx.turn_hit(&clear, 0.0, 0.0).is_some(),
            "the circle reaches the jambs"
        );
        assert_eq!(
            guard_aimed(aimed, pose, Some(&clear), 0, &[], &base(), &p),
            (trim, Verdict::Admit)
        );
        assert_eq!(
            guard(trim, pose, Some(&clear), 0, &[], &base(), &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        let speck = doorway_crop(&[(0.33, -0.27)]);
        assert!(
            bx.first_hit(&speck, 0.0, 0.0, 0.15).is_none(),
            "clear at the start"
        );
        assert!(
            bx.first_hit(&speck, 0.0, 0.0, 0.0).is_some(),
            "on it at the end"
        );
        assert_eq!(
            guard_aimed(aimed, pose, Some(&speck), 0, &[], &base(), &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        // A cell the box would cover 3 deg past the target (centre (0.325, -0.325)): inside the
        // margin for the yaw estimate's error, so the trim is refused.
        let past = doorway_crop(&[(0.33, -0.33)]);
        assert!(
            bx.first_hit(&past, 0.0, 0.0, 0.0).is_none(),
            "clear at the target"
        );
        assert!(bx.first_hit(&past, 0.0, 0.0, -TRIM_MARGIN_RAD).is_some());
        assert_eq!(
            guard_aimed(aimed, pose, Some(&past), 0, &[], &base(), &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        // The other way round the arc is the long one, through both jambs.
        let wrong = Aimed {
            cmd: DiffTwist { v: 0.0, w: 0.2 },
            ..aimed
        };
        assert_eq!(
            guard_aimed(wrong, pose, Some(&clear), 0, &[], &base(), &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
    }

    #[test]
    fn the_box_drives_down_a_corridor_it_fits_but_may_not_turn_in_it() {
        let c = corridor_crop(crate::footprint::REFERENCE_BOX);
        let p = boxed();
        let fwd = DiffTwist { v: 0.2, w: 0.0 };
        assert_eq!(
            guard(fwd, Pose2::default(), Some(&c), 0, &[], &base(), &p),
            (fwd, Verdict::Admit)
        );
        // Wall cells 0.375 m away, inside the 0.471 m circle a corner sweeps.
        let spin = DiffTwist { v: 0.0, w: 0.4 };
        assert_eq!(
            guard(spin, Pose2::default(), Some(&c), 0, &[], &base(), &p),
            (DiffTwist::ZERO, Verdict::Stopped(StopReason::TurnBlocked))
        );
        // Facing the wall the side is clear but the nose is on it.
        let across = Pose2 {
            theta_rad: std::f64::consts::FRAC_PI_2,
            ..Pose2::default()
        };
        assert_eq!(
            guard(fwd, across, Some(&c), 0, &[], &base(), &p).1,
            Verdict::Stopped(StopReason::Collision)
        );
    }

    /// A keep-out set arrives with a zone just ahead of a box driving at it: painted into the
    /// crop's logits (`ZoneLayer::paint`), the next twist is stopped as a collision; the crop
    /// before the set, or with the zone out of reach, admits the same twist.
    #[test]
    fn the_guard_stops_a_twist_into_a_new_zone() {
        let fp = crate::footprint::REFERENCE_BOX;
        let params = CostParams {
            footprint: fp,
            ..CostParams::default()
        };
        let logits = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        let crop_with = |near_x: f64| {
            let mut l = logits.clone();
            crate::zones::ZoneLayer::new(
                vec![vec![
                    [near_x, -0.3],
                    [near_x + 0.4, -0.3],
                    [near_x + 0.4, 0.3],
                    [near_x, 0.3],
                ]],
                crate::zones::DEFAULT_MARGIN_M,
                1,
            )
            .unwrap()
            .paint(&mut l);
            costmap(&l, &params)
        };
        let fwd = DiffTwist { v: 0.2, w: 0.0 };
        let p = boxed();
        let before = costmap(&logits, &params);
        assert_eq!(
            guard(fwd, Pose2::default(), Some(&before), 0, &[], &base(), &p),
            (fwd, Verdict::Admit)
        );
        // The zone's edge 0.15 m past the 0.3507 m nose: its margin cells start at x 0.35.
        assert_eq!(
            guard(
                fwd,
                Pose2::default(),
                Some(&crop_with(0.5)),
                0,
                &[],
                &base(),
                &p
            ),
            (DiffTwist::ZERO, Verdict::Stopped(StopReason::Collision))
        );
        assert_eq!(
            guard(
                fwd,
                Pose2::default(),
                Some(&crop_with(1.5)),
                0,
                &[],
                &base(),
                &p
            ),
            (fwd, Verdict::Admit)
        );
    }

    /// A spin with a wall 0.425 m ahead: past the box's 0.3507 m nose, inside its 0.4714 m
    /// circumscribed circle. Refused for the box as a blocked turn, admitted for the default
    /// 0.42 m circle (the circle sweeps nothing new).
    #[test]
    fn a_turn_in_place_needs_the_circumscribed_circle_clear() {
        let c = crop_with_wall_at(0.43);
        let spin = DiffTwist { v: 0.0, w: 0.4 };
        assert_eq!(
            guard(spin, Pose2::default(), Some(&c), 0, &[], &base(), &boxed()).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        let far = crop_with_wall_at(0.55);
        assert_ne!(
            guard(
                spin,
                Pose2::default(),
                Some(&far),
                0,
                &[],
                &base(),
                &boxed()
            )
            .1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        assert_ne!(
            guard(
                spin,
                Pose2::default(),
                Some(&c),
                0,
                &[],
                &base(),
                &GuardParams::default()
            )
            .1,
            Verdict::Stopped(StopReason::Collision)
        );
    }

    /// A box already on a cell beside it (a speck under the side): driving away is admitted,
    /// driving the side further onto it is not.
    #[test]
    fn a_box_pressed_against_a_cell_may_only_leave_it() {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        let (ix, iy) = g.cell_of(0.0, 0.26).unwrap();
        g.data[iy * 80 + ix] = 54;
        let c = costmap(
            &g,
            &CostParams {
                footprint: crate::footprint::REFERENCE_BOX,
                ..CostParams::default()
            },
        );
        let p = boxed();
        let away = Pose2 {
            theta_rad: -std::f64::consts::FRAC_PI_2,
            ..Pose2::default()
        };
        assert_ne!(
            guard(
                DiffTwist { v: 0.2, w: 0.0 },
                away,
                Some(&c),
                0,
                &[],
                &base(),
                &p
            )
            .1,
            Verdict::Stopped(StopReason::Collision)
        );
        let toward = Pose2 {
            theta_rad: std::f64::consts::FRAC_PI_2,
            ..Pose2::default()
        };
        assert_eq!(
            guard(
                DiffTwist { v: 0.2, w: 0.0 },
                toward,
                Some(&c),
                0,
                &[],
                &base(),
                &p
            )
            .1,
            Verdict::Stopped(StopReason::Collision)
        );
    }

    /// Two cases, closed loop: the base already has a cell under its left side at y 0.275 (one
    /// cell, or a long strip), and a post sits 0.035 m past its nose at the right front corner.
    /// Driving on must never bring the post under the box. Judging by the nearest cell's centre
    /// distance alone would, since the nearest cell stays the side one.
    fn pressed_drive(strip: bool, v: f64) {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        let mut post = g.clone();
        let (px, py) = g.cell_of(0.425, -0.275).unwrap();
        g.data[py * 80 + px] = 54;
        post.data[py * 80 + px] = 54;
        let (sx, sy) = g.cell_of(0.025, 0.275).unwrap();
        if strip {
            for x in 0..80 {
                g.data[sy * 80 + x] = 54;
            }
        } else {
            g.data[sy * 80 + sx] = 54;
        }
        let fp = crate::footprint::REFERENCE_BOX;
        let params = CostParams {
            footprint: fp,
            ..CostParams::default()
        };
        let (c, post) = (costmap(&g, &params), costmap(&post, &params));
        let p = boxed();
        // Nose 0.3507 m ahead: 0.035 m short of the post's centre at 0.425; the side cell just
        // behind the axle, so driving on moves the centre AWAY from it.
        let mut pose = Pose2 {
            x_m: 0.425 - 0.3507 - 0.035,
            ..Pose2::default()
        };
        assert!(
            fp.first_hit(&c, pose.x_m, pose.y_m, 0.0).is_some(),
            "pressed"
        );
        for _ in 0..200 {
            assert!(
                fp.first_hit(&post, pose.x_m, pose.y_m, 0.0).is_none(),
                "strip {strip} v {v}: post under the box at x {:.3}",
                pose.x_m
            );
            let (out, _) = guard(DiffTwist { v, w: 0.0 }, pose, Some(&c), 0, &[], &base(), &p);
            if out.is_zero() {
                break;
            }
            pose = base().step(pose, out, 0.05);
        }
        // Never past the post: its cell centre enters at a 0.035 m advance.
        let moved = pose.x_m - (0.425 - 0.3507 - 0.035);
        assert!(moved < 0.035, "strip {strip} v {v}: moved {moved:.3}");
    }

    /// A strip under the left side, 0.04 m in (a wall 4 cm inside the padded side), and nothing
    /// else: a box on it may slide along it either way, but neither close on it nor turn.
    fn on_a_wall() -> (Grid<u8>, Pose2) {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        let (_, sy) = g.cell_of(0.0, 0.275).unwrap();
        for x in 0..80 {
            g.data[sy * 80 + x] = 54;
        }
        let params = CostParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..CostParams::default()
        };
        (costmap(&g, &params), Pose2::default())
    }

    /// Closed loop at 0.05 s: how far `cmd` carries the base before the guard stops it.
    fn travel(c: &Grid<u8>, start: Pose2, cmd: DiffTwist, ticks: usize) -> f64 {
        let mut pose = start;
        for _ in 0..ticks {
            let (out, _) = guard(cmd, pose, Some(c), 0, &[], &base(), &boxed());
            if out.is_zero() {
                break;
            }
            pose = base().step(pose, out, 0.05);
        }
        (pose.x_m - start.x_m).hypot(pose.y_m - start.y_m)
    }

    #[test]
    fn a_box_on_a_wall_at_its_side_slides_along_it_but_never_closes_on_it() {
        let (c, pose) = on_a_wall();
        let fp = crate::footprint::REFERENCE_BOX;
        assert!(fp.first_hit(&c, 0.0, 0.0, 0.0).is_some(), "pressed");
        // Pressed, so slowed to half: 40 ticks at 0.1 m/s is 0.2 m.
        let fwd = travel(&c, pose, DiffTwist { v: 0.2, w: 0.0 }, 40);
        assert!(fwd > 0.19, "forward {fwd:.3}");
        let back = travel(&c, pose, DiffTwist { v: -0.1, w: 0.0 }, 40);
        assert!(back > 0.09, "reverse {back:.3}");
        // Toward the wall the nose closes on it, away from it the rear does; a spin sweeps it.
        for w in [0.3, -0.3] {
            assert_eq!(
                guard(
                    DiffTwist { v: 0.2, w },
                    pose,
                    Some(&c),
                    0,
                    &[],
                    &base(),
                    &boxed()
                )
                .1,
                Verdict::Stopped(StopReason::Collision),
                "arc w {w}"
            );
        }
        assert_eq!(
            guard(
                DiffTwist { v: 0.0, w: 0.3 },
                pose,
                Some(&c),
                0,
                &[],
                &base(),
                &boxed()
            )
            .1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
    }

    /// The wall leans in by one cell ahead: the slide stops before the deeper cell comes under.
    #[test]
    fn a_slide_stops_where_the_wall_comes_deeper() {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        let (_, sy) = g.cell_of(0.0, 0.275).unwrap();
        for x in 0..80 {
            g.data[sy * 80 + x] = 54;
        }
        // From x 0.6 the wall is one cell further in (centre y 0.225).
        for x in 52..80 {
            g.data[(sy - 1) * 80 + x] = 54;
        }
        let params = CostParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..CostParams::default()
        };
        let c = costmap(&g, &params);
        let d = travel(&c, Pose2::default(), DiffTwist { v: 0.2, w: 0.0 }, 200);
        // The deeper cell's centre (x 0.625) is under the 0.3507 m nose after 0.27 m; the sweep's
        // look-ahead stops the base short of that.
        assert!(d > 0.1 && d < 0.275, "slid {d:.3}");
    }

    #[test]
    fn a_pressed_box_creeping_on_is_stopped_before_a_post_at_its_nose() {
        pressed_drive(false, 0.05);
    }

    #[test]
    fn a_box_sliding_along_a_wall_is_stopped_before_a_post_at_its_far_corner() {
        pressed_drive(true, 0.2);
    }

    /// Two 3-cell runs in contact along the left side, 0.01 m in at the rear and 0.06 m ahead:
    /// an arc swinging the rear toward the wall is refused although the rear cell would stay
    /// shallower than the front one. A cell already under the box may not deepen at all.
    #[test]
    fn a_contact_cell_may_not_deepen_even_within_the_sides_deepest() {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        for (x, y) in [
            (-0.075, 0.275),
            (-0.025, 0.275),
            (0.025, 0.275),
            (0.175, 0.225),
            (0.225, 0.225),
            (0.275, 0.225),
        ] {
            let (ix, iy) = g.cell_of(x, y).unwrap();
            g.data[iy * 80 + ix] = 54;
        }
        let params = CostParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..CostParams::default()
        };
        let c = costmap(&g, &params);
        let pose = Pose2 {
            y_m: -0.03,
            ..Pose2::default()
        };
        assert_eq!(
            guard(
                DiffTwist { v: 0.05, w: -0.3 },
                pose,
                Some(&c),
                0,
                &[],
                &base(),
                &boxed()
            )
            .1,
            Verdict::Stopped(StopReason::Collision)
        );
        assert_ne!(
            travel(&c, pose, DiffTwist { v: 0.1, w: 0.0 }, 10),
            0.0,
            "a straight slide is still admitted"
        );
    }

    /// A box costmap with occupied cells at `cells` (world centres).
    fn box_crop(cells: &[(f64, f64)]) -> Grid<u8> {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        for &(x, y) in cells {
            let (ix, iy) = g.cell_of(x, y).unwrap();
            g.data[iy * 80 + ix] = 54;
        }
        costmap(
            &g,
            &CostParams {
                footprint: crate::footprint::REFERENCE_BOX,
                ..CostParams::default()
            },
        )
    }

    /// A cell at the rear-left corner, 0.02 m past the rear edge and 0.04 m past the left side.
    /// An arc swinging the rear toward the wall shrinks its rear depth while
    /// it goes deeper past the left: refused, although its depth to the nearest side shrinks.
    #[test]
    fn a_corner_cell_may_not_go_deeper_past_the_contact_side_on_an_arc() {
        let c = box_crop(&[(-0.075, 0.275)]);
        let pose = Pose2 {
            x_m: 0.0157,
            ..Pose2::default()
        };
        assert!(
            crate::footprint::REFERENCE_BOX
                .first_hit(&c, pose.x_m, 0.0, 0.0)
                .is_some()
        );
        assert_eq!(
            guard(
                DiffTwist { v: 0.1, w: -0.5 },
                pose,
                Some(&c),
                0,
                &[],
                &base(),
                &boxed()
            )
            .1,
            Verdict::Stopped(StopReason::Collision)
        );
    }

    /// In contact at the left side (0.04 m) and a post just outside it near the nose.
    /// An arc toward the post swings the nose onto it no deeper than the contact: closing on
    /// it, not sliding, so refused; driving straight on is still a slide.
    #[test]
    fn a_new_cell_comes_under_the_side_only_on_a_straight_slide() {
        let c = box_crop(&[
            (-0.075, 0.275),
            (-0.025, 0.275),
            (0.025, 0.275),
            (0.325, 0.325),
        ]);
        let pose = Pose2::default();
        assert_eq!(
            guard(
                DiffTwist { v: 0.1, w: 0.3 },
                pose,
                Some(&c),
                0,
                &[],
                &base(),
                &boxed()
            )
            .1,
            Verdict::Stopped(StopReason::Collision)
        );
        assert_ne!(
            guard(
                DiffTwist { v: 0.1, w: 0.0 },
                pose,
                Some(&c),
                0,
                &[],
                &base(),
                &boxed()
            )
            .1,
            Verdict::Stopped(StopReason::Collision)
        );
    }

    /// A spurious strip 0.14 m inside the left side (deeper than the padding plus a cell)
    /// and a post 0.09 m inside, 0.3 m ahead: a straight slide must not
    /// bring the post under the box.
    #[test]
    fn a_deep_spurious_strip_sets_no_slide_depth_for_a_post() {
        let mut cells: Vec<(f64, f64)> = (0..80)
            .map(|i| (-2.0 + 0.025 + i as f64 * 0.05, 0.175))
            .collect();
        cells.push((0.675, 0.225));
        let c = box_crop(&cells);
        let fp = crate::footprint::REFERENCE_BOX;
        // Centres: strip at y 0.175 (0.14 m inside 0.315), post at y 0.225 (0.09 m inside).
        let post = box_crop(&[(0.675, 0.225)]);
        let mut pose = Pose2::default();
        for _ in 0..200 {
            assert!(
                fp.first_hit(&post, pose.x_m, pose.y_m, 0.0).is_none(),
                "post under the box at x {:.3}",
                pose.x_m
            );
            let (out, _) = guard(
                DiffTwist { v: 0.2, w: 0.0 },
                pose,
                Some(&c),
                0,
                &[],
                &base(),
                &boxed(),
            );
            if out.is_zero() {
                break;
            }
            pose = base().step(pose, out, 0.05);
        }
    }

    /// One speck is no contact run, 0.19 m in or 0.04 m in: nothing new may come under the
    /// box, a post in line with the speck included.
    #[test]
    fn a_lone_speck_sets_no_slide_depth() {
        for speck in [(0.025, 0.125), (0.025, 0.275)] {
            lone_speck_then_post(speck);
        }
    }

    fn lone_speck_then_post(speck: (f64, f64)) {
        let c = box_crop(&[speck, (0.425, 0.275)]);
        let post = box_crop(&[(0.425, 0.275)]);
        let fp = crate::footprint::REFERENCE_BOX;
        let mut pose = Pose2::default();
        for _ in 0..200 {
            assert!(
                fp.first_hit(&post, pose.x_m, pose.y_m, 0.0).is_none(),
                "post under the box at x {:.3}",
                pose.x_m
            );
            let (out, _) = guard(
                DiffTwist { v: 0.2, w: 0.0 },
                pose,
                Some(&c),
                0,
                &[],
                &base(),
                &boxed(),
            );
            if out.is_zero() {
                break;
            }
            pose = base().step(pose, out, 0.05);
        }
    }

    /// A crop with occupied cells at these centres, costed for the box.
    fn cells_crop(cells: &[(f64, f64)]) -> Grid<u8> {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        for &(x, y) in cells {
            let (ix, iy) = g.cell_of(x, y).unwrap();
            g.data[iy * 80 + ix] = 54;
        }
        costmap(
            &g,
            &CostParams {
                footprint: crate::footprint::REFERENCE_BOX,
                ..CostParams::default()
            },
        )
    }

    fn stopped(v: Verdict) -> bool {
        matches!(v, Verdict::Stopped(_))
    }

    /// A path that opens with a quarter turn left: a cell behind, inside the corner circle but off
    /// the arc, admits it; one on the arc, or within 3 deg past its end, holds it.
    #[test]
    fn an_opening_turn_is_judged_on_its_own_arc() {
        use crate::follow::{FollowParams, Follower};
        use std::f64::consts::FRAC_PI_2;
        let (p, b, bx) = (boxed(), base(), crate::footprint::REFERENCE_BOX);
        let mut f = Follower::new(FollowParams::default());
        let path = [(0.0, 0.0), (0.0, 2.0)];
        let at = Pose2::default();
        let cmd = f.step(at, &path, FRAC_PI_2, 0, &b.limits, 0.05);
        let aimed = Aimed {
            cmd,
            turn_to: f.turning_to(),
        };
        let behind = cells_crop(&[(-0.425, -0.025)]);
        assert!(
            bx.turn_hit(&behind, 0.0, 0.0).is_some(),
            "inside the circle"
        );
        assert_eq!(
            guard(cmd, at, Some(&behind), 0, &[], &b, &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        let (_, v) = guard_aimed(aimed, at, Some(&behind), 0, &[], &b, &p);
        assert!(!stopped(v), "{v:?}");
        // The arc's direction: the same target turned right is the long way, through the cell.
        let wrong = Aimed {
            cmd: DiffTwist { v: 0.0, w: -cmd.w },
            ..aimed
        };
        assert_eq!(
            guard_aimed(wrong, at, Some(&behind), 0, &[], &b, &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        let on_arc = cells_crop(&[(0.175, 0.375)]);
        assert!(
            bx.first_hit(&on_arc, 0.0, 0.0, 0.0).is_none(),
            "clear at the start"
        );
        assert_eq!(
            guard_aimed(aimed, at, Some(&on_arc), 0, &[], &b, &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        let past = cells_crop(&[(-0.325, 0.325)]);
        assert!(
            bx.first_hit(&past, 0.0, 0.0, FRAC_PI_2).is_none(),
            "clear at the target"
        );
        assert!(
            bx.first_hit(&past, 0.0, 0.0, FRAC_PI_2 + TRIM_MARGIN_RAD)
                .is_some()
        );
        assert_eq!(
            guard_aimed(aimed, at, Some(&past), 0, &[], &b, &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
    }

    /// RPP realigning in place at a 132 deg vertex: judged on that turn's arc, a cell behind it
    /// inside the corner circle lets it through with no hold; one on the arc, or within the
    /// margin past it, holds the turn.
    #[test]
    fn a_turn_in_place_mid_path_is_judged_on_its_own_arc() {
        use crate::follow::{Base, FollowParams, Follower};
        let (p, b, bx) = (boxed(), base(), crate::footprint::REFERENCE_BOX);
        let path = [(-1.0, 0.0), (0.0, 0.0), (-0.8, 0.9)];
        let goal_yaw = 0.9f64.atan2(-0.8);
        let start = Pose2 {
            x_m: -1.0,
            ..Pose2::default()
        };
        // Where, with nothing about, the first turn in place after driving starts and stops.
        let mut f = Follower::new(FollowParams::default());
        let (mut q, mut drove) = (start, false);
        let (at, cmd, to) = loop {
            let cmd = f.step(q, &path, goal_yaw, 0, &b.limits, 0.05);
            if drove && cmd.v == 0.0 && cmd.w != 0.0 {
                break (q, cmd, f.turning_to().expect("a mid-path turn's target"));
            }
            drove |= cmd.v > 0.0;
            assert!(!f.done(), "no turn in place mid-path");
            q = b.step(q, cmd, 0.05);
        };
        assert!(cmd.w > 0.0 && at.x_m > -0.5, "{at:?} {cmd:?}");
        let rel = |r: f64, deg: f64| {
            let a = at.theta_rad + deg.to_radians();
            (at.x_m + r * a.cos(), at.y_m + r * a.sin())
        };
        let aimed = Aimed {
            cmd,
            turn_to: Some(to),
        };
        // Behind on the right, clear of the box on the way in and out.
        let right = cells_crop(&[rel(0.43, -142.0)]);
        assert!(
            bx.turn_hit(&right, at.x_m, at.y_m).is_some(),
            "inside the circle"
        );
        assert_eq!(
            guard(cmd, at, Some(&right), 0, &[], &b, &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        let on_arc = cells_crop(&[rel(0.42, 75.0)]);
        assert!(
            bx.first_hit(&on_arc, at.x_m, at.y_m, at.theta_rad)
                .is_none()
        );
        assert_eq!(
            guard_aimed(aimed, at, Some(&on_arc), 0, &[], &b, &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        // A cell the exact arc misses and the box covers 2 deg past its end.
        let by = turn_arc(at.theta_rad, to, cmd.w);
        let mut one = Grid::new(-2.0, -2.0, 0.05, 80, 80, 0u8);
        let near = (0..80 * 80).find(|&i| {
            let (x, y) = one.center(i % 80, i / 80);
            if (x - at.x_m).hypot(y - at.y_m) > bx.circumscribed_m() {
                return false;
            }
            one.data.fill(0);
            one.data[i] = crate::costmap::LETHAL;
            bx.sweep_hit(&one, at.x_m, at.y_m, at.theta_rad, by)
                .is_none()
                && bx
                    .first_hit(&one, at.x_m, at.y_m, to + 2f64.to_radians())
                    .is_some()
        });
        let i = near.expect("a cell just past the arc");
        let past = cells_crop(&[one.center(i % 80, i / 80)]);
        assert_eq!(
            guard_aimed(aimed, at, Some(&past), 0, &[], &b, &p).1,
            Verdict::Stopped(StopReason::TurnBlocked)
        );
        // Closed loop past the right-hand cell: through the turn and on to the goal, never held.
        let mut f = Follower::new(FollowParams::default());
        let (mut q, mut blocked_turns) = (start, 0);
        for _ in 0..2000 {
            let cmd = f.step(q, &path, goal_yaw, 0, &b.limits, 0.05);
            if f.done() {
                break;
            }
            let spin = cmd.v == 0.0 && cmd.w != 0.0;
            blocked_turns += usize::from(spin && bx.turn_hit(&right, q.x_m, q.y_m).is_some());
            let aimed = Aimed {
                cmd,
                turn_to: f.turning_to(),
            };
            let (out, v) = guard_aimed(aimed, q, Some(&right), 0, &[], &b, &p);
            assert!(!stopped(v), "held at {q:?}: {v:?}");
            q = b.step(q, out, 0.05);
        }
        assert!(f.done(), "never arrived: {q:?}");
        assert!(blocked_turns > 0, "never turned with the circle blocked");
    }

    /// The final trim in the doorway at a slow 0.5 rad/s^2: the ticks winding it down after it
    /// is done are admitted on their own short arc, though the circle reaches both jambs.
    #[test]
    fn a_trim_winding_down_in_a_doorway_is_admitted() {
        use crate::follow::{Base, FollowParams, Follower};
        let b = DiffDriveBase {
            limits: Limits {
                a_ang: 0.5,
                ..Limits::default()
            },
        };
        let p = boxed();
        let clear = doorway_crop(&[]);
        let mut f = Follower::new(FollowParams::default());
        let path = [(0.0, 0.0), (0.01, 0.0)];
        let mut q = Pose2 {
            theta_rad: 0.15,
            ..Pose2::default()
        };
        let mut wind_down = 0;
        for _ in 0..200 {
            let cmd = f.step(q, &path, 0.0, 0, &b.limits, 0.05);
            wind_down += usize::from(f.done() && !cmd.is_zero());
            let aimed = Aimed {
                cmd,
                turn_to: f.turning_to(),
            };
            let (out, v) = guard_aimed(aimed, q, Some(&clear), 0, &[], &b, &p);
            assert!(!stopped(v), "held at {q:?}: {v:?}");
            q = b.step(q, out, 0.05);
        }
        assert!(f.done() && wind_down >= 2, "{wind_down}");
    }

    /// A base that refuses to be stepped for ever: a sweep that does not end fails the test, fast.
    struct Bounded {
        inner: DiffDriveBase,
        steps: std::cell::Cell<usize>,
        stop_s: Option<f64>,
        /// It moves this many times the twist it is sent: a base faster than its model.
        scale: f64,
    }

    impl Bounded {
        fn new(stop_s: Option<f64>) -> Self {
            Self {
                inner: base(),
                steps: std::cell::Cell::new(0),
                stop_s,
                scale: 1.0,
            }
        }
    }

    impl Base for Bounded {
        fn limits(&self) -> Limits {
            self.inner.limits
        }
        fn step(&self, p: Pose2, c: DiffTwist, dt: f64) -> Pose2 {
            self.steps.set(self.steps.get() + 1);
            assert!(self.steps.get() <= 100_000, "the sweep does not end");
            let c = DiffTwist {
                v: c.v * self.scale,
                w: c.w * self.scale,
            };
            self.inner.step(p, c, dt)
        }
        fn stop_time(&self, c: DiffTwist) -> f64 {
            self.stop_s.unwrap_or_else(|| self.inner.stop_time(c))
        }
    }

    /// A free 6 m crop round the origin at the default cost parameters.
    fn free_crop() -> Grid<u8> {
        costmap(&crate::sim::room(6.0, 0.05, &[]), &CostParams::default())
    }

    const STOPPED: (DiffTwist, Verdict) =
        (DiffTwist::ZERO, Verdict::Stopped(StopReason::Unsweepable));

    #[test]
    fn a_twist_that_is_not_finite_is_stopped() {
        let crop = free_crop();
        let p = GuardParams::default();
        let twists = [
            DiffTwist {
                v: f64::NAN,
                w: 0.0,
            },
            DiffTwist {
                v: f64::INFINITY,
                w: 0.0,
            },
            DiffTwist {
                v: f64::NEG_INFINITY,
                w: 0.0,
            },
            DiffTwist {
                v: 0.2,
                w: f64::NAN,
            },
            DiffTwist {
                v: 0.2,
                w: f64::INFINITY,
            },
        ];
        for cmd in twists {
            let b = Bounded::new(None);
            let out = guard(cmd, Pose2::default(), Some(&crop), 0, &[], &b, &p);
            assert_eq!(out, STOPPED, "{cmd:?}");
            assert_eq!(b.steps.get(), 0, "{cmd:?} was swept");
        }
    }

    #[test]
    fn a_finite_twist_too_fast_to_sweep_is_stopped() {
        let crop = free_crop();
        let p = GuardParams::default();
        for v in [1e300, 1e6] {
            let b = Bounded::new(None);
            let out = guard(
                DiffTwist { v, w: 0.0 },
                Pose2::default(),
                Some(&crop),
                0,
                &[],
                &b,
                &p,
            );
            assert_eq!(out, STOPPED, "v {v}");
            assert_eq!(b.steps.get(), 0, "v {v} was swept");
        }
        // A sample period `validate` takes, so long that a box's travel in it is infinite: no
        // reach to pick the cells near it from.
        let b = Bounded::new(None);
        let long = GuardParams {
            sample_s: 1e308,
            ..boxed()
        };
        let cmd = DiffTwist { v: 2.0, w: 0.0 };
        assert_eq!(
            guard(cmd, Pose2::default(), Some(&crop), 0, &[], &b, &long),
            STOPPED
        );
        assert_eq!(b.steps.get(), 0, "a sample of 1e308 s was swept");
        // An ordinary sweep is untouched.
        let b = Bounded::new(None);
        let cmd = DiffTwist { v: 0.2, w: 0.0 };
        let out = guard(cmd, Pose2::default(), Some(&crop), 0, &[], &b, &p);
        assert_eq!(out, (cmd, Verdict::Admit));
        assert!((1..1000).contains(&b.steps.get()), "{}", b.steps.get());
        // A box steps each sample once for the sweep's bounds and once to judge it; it is
        // judged between samples only where an occupied cell is in reach.
        let fine = Grid::new(-1.0, -1.0, 0.005, 400, 400, 0u8);
        let mut g = Grid::new(-6.0, -6.0, 0.05, 240, 240, -10i8);
        g.data[115 * 240 + 141] = 54;
        let box_cost = CostParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..CostParams::default()
        };
        let near = costmap(&g, &box_cost);
        // A cell 0.775 m ahead: at 1.5 times the twist the sixth (last) sample's nose covers it,
        // while at the fifth it is past one sample's modelled travel (0.0485 m) of the nose.
        let mut g = Grid::new(-6.0, -6.0, 0.05, 240, 240, -10i8);
        g.data[120 * 240 + 135] = 54;
        let ahead = costmap(&g, &box_cost);
        enum Want {
            /// Admitted, each sample stepped once for the bounds and once to judge it.
            Admit,
            /// Not stopped, judged between samples near the cell.
            Between,
            Collision,
        }
        // What, stop time, command, crop, the base's twist scale, verdict.
        type Row<'a> = (&'a str, f64, DiffTwist, &'a Grid<u8>, f64, Want);
        let rows: [Row; 5] = [
            (
                "8006 samples, a free crop",
                400.0,
                DiffTwist { v: 1.0, w: 0.0 },
                &crop,
                1.0,
                Want::Admit,
            ),
            (
                "76 poses a sample wanted at 5 mm",
                7.5,
                DiffTwist { v: 1.5, w: 0.8 },
                &fine,
                1.0,
                Want::Admit,
            ),
            (
                "7 poses a sample, a free crop",
                3.0,
                DiffTwist { v: 1.5, w: 0.3 },
                &crop,
                1.0,
                Want::Admit,
            ),
            (
                "a cell 8 mm outside the corner's path",
                3.0,
                DiffTwist { v: 1.5, w: 0.3 },
                &near,
                1.0,
                Want::Between,
            ),
            (
                "a base 1.5 times faster than its twist, onto a cell at its last sample",
                0.0,
                DiffTwist { v: 0.97, w: 0.0 },
                &ahead,
                1.5,
                Want::Collision,
            ),
        ];
        for (what, stop_s, cmd, crop, scale, want) in rows {
            let circle = Bounded {
                scale,
                ..Bounded::new(Some(stop_s))
            };
            // Run only to count the circle's base steps; its verdict is not this row's question.
            let _ = guard(cmd, Pose2::default(), Some(crop), 0, &[], &circle, &p);
            let n = circle.steps.get();
            let b = Bounded {
                scale,
                ..Bounded::new(Some(stop_s))
            };
            let out = guard(cmd, Pose2::default(), Some(crop), 0, &[], &b, &boxed());
            let steps = b.steps.get();
            match want {
                Want::Admit => {
                    assert_eq!(out, (cmd, Verdict::Admit), "{what}");
                    assert_eq!(steps, 2 * n, "{what}: n {n}");
                }
                Want::Between => assert!(
                    !matches!(out.1, Verdict::Stopped(_)) && 2 * n < steps && steps < 7 * n,
                    "{what}: {out:?}, {steps} steps, n {n}"
                ),
                Want::Collision => assert_eq!(
                    out,
                    (DiffTwist::ZERO, Verdict::Stopped(StopReason::Collision)),
                    "{what}"
                ),
            }
        }
    }

    /// A cell the outline passes over between two samples stops the command as surely as one a
    /// sample lands on: the default sweep finds what a 1 ms one finds.
    /// A base at 1.5 m/s braking at 0.5 m/s²: a long sweep, past the pose cap on fine crops.
    fn fast_limits() -> Limits {
        Limits {
            v_max: 1.5,
            w_max: 0.8,
            a_lin: 0.5,
            a_ang: 3.0,
        }
    }

    /// Free logits, 2 m square at 5 mm cells, from (-1, -1).
    fn free_5mm() -> Grid<i8> {
        Grid::new(-1.0, -1.0, 0.005, 400, 400, -10i8)
    }

    #[test]
    fn a_box_sweep_finds_what_a_1_ms_sweep_finds() {
        let footprint = crate::footprint::REFERENCE_BOX;
        let b = DiffDriveBase {
            limits: fast_limits(),
        };
        let coarse = GuardParams {
            footprint,
            ..GuardParams::default()
        };
        let fine = GuardParams {
            sample_s: 0.001,
            ..coarse
        };
        let cp = CostParams {
            footprint,
            ..CostParams::default()
        };
        let cases: [(f64, (usize, usize), bool, &str); 12] = [
            (
                0.3,
                (140, 115),
                true,
                "the outer front corner passes over it in 20 ms",
            ),
            (0.3, (160, 121), true, "the same, 15 ms"),
            (0.3, (174, 128), true, "the same, 15 ms"),
            (0.3, (183, 134), true, "the same, 15 ms"),
            (
                0.3,
                (118, 117),
                true,
                "under the rear at the start, the arc slides it sideways",
            ),
            (0.3, (118, 118), true, "the same"),
            (0.3, (118, 120), true, "the same"),
            (0.3, (118, 121), true, "the same"),
            (0.3, (140, 120), true, "dead ahead"),
            (0.3, (141, 115), false, "8 mm outside the corner's path"),
            (0.3, (116, 119), false, "behind the rear edge"),
            (
                0.0,
                (118, 117),
                false,
                "straight off a cell under the rear: leaving",
            ),
        ];
        // One sample of 32 poses, the outline grown by the rest of each step: it may stop more,
        // never less.
        let capped = GuardParams {
            sample_s: 3.3,
            ..coarse
        };
        let collides = |v: Verdict| matches!(v, Verdict::Stopped(StopReason::Collision));
        let mut wrong = Vec::new();
        // The same physical cell on a 2.5 cm grid whose centres fall on the 5 cm grid's.
        for (grid, origin, res, (gw, gh)) in [
            ("5 cm", -6.0, 0.05, (240, 240)),
            ("2.5 cm", -1.0125, 0.025, (220, 160)),
        ] {
            for (w, (ix, iy), stops, what) in cases {
                let (x, y) = (
                    -6.0 + (ix as f64 + 0.5) * 0.05,
                    -6.0 + (iy as f64 + 0.5) * 0.05,
                );
                let mut g = Grid::new(origin, origin, res, gw, gh, -10i8);
                let (jx, jy) = g.cell_of(x, y).unwrap();
                g.data[jy * gw + jx] = 54;
                let crop = costmap(&g, &cp);
                let cmd = DiffTwist { v: 1.5, w };
                let judge =
                    |p: &GuardParams| guard(cmd, Pose2::default(), Some(&crop), 0, &[], &b, p).1;
                let (f, c) = (judge(&fine), judge(&coarse));
                if collides(f) != stops || collides(c) != stops {
                    wrong.push(format!(
                        "{grid}, {what}: cell ({ix}, {iy}) w {w}: fine {f:?}, default {c:?}"
                    ));
                }
                if grid == "5 cm" && stops && !collides(judge(&capped)) {
                    wrong.push(format!(
                        "{grid}, {what}: cell ({ix}, {iy}) w {w}: capped {:?}",
                        judge(&capped)
                    ));
                }
            }
        }
        // On a 5 mm crop a quarter cell at 1 m/s takes 40 poses a sample: past the cap. A cell
        // under the rear corner at the start may be driven off, never deeper.
        let mut g = free_5mm();
        let (jx, jy) = g.cell_of(-0.1, -0.3).unwrap();
        g.data[jy * 400 + jx] = 54;
        let crop = costmap(&g, &cp);
        for (v, stops, what) in [
            (1.0, false, "driving off it"),
            (-1.0, true, "backing onto it"),
        ] {
            let cmd = DiffTwist { v, w: 0.0 };
            let out = guard(cmd, Pose2::default(), Some(&crop), 0, &[], &b, &coarse).1;
            if collides(out) != stops {
                wrong.push(format!("5 mm, under the rear corner, {what}: {out:?}"));
            }
        }
        // Past the cap on a 5 mm crop. Pressed 7.5 mm into a wall along the left side, a slide
        // along it is the band rule's; an arc into it is not. A cell 0.05 mm under the left side
        // leaves it almost tangentially on an arc away, and is still within the grown outline
        // a period later; the other arc closes the side on it.
        let mut wall = free_5mm();
        for iy in 0..400 {
            if (0.305..0.45).contains(&wall.center(0, iy).1) {
                wall.data[iy * 400..(iy + 1) * 400].fill(54);
            }
        }
        let mut graze = Grid::new(-1.0, -0.98755, 0.005, 400, 400, -10i8);
        let (jx, jy) = graze.cell_of(0.0025, 0.31495).unwrap();
        graze.data[jy * 400 + jx] = 54;
        // A cell 0.7 mm inside the rear edge is driven off; the outer front corner would pass over
        // (1.025, -0.225) (row 1). In contact past the cap, the box is slowed (by 32/4336) until
        // its sweep fits 32 poses a sample: the slowed sweep stops before that cell, so Slowed.
        let mut clip = Grid::new(-1.0025, -0.6025, 0.005, 460, 200, -10i8);
        for (x, y) in [(-0.110, 0.0), (1.025, -0.225)] {
            let (jx, jy) = clip.cell_of(x, y).unwrap();
            clip.data[jy * 460 + jx] = 54;
        }
        // At the default period (66 poses wanted) a cell 1.2 mm inside the rear edge is driven
        // off, and the outer front corner brushes a cell 0.5 mm inside its own path for 5 ms
        // about 25 ms in: between two samples, while the box is still on the first.
        let mut brush = Grid::new(-1.00199, -0.59922, 0.005, 460, 200, -10i8);
        for (x, y) in [(-0.10949, -0.00172), (0.39051, -0.31172)] {
            let (jx, jy) = brush.cell_of(x, y).unwrap();
            brush.data[jy * 460 + jx] = 54;
        }
        // Three cells 0.5 mm under the left side (a contact) would leave it on an arc away and come
        // back near the rear 0.14 mm deeper than they started, inside one 0.15 s period. Pressed
        // past the cap, the box is slowed (by 32/1092) until its sweep fits 32 poses a sample: the
        // slowed sweep stops before they come back, so Slowed.
        let mut back = Grid::new(-0.1919, -0.036, 0.001, 600, 400, -10i8);
        for x in [0.1076, 0.1086, 0.1096] {
            let (jx, jy) = back.cell_of(x, 0.3145).unwrap();
            back.data[jy * 600 + jx] = 54;
        }
        let long = GuardParams {
            sample_s: 0.15,
            ..coarse
        };
        // A wall 4.5 mm under the left side ends 0.4 m ahead, and goes on 0.5 mm outside it: once
        // nothing is under the box it has left the wall, so a post ahead is a collision, not a
        // slide.
        let mut post = Grid::new(-1.0, -0.292, 0.005, 1400, 140, -10i8);
        for ix in 0..1400 {
            let x = post.center(ix, 0).0;
            if x >= -0.3 {
                let row = if x <= 0.4 { 120 } else { 121 };
                post.data[row * 1400 + ix] = 54;
            }
        }
        let (jx, _) = post.cell_of(1.2, 0.0).unwrap();
        post.data[120 * 1400 + jx] = 54;
        let rows = [
            (&wall, (1.0, 0.0), &coarse, false, "sliding along a wall"),
            (&wall, (1.0, 0.8), &coarse, true, "arcing into the wall"),
            (
                &graze,
                (1.0, 0.8),
                &coarse,
                false,
                "arcing off a grazed cell",
            ),
            (
                &graze,
                (1.0, -0.8),
                &coarse,
                true,
                "arcing onto the grazed cell",
            ),
            (
                &clip,
                (1.5, 0.3),
                &capped,
                false,
                "driven off a cell, a corner over one, capped",
            ),
            (
                &brush,
                (1.5, 0.3),
                &coarse,
                true,
                "driven off a cell, a corner brushing one",
            ),
            (
                &back,
                (1.5, -0.68),
                &long,
                false,
                "pressed, cells coming back deeper between capped poses",
            ),
            (
                &post,
                (1.5, 0.0),
                &coarse,
                true,
                "off a wall's end onto a post",
            ),
        ];
        for (g, (v, w), p, stops, what) in rows {
            let crop = costmap(g, &cp);
            let out = guard(
                DiffTwist { v, w },
                Pose2::default(),
                Some(&crop),
                0,
                &[],
                &b,
                p,
            );
            // A box in contact is slowed on the arc it asked for, never stopped for being in
            // contact alone, and what it is slowed to is safe under the 1 ms judge.
            let fine = GuardParams {
                sample_s: 0.001,
                ..*p
            };
            let rejudged = guard(out.0, Pose2::default(), Some(&crop), 0, &[], &b, &fine).1;
            if collides(out.1) != stops
                || (!stops && (out.0.v.abs() >= v.abs() || collides(rejudged)))
            {
                wrong.push(format!("5 mm, {what}: {out:?}, at 1 ms {rejudged:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Poses a sample and the outline's growth: a quarter cell apart up to 32 poses, then 32
    /// with the rest of the step grown on. The cells read once a command stay a few thousand.
    #[test]
    fn a_box_sweep_is_judged_at_up_to_32_poses_a_sample_in_a_bounded_scan() {
        let fp = crate::footprint::REFERENCE_BOX;
        let twist = |v, w| DiffTwist { v, w };
        let parts = [
            // A restart from rest is judged at its samples.
            ((0.04, 0.15), 0.05, (1, 0.0)),
            ((0.3, 0.8), 0.05, (3, 0.0)),
            ((0.3, 0.8), 0.02, (7, 0.0)),
            ((1.5, 0.3), 0.05, (7, 0.0)),
            ((1.5, 0.3), 0.02, (17, 0.0)),
        ];
        for ((v, w), res, want) in parts {
            assert_eq!(
                sweep_parts(twist(v, w), &fp, res, &boxed()),
                Some(want),
                "({v}, {w}) at {res}"
            );
        }
        let (n, grow) = sweep_parts(twist(1.5, 0.8), &fp, 0.005, &boxed()).unwrap();
        assert!(n == 32 && (grow - 0.001683).abs() < 1e-6, "{n} {grow}");
        let fast = fast_limits();
        let scans = [
            (Limits::default(), (0.3, 0.8), 0.05, 700),
            (Limits::default(), (0.3, 0.8), 0.02, 4_000),
            (fast, (1.5, 0.3), 0.05, 8_500),
            (fast, (1.5, 0.3), 0.02, 50_000),
        ];
        for (limits, (v, w), res, most) in scans {
            let (b, cmd, p) = (DiffDriveBase { limits }, twist(v, w), boxed());
            let side = (12.0 / res) as usize;
            let all = Grid::new(-6.0, -6.0, res, side, side, crate::costmap::LETHAL);
            let n = sweep_samples(cmd, &b, &p).unwrap();
            let (_, grow) = sweep_parts(cmd, &fp, res, &p).unwrap();
            let pad = fp.circumscribed_m() + 2.0 * near_reach(cmd, &fp, grow, &p);
            let read = lethal_in(&all, sweep_box(cmd, Pose2::default(), n, &b, &p, pad)).len();
            assert!(read <= most, "({v}, {w}) at {res}: {read} cells");
        }
    }

    /// The cost of one box guard call in the sweep: median and p95 of 200 calls, each after 20
    /// warm ones. Run with `--ignored --nocapture` in release.
    #[test]
    #[ignore]
    fn time_one_guard_call() {
        use std::hint::black_box;
        use std::time::Instant;
        let footprint = crate::footprint::REFERENCE_BOX;
        let cp = CostParams {
            footprint,
            ..CostParams::default()
        };
        let p = GuardParams {
            footprint,
            ..GuardParams::default()
        };
        let fast = fast_limits();
        let free: fn(f64, f64) -> bool = |_, _| false;
        let tunnel: fn(f64, f64) -> bool = |_, y| 0.36 <= y.abs() && y.abs() <= 0.42;
        // Pressed into a wall along the left side: past the cap on 5 mm, every quarter-cell pose.
        let wall: fn(f64, f64) -> bool = |_, y| (0.305..0.45).contains(&y);
        let rows = [
            (
                "default-5cm",
                6.0,
                0.05,
                Limits::default(),
                (0.3, 0.8),
                free,
            ),
            (
                "default-2cm",
                6.0,
                0.02,
                Limits::default(),
                (0.3, 0.8),
                free,
            ),
            ("fast-5cm", 12.0, 0.05, fast, (1.5, 0.3), free),
            ("fast-2cm", 12.0, 0.02, fast, (1.5, 0.3), free),
            ("tunnel-2cm", 12.0, 0.02, fast, (1.5, 0.0), tunnel),
            ("pressed-5mm", 12.0, 0.005, fast, (1.5, 0.0), wall),
            ("pressed-2cm", 12.0, 0.02, fast, (1.5, 0.0), wall),
        ];
        for (name, side, res, limits, (v, w), occupied) in rows {
            let crop = costmap(&crate::sim::room_where(side, res, occupied), &cp);
            let b = DiffDriveBase { limits };
            let cmd = DiffTwist { v, w };
            let call = || {
                guard(
                    black_box(cmd),
                    black_box(Pose2::default()),
                    Some(black_box(&crop)),
                    0,
                    &[],
                    &b,
                    &p,
                )
            };
            for _ in 0..20 {
                black_box(call());
            }
            let mut us: Vec<f64> = (0..200)
                .map(|_| {
                    let t = Instant::now();
                    let out = black_box(call());
                    let dt = t.elapsed().as_secs_f64() * 1e6;
                    assert!(!matches!(out.1, Verdict::Stopped(_)), "{name}: {out:?}");
                    dt
                })
                .collect();
            us.sort_by(f64::total_cmp);
            println!("{name}: median {:.1} us, p95 {:.1} us", us[100], us[190]);
        }
    }

    /// A keep-out with a NaN or infinite field, or a radius that is not positive, contains no
    /// point, so it would be ignored.
    #[test]
    fn a_pose_or_keepout_that_cannot_be_swept_is_stopped_and_a_zero_twist_still_passes() {
        let crop = free_crop();
        let p = GuardParams::default();
        let disc = |x, r| Circle { x, y: 0.0, r };
        let cases = [
            (
                Pose2 {
                    x_m: f64::NAN,
                    ..Pose2::default()
                },
                None,
            ),
            (
                Pose2 {
                    theta_rad: f64::NAN,
                    ..Pose2::default()
                },
                None,
            ),
            (
                Pose2 {
                    x_m: f64::INFINITY,
                    ..Pose2::default()
                },
                None,
            ),
            (Pose2::default(), Some(disc(f64::NAN, 0.5))),
            (Pose2::default(), Some(disc(f64::INFINITY, 0.5))),
            (Pose2::default(), Some(disc(1.0, -0.5))),
            (Pose2::default(), Some(disc(1.0, 0.0))),
        ];
        for (pose, keepout) in cases {
            let keepouts: Vec<Circle> = keepout.into_iter().collect();
            let b = Bounded::new(None);
            let cmd = DiffTwist { v: 0.2, w: 0.0 };
            let out = guard(cmd, pose, Some(&crop), 0, &keepouts, &b, &p);
            assert_eq!(out, STOPPED, "{pose:?} {keepouts:?}");
            let out = guard(DiffTwist::ZERO, pose, Some(&crop), 0, &keepouts, &b, &p);
            let zero = (DiffTwist::ZERO, Verdict::Admit);
            assert_eq!(out, zero, "{pose:?} {keepouts:?}");
        }
    }

    #[test]
    fn a_stop_time_or_sample_period_that_is_not_real_is_stopped() {
        let crop = free_crop();
        let cmd = DiffTwist { v: 0.2, w: 0.0 };
        let at =
            |b: &Bounded, p: &GuardParams| guard(cmd, Pose2::default(), Some(&crop), 0, &[], b, p);
        for stop_s in [f64::INFINITY, f64::NAN] {
            let b = Bounded::new(Some(stop_s));
            assert_eq!(
                at(&b, &GuardParams::default()),
                STOPPED,
                "stop time {stop_s}"
            );
        }
        let params = [
            GuardParams {
                sample_s: 0.0,
                ..GuardParams::default()
            },
            GuardParams {
                sample_s: f64::NAN,
                ..GuardParams::default()
            },
            GuardParams {
                extra_horizon_s: f64::NAN,
                ..GuardParams::default()
            },
        ];
        for p in params {
            let b = Bounded::new(None);
            assert_eq!(at(&b, &p), STOPPED, "{p:?}");
        }
        // A negative acceleration gives a term `max` drops: the sweep would cover the
        // extra horizon alone (0.09 m at 0.3 m/s), short of the ring 0.13 m ahead.
        let wall = crop_with_wall_at(0.55);
        let limits = |a_lin, a_ang| Limits {
            a_lin,
            a_ang,
            ..Limits::default()
        };
        let (fwd, spin) = (DiffTwist { v: 0.3, w: 0.0 }, DiffTwist { v: 0.0, w: 0.5 });
        let cases = [(limits(-0.8, 3.0), fwd), (limits(0.8, -3.0), spin)];
        for (limits, cmd) in cases {
            let b = DiffDriveBase { limits };
            let p = GuardParams::default();
            let out = guard(cmd, Pose2::default(), Some(&wall), 0, &[], &b, &p);
            assert_eq!(out, STOPPED, "{limits:?} {cmd:?}");
        }
        // Any base's negative stop time, not only the differential drive's.
        let b = Bounded::new(Some(-1.0));
        let out = guard(
            fwd,
            Pose2::default(),
            Some(&wall),
            0,
            &[],
            &b,
            &GuardParams::default(),
        );
        assert_eq!(out, STOPPED, "a negative stop time");
    }

    #[test]
    fn guard_params_refuse_a_set_the_sweep_cannot_use() {
        assert_eq!(GuardParams::default().validate(), Ok(()));
        let bad = [
            GuardParams {
                sample_s: 0.0,
                ..GuardParams::default()
            },
            GuardParams {
                sample_s: f64::NAN,
                ..GuardParams::default()
            },
            GuardParams {
                sample_s: f64::INFINITY,
                ..GuardParams::default()
            },
            GuardParams {
                extra_horizon_s: -0.1,
                ..GuardParams::default()
            },
            GuardParams {
                extra_horizon_s: f64::NAN,
                ..GuardParams::default()
            },
            GuardParams {
                slow_min_frac: 1.5,
                ..GuardParams::default()
            },
            GuardParams {
                slow_min_frac: f64::NAN,
                ..GuardParams::default()
            },
            GuardParams {
                footprint: Footprint::Circle { radius_m: -1.0 },
                ..GuardParams::default()
            },
            GuardParams {
                sample_s: -0.05,
                ..GuardParams::default()
            },
            GuardParams {
                extra_horizon_s: -1.0,
                ..GuardParams::default()
            },
            GuardParams {
                slow_min_frac: -0.5,
                ..GuardParams::default()
            },
        ];
        // Unchecked, every one of them stops the base: none is swept with.
        let crop = free_crop();
        let cmd = DiffTwist { v: 0.2, w: 0.0 };
        for p in bad {
            assert!(p.validate().is_err(), "{p:?}");
            let out = guard(cmd, Pose2::default(), Some(&crop), 0, &[], &base(), &p);
            assert_eq!(out, STOPPED, "{p:?}");
        }
        // A negative period sampled one step behind the base and admitted a drive into a wall
        // ahead; a negative slow-down sent a base backing off a wall forward into it, unswept.
        let wall = crop_with_wall_at(0.55);
        let backwards = GuardParams {
            sample_s: -0.05,
            ..GuardParams::default()
        };
        let fwd = DiffTwist { v: 0.3, w: 0.0 };
        let out = guard(
            fwd,
            Pose2::default(),
            Some(&wall),
            0,
            &[],
            &base(),
            &backwards,
        );
        assert_eq!(out, STOPPED);
        let reversing = GuardParams {
            slow_min_frac: -0.5,
            ..GuardParams::default()
        };
        let back_off = DiffTwist { v: -0.2, w: 0.0 };
        let near = crop_with_wall_at(0.40);
        let out = guard(
            back_off,
            Pose2::default(),
            Some(&near),
            0,
            &[],
            &base(),
            &reversing,
        );
        assert_eq!(out, STOPPED);
        // Unchecked, a zero period still stops the base rather than sweeping nothing.
        let p = GuardParams {
            sample_s: 0.0,
            ..GuardParams::default()
        };
        let cmd = DiffTwist { v: 0.2, w: 0.0 };
        let out = guard(
            cmd,
            Pose2::default(),
            Some(&free_crop()),
            0,
            &[],
            &base(),
            &p,
        );
        assert_eq!(out, STOPPED);
    }

    #[test]
    fn a_turn_target_that_is_not_finite_is_no_target() {
        use crate::footprint::REFERENCE_BOX;
        let cost = CostParams {
            footprint: REFERENCE_BOX,
            ..CostParams::default()
        };
        let crop = costmap(
            &crate::sim::room(6.0, 0.05, &[(0.40, 0.0, 0.45, 0.05)]),
            &cost,
        );
        let p = GuardParams {
            footprint: REFERENCE_BOX,
            ..GuardParams::default()
        };
        let cmd = DiffTwist { v: 0.0, w: 0.5 };
        let at = |turn_to| {
            let b = Bounded::new(None);
            guard_aimed(
                Aimed { cmd, turn_to },
                Pose2::default(),
                Some(&crop),
                0,
                &[],
                &b,
                &p,
            )
            .1
        };
        assert_eq!(at(None), Verdict::Stopped(StopReason::TurnBlocked));
        assert_eq!(
            at(Some(0.05)),
            Verdict::Admit,
            "a short trim is judged on its arc"
        );
        for to in [f64::NAN, f64::INFINITY] {
            assert_eq!(
                at(Some(to)),
                Verdict::Stopped(StopReason::TurnBlocked),
                "turn_to {to}"
            );
        }
    }
}

#[cfg(test)]
mod speed_tests {
    use super::*;
    use crate::costmap::{CostParams, costmap};
    use crate::test_support::base;
    use crate::zones::{MIN_SPEED_LIMIT_MPS, SpeedZone, ZoneError};

    fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
        vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    fn zones(list: &[(Vec<[f64; 2]>, f64)]) -> SpeedZones {
        let zs = list
            .iter()
            .map(|(polygon, v_max)| SpeedZone {
                polygon: polygon.clone(),
                v_max: *v_max,
            })
            .collect();
        SpeedZones::new(zs, 1).expect("valid zones")
    }

    fn free_crop() -> Grid<u8> {
        costmap(&crate::sim::room(8.0, 0.05, &[]), &CostParams::default())
    }

    fn zoned(
        cmd: DiffTwist,
        pose: Pose2,
        crop: &Grid<u8>,
        speed: Option<&SpeedZones>,
    ) -> (DiffTwist, Verdict) {
        let areas = Areas {
            keepouts: &[],
            speed,
        };
        let aimed = Aimed { cmd, turn_to: None };
        guard_zoned(
            aimed,
            pose,
            Some(crop),
            0,
            areas,
            &base(),
            &GuardParams::default(),
        )
    }

    /// A fixed xorshift, so a failure reproduces.
    struct Draw(u64);
    impl Draw {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn span(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.unit()
        }
    }

    #[test]
    fn with_no_zone_in_reach_the_guard_judges_as_guard_aimed() {
        let mut d = Draw(0x005e_ed0f_2000);
        let far = zones(&[(square(50.0, 50.0, 51.0, 51.0), 0.05)]);
        let empty = SpeedZones::default();
        for i in 0..2000 {
            // Up to three boxes in an 8 m room, moved from case to case.
            let walls: Vec<_> = (0..(i % 4))
                .map(|k| {
                    let x = -3.0 + k as f64 * 1.5 + (i % 7) as f64 * 0.1;
                    (x, -0.5, x + 0.3, 0.5)
                })
                .collect();
            let crop = costmap(&crate::sim::room(8.0, 0.05, &walls), &CostParams::default());
            let pose = Pose2 {
                x_m: d.span(-3.0, 3.0),
                y_m: d.span(-3.0, 3.0),
                theta_rad: d.span(-3.2, 3.2),
            };
            let cmd = DiffTwist {
                v: d.span(-0.4, 0.4),
                w: d.span(-1.0, 1.0),
            };
            let plain = guard_aimed(
                Aimed { cmd, turn_to: None },
                pose,
                Some(&crop),
                0,
                &[],
                &base(),
                &GuardParams::default(),
            );
            let bits = |o: (DiffTwist, Verdict)| (o.0.v.to_bits(), o.0.w.to_bits(), o.1);
            for speed in [None, Some(&empty), Some(&far)] {
                let z = zoned(cmd, pose, &crop, speed);
                assert_eq!(bits(z), bits(plain), "case {i}: {cmd:?} at {pose:?}");
            }
        }
    }

    /// Pins that the limit scales `v` and `w` together, so the arc the command drives is kept.
    #[test]
    fn a_limited_command_keeps_its_curvature() {
        let z = zones(&[(square(-1.0, -1.0, 1.0, 1.0), 0.1)]);
        let crop = free_crop();
        for cmd in [
            DiffTwist { v: 0.3, w: 0.2 },
            DiffTwist { v: 0.25, w: -0.6 },
            DiffTwist { v: -0.3, w: 0.4 },
        ] {
            let (out, v) = zoned(cmd, Pose2::default(), &crop, Some(&z));
            assert_eq!(v, Verdict::Limited, "{cmd:?}");
            assert_eq!(out.v.abs(), 0.1, "{cmd:?}: exactly the limit");
            assert_eq!(out.v.signum(), cmd.v.signum());
            assert!(
                (out.w / out.v - cmd.w / cmd.v).abs() < 1e-12,
                "{cmd:?} -> {out:?}: the arc bent"
            );
        }
    }

    #[test]
    fn a_command_under_the_limit_and_a_turn_in_place_pass_untouched() {
        let z = zones(&[(square(-1.0, -1.0, 1.0, 1.0), 0.1)]);
        let crop = free_crop();
        let slow = DiffTwist { v: 0.08, w: 0.3 };
        assert_eq!(
            zoned(slow, Pose2::default(), &crop, Some(&z)),
            (slow, Verdict::Admit)
        );
        let spin = DiffTwist { v: 0.0, w: 0.8 };
        assert_eq!(
            zoned(spin, Pose2::default(), &crop, Some(&z)),
            (spin, Verdict::Admit)
        );
    }

    #[test]
    fn a_zone_is_seen_from_outside_before_the_centre_enters() {
        let z = zones(&[(square(0.0, -1.0, 2.0, 1.0), 0.1)]);
        let crop = free_crop();
        let fast = DiffTwist { v: 0.3, w: 0.0 };
        // Stop time 0.375 s + 0.3 s at 0.3 m/s sweeps 0.2 m ahead.
        let outside = Pose2 {
            x_m: -0.15,
            ..Pose2::default()
        };
        assert_eq!(z.limit_at(outside.x_m, outside.y_m), None);
        assert_eq!(zoned(fast, outside, &crop, Some(&z)).1, Verdict::Limited);
        let farther = Pose2 {
            x_m: -0.5,
            ..Pose2::default()
        };
        assert_eq!(
            zoned(fast, farther, &crop, Some(&z)),
            (fast, Verdict::Admit)
        );
    }

    /// Pins that the limit is read along the swept motion, not at the pose alone: the base is
    /// already at the zone's limit when it crosses into it.
    #[test]
    fn the_base_is_at_the_limit_when_it_enters_a_zone() {
        let z = zones(&[(square(0.0, -1.0, 2.0, 1.0), 0.1)]);
        let crop = free_crop();
        let b = base();
        let mut q = Pose2 {
            x_m: -2.0,
            ..Pose2::default()
        };
        let mut first_limited = None;
        let mut entered = false;
        for tick in 0..200 {
            let (cmd, v) = zoned(DiffTwist { v: 0.3, w: 0.0 }, q, &crop, Some(&z));
            if v == Verdict::Limited && first_limited.is_none() {
                assert_eq!(
                    z.limit_at(q.x_m, q.y_m),
                    None,
                    "tick {tick}: already inside"
                );
                first_limited = Some(tick);
            }
            let next = b.step(q, cmd, 0.05);
            if !entered && z.limit_at(next.x_m, next.y_m).is_some() {
                entered = true;
                assert!(
                    cmd.v <= 0.1 + 1e-12,
                    "tick {tick}: entered the zone at {} m/s",
                    cmd.v
                );
            }
            q = next;
        }
        assert!(first_limited.is_some() && entered);
    }

    #[test]
    fn a_stop_and_a_slow_down_outrank_the_limit_and_overlaps_take_the_lowest() {
        let z = zones(&[(square(-1.0, -1.0, 1.0, 1.0), 0.2)]);
        // A wall 0.45 m ahead: even the limited sweep reaches its inscribed ring, a stop.
        let wall = costmap(
            &crate::sim::room(8.0, 0.05, &[(0.45, -1.0, 0.5, 1.0)]),
            &CostParams::default(),
        );
        let fast = DiffTwist { v: 0.3, w: 0.0 };
        assert_eq!(
            zoned(fast, Pose2::default(), &wall, Some(&z)),
            (DiffTwist::ZERO, Verdict::Stopped(StopReason::Collision))
        );
        // Cost on the sweep, no stop: slowed below the limit, never above it.
        let near = costmap(
            &crate::sim::room(8.0, 0.05, &[(0.6, -1.0, 0.65, 1.0)]),
            &CostParams::default(),
        );
        let (out, v) = zoned(fast, Pose2::default(), &near, Some(&z));
        assert_eq!(v, Verdict::Slowed);
        assert!(out.v > 0.0 && out.v < 0.2, "{out:?}");
        let (plain, pv) = zoned(DiffTwist { v: 0.2, w: 0.0 }, Pose2::default(), &near, None);
        assert_eq!(pv, Verdict::Slowed);
        assert_eq!(out, plain, "the slow-down multiplies the limited command");
        // Two zones over the pose: the lower limit holds.
        let both = zones(&[
            (square(-1.0, -1.0, 1.0, 1.0), 0.2),
            (square(-0.5, -0.5, 0.5, 0.5), 0.05),
        ]);
        let (out, v) = zoned(fast, Pose2::default(), &free_crop(), Some(&both));
        assert_eq!((out.v, v), (0.05, Verdict::Limited));
    }

    #[test]
    fn speed_zones_refuse_what_keepouts_refuse_and_a_bad_limit() {
        let ok = square(0.0, 0.0, 1.0, 1.0);
        let mk =
            |polygon: Vec<[f64; 2]>, v_max| SpeedZones::new(vec![SpeedZone { polygon, v_max }], 0);
        assert!(mk(ok.clone(), 0.2).is_ok());
        assert!(mk(ok.clone(), MIN_SPEED_LIMIT_MPS).is_ok());
        assert!(matches!(
            mk(vec![[0.0, 0.0], [1.0, 0.0]], 0.2),
            Err(ZoneError::TooFewVertices { zone: 0, .. })
        ));
        assert!(matches!(
            mk(vec![[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], 0.2),
            Err(ZoneError::NotSimple { zone: 0 })
        ));
        assert!(matches!(
            mk(vec![[0.0, 0.0], [f64::NAN, 0.0], [0.0, 1.0]], 0.2),
            Err(ZoneError::BadCoordinate { zone: 0 })
        ));
        for v in [
            0.0,
            MIN_SPEED_LIMIT_MPS / 2.0,
            -0.3,
            f64::NAN,
            f64::INFINITY,
        ] {
            assert_eq!(
                mk(ok.clone(), v),
                Err(ZoneError::BadSpeed { zone: 0 }),
                "{v}"
            );
        }
        let many = (0..33)
            .map(|i| SpeedZone {
                polygon: square(i as f64 * 2.0, 0.0, i as f64 * 2.0 + 1.0, 1.0),
                v_max: 0.2,
            })
            .collect();
        assert!(matches!(
            SpeedZones::new(many, 0),
            Err(ZoneError::TooManyZones(33))
        ));
        assert!(
            ZoneError::BadSpeed { zone: 2 }
                .to_string()
                .contains("zone 2")
        );
        // The edge is inside.
        let z = zones(&[(ok, 0.2)]);
        assert_eq!(z.limit_at(1.0, 0.5), Some(0.2));
        assert_eq!(z.limit_at(0.0, 0.0), Some(0.2));
        assert_eq!(z.limit_at(1.01, 0.5), None);
    }

    #[test]
    fn the_guarded_speed_never_exceeds_the_lowest_limit_on_the_sweep_or_the_ask() {
        let mut d = Draw(0x0bad_cafe_1000);
        let crop = free_crop();
        let p = GuardParams::default();
        for i in 0..1000 {
            let n = 1 + (i % 3);
            let list: Vec<_> = (0..n)
                .map(|_| {
                    let (x, y) = (d.span(-3.0, 2.0), d.span(-3.0, 2.0));
                    let (w, h) = (d.span(0.2, 1.5), d.span(0.2, 1.5));
                    (square(x, y, x + w, y + h), d.span(0.02, 0.5))
                })
                .collect();
            let z = zones(&list);
            let pose = Pose2 {
                x_m: d.span(-3.0, 3.0),
                y_m: d.span(-3.0, 3.0),
                theta_rad: d.span(-3.2, 3.2),
            };
            let cmd = DiffTwist {
                v: d.span(-0.4, 0.4),
                w: d.span(-1.0, 1.0),
            };
            let (out, _) = zoned(cmd, pose, &crop, Some(&z));
            assert!(out.v.abs() <= cmd.v.abs(), "case {i}");
            if cmd.v.abs() >= SPIN_V_EPS
                && let Some(Some(limit)) = sweep_limit(&z, cmd, pose, &base(), &p)
            {
                assert!(
                    out.v.abs() <= limit + 1e-12,
                    "case {i}: {out:?} over {limit}"
                );
            }
        }
    }
}
