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
//! Given the points seen now ([`Areas::points`]), an occupied cell that holds any is judged at
//! them: a cell's centre may be 0.7 of a cell nearer than what stands in it, which closes a gap the
//! base fits, or as much farther. A box already on something is judged on cells again, one with a
//! point in it counting as occupied, as a contact is followed by cells; the points under it may go
//! no deeper either. The ring of inscribed cells round an obstacle stays, points or not.
//!
//! A command that cannot be swept stops the base: see [`StopReason::Unsweepable`].

use crate::check::{non_negative, positive};
use crate::costmap::{
    Circle, INSCRIBED, MAX_NON_INSCRIBED, UnknownPolicy, centre_blocked, nearest_lethal_m,
};
use crate::follow::{Base, DiffTwist};
use crate::footprint::{Cell, Footprint, Points, Pressed, SWEEP_STEP_CELLS, obstacles_in};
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
        positive(&[("sample_s", self.sample_s)])?;
        non_negative(&[("extra_horizon_s", self.extra_horizon_s)])?;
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
    /// limit that is not positive), the sweep is too long to sample, the points are bucketed by
    /// another grid than the crop, or the parameters are a set [`GuardParams::validate`] refuses.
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
    /// What the sensors see now, bucketed by the crop's own cells and no older than it: see the
    /// [module doc](crate::guard). `None`: every occupied cell is judged at its centre.
    pub points: Option<&'a Points>,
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
        ..Areas::default()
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
    // Nor can points be found by the cells of another grid.
    if areas.points.is_some_and(|seen| !seen.fits(crop)) {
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
    let fp = &p.footprint;
    let boxed = !fp.is_circle();
    let (r, at) = (fp.circumscribed_m(), (pose.x_m, pose.y_m, pose.theta_rad));
    let spins = cmd.v.abs() < SPIN_V_EPS;
    // What stands within the corner circle, the outline's reach at any heading.
    let round: Vec<Cell> = if boxed && (spins || areas.points.is_some()) {
        let bounds = [at.0 - r, at.0 + r, at.1 - r, at.1 + r];
        let mut round = obstacles_in(crop, areas.points, bounds);
        round.retain(|c| (c.1 - at.0).hypot(c.2 - at.1) <= r);
        round
    } else {
        Vec::new()
    };
    if spins && !round.is_empty() {
        let trim_clear = aimed.turn_to.filter(|to| to.is_finite()).is_some_and(|to| {
            let by = turn_arc(at.2, to, cmd.w);
            !arc_held(fp, &round, crop.res, (at.0, at.1), at.2, by, cmd.w)
        });
        if !trim_clear {
            return stop(StopReason::TurnBlocked);
        }
    }
    // A box judges each cell it is already on: none may go deeper, and a new one may come under
    // it only along the left or right side where a contact runs, no deeper ([`Footprint::keeps_off`]).
    let marked;
    let mut points = areas.points;
    let mut crop = crop;
    // The points a box on something is judged on beside the cells.
    let mut beside: Vec<Cell> = Vec::new();
    let pressed = match points {
        _ if !boxed => Pressed::default(),
        None => fp.pressed(crop, at.0, at.1, at.2),
        Some(_) if !fp.holds_any(&round, at.0, at.1, at.2, 0.0) => Pressed::default(),
        Some(seen) => {
            let pressed;
            (marked, pressed, beside) = pressed_among(fp, crop, seen, at);
            (crop, points) = (&marked, None);
            pressed
        }
    };
    // Off the crop is unknown: free under Traverse (as always), a stop under Forbid (checked in
    // the sweep below).
    let cost_at = |q: Pose2| crop.at_xy(q.x_m, q.y_m).unwrap_or(0);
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
    let fitted = fit.1 > 0.0 && in_contact(fp, crop, points, pose, &pressed, fit.1);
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
        let mut cells = obstacles_in(crop, points, sweep_box(cmd, pose, n, base, p, pad));
        cells.append(&mut beside);
        cells
    } else {
        Vec::new()
    };
    // A circle has the crop's cost for the cells; a point none of them stands for it may not
    // close on.
    let loose: Vec<Cell> = match points {
        Some(seen) if !boxed => seen.unmarked(crop).collect(),
        _ => Vec::new(),
    };
    // The crop knows no points; `cells` holds all that the outline reaches at any sample.
    let listed = areas.points.is_some();
    // In collision at the sample `q`: the centre in the inscribed ring, or the outline on an
    // obstacle. Exact, so a box has left what it starts on as soon as nothing is under it,
    // whatever is still within `grow` of it.
    let hit = |q: Pose2, c: u8| {
        c >= INSCRIBED
            || boxed
                && if listed {
                    fp.holds_any(&cells, q.x_m, q.y_m, q.theta_rad, 0.0)
                } else {
                    fp.first_hit(crop, q.x_m, q.y_m, q.theta_rad).is_some()
                }
    };
    let keeps_off = |q: Pose2| {
        if listed {
            fp.keeps_off_among(&pressed, &cells, q.x_m, q.y_m, q.theta_rad)
        } else {
            fp.keeps_off(&pressed, crop, q.x_m, q.y_m, q.theta_rad)
        }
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
            centre_blocked(c) || !keeps_off(q) || grown_q
        } else {
            centre_blocked(c) || nearest_lethal_m(crop, q.x_m, q.y_m, d0 + 0.1) < d0 - SHRINK_EPS_M
        };
        let closes = |&(_, x, y): &Cell| {
            let d = (x - q.x_m).hypot(y - q.y_m);
            d <= r && d < (x - at.0).hypot(y - at.1) - SHRINK_EPS_M
        };
        if blocked || loose.iter().any(closes) {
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

/// What a box on something at `at` is judged by once points are `seen`: `cost` with every cell that
/// holds one occupied, what is under the box, and the points it is judged on beside the cells.
pub(crate) fn pressed_among(
    fp: &Footprint,
    cost: &Grid<u8>,
    seen: &Points,
    at: (f64, f64, f64),
) -> (Grid<u8>, Pressed, Vec<Cell>) {
    let marked = seen.marked(cost);
    let mut pressed = fp.pressed(&marked, at.0, at.1, at.2);
    let mut beside = fp.press_points(&mut pressed, seen, cost.data.len(), at);
    // No cell stands for these; one under the box is among those above, and may stay.
    let off = |c: &&Cell| !fp.holds_any(&[**c], at.0, at.1, at.2, 0.0);
    beside.extend(seen.off_grid().iter().filter(off));
    (marked, pressed, beside)
}

/// Whether a box at `pose` is on a cell (`pressed` holds those under it) or within `grow` of one.
fn in_contact(
    fp: &Footprint,
    crop: &Grid<u8>,
    points: Option<&Points>,
    pose: Pose2,
    pressed: &Pressed,
    grow: f64,
) -> bool {
    let pad = fp.circumscribed_m() + grow;
    let (x, y) = (pose.x_m, pose.y_m);
    let around = obstacles_in(crop, points, [x - pad, x + pad, y - pad, y + pad]);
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
    let (from, by) = with_margin(from, by, w);
    fp.sweep_hit(cost, x, y, from, by)
}

/// Whether [`arc_hit`]'s sweep covers any of `cells`, of a grid of `res` metres a cell.
pub(crate) fn arc_held(
    fp: &Footprint,
    cells: &[Cell],
    res: f64,
    at: (f64, f64),
    from: f64,
    by: f64,
    w: f64,
) -> bool {
    let (from, by) = with_margin(from, by, w);
    fp.sweep_holds(cells, res, at, from, by)
}

/// The turn `(from, by)` run [`TRIM_MARGIN_RAD`] past both ends.
fn with_margin(from: f64, by: f64, w: f64) -> (f64, f64) {
    let m = TRIM_MARGIN_RAD.copysign(if by == 0.0 { w } else { by });
    (from - m, by + 2.0 * m)
}

/// Whether a turn in place at `pose` through `by` radians (`w` says which way a zero turn goes)
/// sweeps no occupied cell: what the guard admits a turn with a target on where the corner circle
/// is blocked, and what MPPI hands RPP only when it holds.
///
/// The sweep looks at headings a step apart, counted from `pose`, so later in the same turn it looks
/// at others: a turn to be begun is asked about with [`spare`].
pub(crate) fn turn_clear(fp: &Footprint, crop: &Grid<u8>, pose: Pose2, by: f64, w: f64) -> bool {
    arc_hit(fp, crop, pose.x_m, pose.y_m, pose.theta_rad, by, w).is_none()
}

/// `fp` with half a step of the sweep more on every side: a turn that is clear with it is clear for
/// `fp` from whichever heading it is swept.
pub(crate) fn spare(fp: Footprint, cost: &Grid<u8>) -> Footprint {
    fp.grown(SWEEP_STEP_CELLS / 2.0 * cost.res)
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
mod tests;

#[cfg(test)]
mod speed_tests;
