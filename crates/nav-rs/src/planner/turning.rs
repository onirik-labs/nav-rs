//! The turn-aware layer: where the base may turn in place at the start and the goal, the lead out
//! and the straight approach when it may not, around the plain A* path.

use crate::costmap::centre_blocked;
use crate::follow::FollowParams;
use crate::footprint::Footprint;
use crate::guard::{TRIM_MARGIN_RAD, arc_hit};
use crate::{Grid, wrap};

use super::astar::pull;
use super::check::{box_hits, segment_box_clear, segment_cells, segment_samples};
use super::{PlanError, PlanOpts, clear, plan};

/// The longest straight lead-out [`plan_turning`] tries ahead of a start that may not turn: about
/// a body length and a half, so the lead-out stays near the start.
pub(super) const LEAD_MAX_M: f64 = 1.0;

/// Of the carrot's distance at speed, how far short of a vertex RPP may turn in place.
const TURN_WINDOW: f64 = 1.0;

/// How far past its last legs' headings RPP may arrive at a turn in place: in the scenario sweep
/// of final turns (RPP and MPPI) arrivals overshoot by 10.5 deg at most. Judged on the legs alone,
/// a 175 deg turn arriving 7 deg past them would run the other way round, into a cell.
const ARRIVE_SLACK_RAD: f64 = 12.0 * std::f64::consts::PI / 180.0;

/// How far into its turn back a lead-out's turn is judged off the line: in the lead-out sweep,
/// MPPI hands RPP that turn up to 6.9 cm off the line and 8 to 75 deg into it, both on the turn's
/// side.
const LEAD_SIDE_M: f64 = 0.08;

/// Goal cells [`plan_turning`] tries for a goal it may not turn on, nearest first.
const GOAL_TRIES: usize = 4;

/// Lead-out points whose corner circle is blocked that [`plan_turning`] plans on from, to judge
/// their turn on its arc: each costs an A* the circle never spent, so only a few are tried.
const LEAD_ARC_TRIES: usize = 3;

/// The shortest straight leg [`approach`] plans onto a goal, in carrots at speed. RPP cuts the
/// corner at the turn and arrives a centimetre to the side and over 5 deg off the heading, which
/// the goal's blocked turn cannot correct, from legs up to 2.5 carrots in a closed-loop test
/// (joins of 45 to 135 deg, the default and a small base's limits).
const APPROACH_MIN_CARROTS: f64 = 3.0;

/// How much farther back than its shortest leg [`approach`] looks for a turn point...
const APPROACH_SPAN_M: f64 = 1.0;

/// ...in steps this long: a doorway's near points share one blocked turn window, so cell steps
/// spent a capped search on them, and each point costs an A*.
const APPROACH_STEP_M: f64 = 0.2;

/// RPP's turns in place, which a box's plan keeps where the corner circle is clear. A new path
/// always starts in `Align` (`Follower::reset`), so it turns in place whenever the carrot is
/// more than `aligned_rad` off the nose; the final turn onto the goal heading is in place too.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turns {
    pub start_yaw: f64,
    /// NaN: any heading will do, and no turn is made at the end.
    pub goal_yaw: f64,
    /// `FollowParams::aligned_rad`: a start this far off its carrot turns in place.
    pub aligned_rad: f64,
    /// `FollowParams::yaw_tol_rad`: an arrival this far off the goal heading turns in place.
    pub yaw_tol_rad: f64,
    /// `FollowParams::lookahead_min_m`: the carrot's distance from rest.
    pub lookahead_m: f64,
    /// The carrot's distance at full speed (`lookahead_time_s` x `v_max`, clamped).
    pub track_lookahead_m: f64,
    /// `FollowParams::xy_tol_m`: the final turn starts this far short of the path's end.
    pub xy_tol_m: f64,
}

impl Turns {
    /// The turns RPP with `p`, at most `v_max`, makes from `start_yaw` onto `goal_yaw`.
    pub fn rpp(p: &FollowParams, v_max: f64, start_yaw: f64, goal_yaw: f64) -> Self {
        Self {
            track_lookahead_m: (v_max * p.lookahead_time_s)
                .clamp(p.lookahead_min_m, p.lookahead_max_m),
            start_yaw,
            goal_yaw,
            aligned_rad: p.aligned_rad,
            yaw_tol_rad: p.yaw_tol_rad,
            lookahead_m: p.lookahead_min_m,
            xy_tol_m: p.xy_tol_m,
        }
    }
}

/// The point `s` metres along `path` (its end past it).
fn point_along(path: &[(f64, f64)], mut s: f64) -> (f64, f64) {
    for w in path.windows(2) {
        let l = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
        if s <= l && l > 0.0 {
            let f = s / l;
            return (
                w[0].0 + f * (w[1].0 - w[0].0),
                w[0].1 + f * (w[1].1 - w[0].1),
            );
        }
        s -= l;
    }
    *path.last().expect("a path has a point")
}

/// Whether following `path` from `yaw` starts with a turn in place: its carrot, at rest, is more
/// than `aligned_rad` off the nose.
fn starts_with_turn(path: &[(f64, f64)], yaw: f64, t: &Turns) -> bool {
    let c = point_along(path, t.lookahead_m);
    let (x, y) = path[0];
    (c.0 - x).hypot(c.1 - y) > 1e-9 && wrap((c.1 - y).atan2(c.0 - x) - yaw).abs() > t.aligned_rad
}

/// Whether a final turn near `q` (anywhere within `xy_tol_m` of it) may hit an occupied cell.
fn goal_turn_hit(cost: &Grid<u8>, fp: &Footprint, q: (f64, f64), t: &Turns) -> bool {
    crate::footprint::lethal_within(cost, q.0, q.1, fp.circumscribed_m() + t.xy_tol_m).is_some()
}

/// Whether arriving along `path` needs a turn in place onto `goal_yaw`: its last leg is off the
/// heading, or on it but shorter than [`APPROACH_MIN_CARROTS`] carrots at speed after a turn, so
/// RPP, cutting that turn, arrives off the heading.
fn ends_with_turn(path: &[(f64, f64)], arrive_yaw: f64, t: &Turns) -> bool {
    if t.goal_yaw.is_nan() {
        return false;
    }
    if path.len() < 2 {
        return wrap(t.goal_yaw - arrive_yaw).abs() > t.yaw_tol_rad;
    }
    let mut run = 0.0;
    for w in path.windows(2).rev() {
        let (a, b) = (w[0], w[1]);
        if wrap(t.goal_yaw - (b.1 - a.1).atan2(b.0 - a.0)).abs() > t.yaw_tol_rad {
            return run < APPROACH_MIN_CARROTS * t.track_lookahead_m;
        }
        run += (b.0 - a.0).hypot(b.1 - a.1);
    }
    false
}

/// Whether a turn in place at `q` between `from` and each of `to`, each the short way, may hit an
/// occupied cell: a clear corner circle is enough, as the guard rules; else the outline swept
/// over the smallest arc round `from` holding every one of them, [`TRIM_MARGIN_RAD`] past both
/// ends ([`arc_hit`], the guard's own sweep of a turn it knows the end of). A turn the follower
/// makes may stop anywhere in that arc, so the arc bounds it. One within the margin of half a
/// revolution may go either way (`wrap` flips its sign on the pose's noise): the circle.
fn turn_arc_hit(
    cost: &Grid<u8>,
    fp: &Footprint,
    q: (f64, f64),
    from: f64,
    to: impl IntoIterator<Item = f64>,
) -> bool {
    if fp.turn_hit(cost, q.0, q.1).is_none() {
        return false;
    }
    let (mut lo, mut hi) = (0.0f64, 0.0f64);
    for h in to {
        let d = wrap(h - from);
        (lo, hi) = (lo.min(d), hi.max(d));
    }
    let half = std::f64::consts::PI - TRIM_MARGIN_RAD;
    if hi > half || lo < -half {
        return true;
    }
    arc_hit(fp, cost, q.0, q.1, from + lo, hi - lo, 1.0).is_some()
}

/// Whether a turn in place at `s` from `yaw` onto `path` may hit an occupied cell: the opening
/// turn (`s` its first point) or a lead-out's (`s` on the lead-out, `path` the plan on from its
/// end). RPP aligns on its carrot's bearing (under MPPI too, which hands RPP these turns:
/// `MppiFollower::hands_over`), the carrot
/// `lookahead_m` along the path from rest but up to `track_lookahead_m` on a path swapped while
/// it still moves (`Follower::reset` keeps the speed), so the planner cannot know which. The arc
/// holds both, the first leg's heading (where the carrot settles as it tracks, and what a folded
/// lead-out turns onto) and every vertex between: a bearing along a straight leg is monotone, so
/// those bound every carrot.
fn start_turn_hit(
    cost: &Grid<u8>,
    fp: &Footprint,
    s: (f64, f64),
    path: &[(f64, f64)],
    yaw: f64,
    slack: f64,
    t: &Turns,
) -> bool {
    let lead = path
        .windows(2)
        .find(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1) > 1e-9)
        .map(|w| (w[1].1 - w[0].1).atan2(w[1].0 - w[0].0));
    let mut aims = vec![
        point_along(path, t.lookahead_m),
        point_along(path, t.track_lookahead_m),
    ];
    let mut run = 0.0;
    for w in path.windows(2) {
        let first = run == 0.0;
        run += (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
        if first || run <= t.track_lookahead_m {
            aims.push(w[1]);
        }
    }
    let heads = aims
        .into_iter()
        .filter(|a| (a.0 - s.0).hypot(a.1 - s.1) > 1e-9)
        .map(|a| (a.1 - s.1).atan2(a.0 - s.0))
        .chain(lead)
        .chain([yaw - slack, yaw + slack]);
    turn_arc_hit(cost, fp, s, yaw, heads)
}

/// [`start_turn_hit`] for a lead-out's turn back at `q` onto `rest`: from `yaw` with
/// [`ARRIVE_SLACK_RAD`] either side, and [`LEAD_SIDE_M`] into the turn too. MPPI drives the
/// lead-out by its rollouts, cuts into the turn and hands RPP the rest of it off the line.
fn lead_turn_hit(
    cost: &Grid<u8>,
    fp: &Footprint,
    q: (f64, f64),
    rest: &[(f64, f64)],
    yaw: f64,
    t: &Turns,
) -> bool {
    let c = point_along(rest, t.lookahead_m);
    let into = wrap((c.1 - q.1).atan2(c.0 - q.0) - yaw).signum() * LEAD_SIDE_M;
    let side = (q.0 - yaw.sin() * into, q.1 + yaw.cos() * into);
    [q, side]
        .into_iter()
        .any(|p| start_turn_hit(cost, fp, p, rest, yaw, ARRIVE_SLACK_RAD, t))
}

/// The headings of `path`'s legs over its last `w` metres, the leg reaching past them included.
fn trailing_headings(path: &[(f64, f64)], w: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let mut left = w;
    for s in path.windows(2).rev() {
        let l = (s[1].0 - s[0].0).hypot(s[1].1 - s[0].1);
        if l > 1e-9 {
            out.push((s[1].1 - s[0].1).atan2(s[1].0 - s[0].0));
        }
        left -= l;
        if left <= 0.0 {
            break;
        }
    }
    out
}

/// Whether the final turn arriving along `path` (from `yaw` if it has no leg) onto `goal_yaw` may
/// hit an occupied cell, wherever it starts within `xy_tol_m` short of the end.
fn final_turn_hit(
    cost: &Grid<u8>,
    fp: &Footprint,
    path: &[(f64, f64)],
    yaw: f64,
    t: &Turns,
) -> bool {
    !turn_clear_at_end(cost, fp, path, t.xy_tol_m, t.goal_yaw, yaw, t)
}

/// [`plan`], [`simplify`]d, and the goal's turn kept clear: when the arrival needs a turn in
/// place and its arc there is blocked ([`final_turn_hit`]), the nearest cells within the
/// tolerance whose corner circle is clear are tried instead, then a turn back along the goal's
/// heading ([`approach`]). A moved cell is judged on its circle, not its arc: that needs its own
/// A* first, and a cell a few centimetres off whose arc clears where the goal's does not would
/// win over the approach that reaches the goal where asked.
fn route(
    cost: &Grid<u8>,
    start: (f64, f64),
    yaw: f64,
    goal: (f64, f64),
    opts: &PlanOpts,
    t: &Turns,
    with_approach: bool,
) -> Result<Vec<(f64, f64)>, PlanError> {
    let fp = &opts.footprint;
    let path = pull(&plan(cost, start, goal, opts)?, cost, fp, opts.cost_weight);
    if !ends_with_turn(&path, yaw, t) || !final_turn_hit(cost, fp, &path, yaw, t) {
        return Ok(path);
    }
    let r = (opts.goal_tolerance_m / cost.res).ceil() as isize;
    let (gx, gy) = cost.cell_of(goal.0, goal.1).ok_or(PlanError::GoalOffGrid)?;
    let mut cands: Vec<(f64, (f64, f64))> = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            let (x, y) = (gx as isize + dx, gy as isize + dy);
            if x < 0 || y < 0 || x >= cost.width as isize || y >= cost.height as isize {
                continue;
            }
            let (x, y) = (x as usize, y as usize);
            let q = cost.center(x, y);
            let d = (q.0 - goal.0).hypot(q.1 - goal.1);
            if d <= opts.goal_tolerance_m
                && clear(cost.at(x, y))
                && !box_hits(cost, fp, q.0, q.1, t.goal_yaw)
                && !goal_turn_hit(cost, fp, q, t)
            {
                cands.push((d, q));
            }
        }
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    let exact = PlanOpts {
        goal_tolerance_m: 0.0,
        ..*opts
    };
    cands
        .into_iter()
        .take(GOAL_TRIES)
        .find_map(|(_, q)| plan(cost, start, q, &exact).ok())
        .map(|p| pull(&p, cost, fp, opts.cost_weight))
        .or_else(|| {
            with_approach
                .then(|| approach(cost, start, goal, &exact, t))
                .flatten()
        })
        .ok_or(PlanError::TurnBlocked)
}

/// For a goal no cell within the tolerance may be turned on (a doorway: the corner circle
/// reaches both jambs): turn at a point `a` back along the goal's heading, then drive straight
/// in. The last leg is [`APPROACH_MIN_CARROTS`] carrots at speed or more, so RPP has settled on
/// it by the goal and arrives within `yaw_tol_rad`; the corner circle is clear over the last
/// carrot at speed before `a`, where the carrot swinging onto that leg makes RPP turn. Nearest
/// `a` first.
fn approach(
    cost: &Grid<u8>,
    start: (f64, f64),
    goal: (f64, f64),
    exact: &PlanOpts,
    t: &Turns,
) -> Option<Vec<(f64, f64)>> {
    let fp = &exact.footprint;
    let (s, c) = t.goal_yaw.sin_cos();
    let window = TURN_WINDOW * t.track_lookahead_m;
    let shortest = APPROACH_MIN_CARROTS * t.track_lookahead_m;
    let steps = (APPROACH_SPAN_M / APPROACH_STEP_M).round() as usize;
    (0..=steps)
        .map(|k| shortest + k as f64 * APPROACH_STEP_M)
        .map(|d| (goal.0 - d * c, goal.1 - d * s))
        .filter(|&a| {
            cost.at_xy(a.0, a.1).is_some_and(clear)
                && segment_cells(cost, a, goal).all(|k| k.is_some_and(clear))
                && segment_box_clear(cost, fp, a, goal)
        })
        .find_map(|a| {
            let mut p = pull(
                &plan(cost, start, a, exact).ok()?,
                cost,
                fp,
                exact.cost_weight,
            );
            if *p.last()? != a
                || !turn_clear_at_end(cost, fp, &p, window, t.goal_yaw, t.start_yaw, t)
            {
                return None;
            }
            p.push(goal);
            Some(p)
        })
}

/// Whether a turn in place onto `to` is clear ([`turn_arc_hit`]) at every quarter-cell sample of
/// the last `w` metres of `path`, `xy_tol_m` to either side of it and round its end, from each
/// heading of its legs over the last [`APPROACH_MIN_CARROTS`] carrots at speed (`yaw` on a path
/// with none), [`ARRIVE_SLACK_RAD`] past them: RPP cuts a corner and arrives off a short last
/// leg's heading, between it and the legs before, and off its line.
fn turn_clear_at_end(
    cost: &Grid<u8>,
    fp: &Footprint,
    path: &[(f64, f64)],
    w: f64,
    to: f64,
    yaw: f64,
    t: &Turns,
) -> bool {
    // The end on its own first: a one-point path (the start on the turn point) has no segment.
    let Some(&end) = path.last() else {
        return true;
    };
    let mut legs = trailing_headings(path, APPROACH_MIN_CARROTS * t.track_lookahead_m);
    if legs.is_empty() {
        legs.push(yaw);
    }
    let heads: Vec<f64> = legs
        .iter()
        .flat_map(|h| [h - ARRIVE_SLACK_RAD, *h, h + ARRIVE_SLACK_RAD])
        .collect();
    let arc = |q: (f64, f64)| turn_arc_hit(cost, fp, q, to, heads.iter().copied());
    let across = |h: f64| (-h.sin() * t.xy_tol_m, h.cos() * t.xy_tol_m);
    let hit = |q: (f64, f64), n: (f64, f64)| {
        [q, (q.0 + n.0, q.1 + n.1), (q.0 - n.0, q.1 - n.1)]
            .into_iter()
            .any(arc)
    };
    // The final turn starts anywhere within `xy_tol_m` of the end, past it too.
    let mut disc = (0..8).map(|k| {
        let a = f64::from(k) * std::f64::consts::FRAC_PI_4;
        (end.0 + t.xy_tol_m * a.cos(), end.1 + t.xy_tol_m * a.sin())
    });
    if hit(end, across(legs[0])) || disc.any(arc) {
        return false;
    }
    let mut left = w;
    for s in path.windows(2).rev() {
        let (a, b) = (s[0], s[1]);
        let l = (b.0 - a.0).hypot(b.1 - a.1);
        let n = segment_samples(a, b, cost.res);
        let side = across((b.1 - a.1).atan2(b.0 - a.0));
        for k in 1..=n {
            let f = k as f64 / n as f64;
            if f * l > left + 1e-9 {
                return true;
            }
            let q = (b.0 + f * (a.0 - b.0), b.1 + f * (a.1 - b.1));
            if hit(q, side) {
                return false;
            }
        }
        left -= l;
    }
    true
}

/// [`plan`] then [`simplify`](super::simplify) for a base that turns in place as RPP does (`t`): a box may turn
/// only where its corner circle (the circumscribed radius) is clear of occupied cells or the
/// outline swept over the turn's own arc is (`turn_arc_hit`), as the guard rules
/// (`guard_aimed`). A start that must turn and may not first drives a straight lead-out along
/// its heading, up to `LEAD_MAX_M`, to the nearest point where it may; a goal it may not turn
/// on moves within the tolerance, or is approached straight on its heading from a point where
/// the turn is clear (`route`). Neither possible: [`PlanError::TurnBlocked`], at once, rather
/// than a plan the guard holds for its 5 s.
///
/// No reverse lead-out: RPP never drives backwards, and the map behind the base may be unobserved.
/// Turns mid-path are not checked: RPP realigns there only when its carrot swings past
/// `rotate_to_heading_rad`, which a vertex angle alone does not tell; the guard judges those on
/// their own swept arc (`guard_aimed`). Every arc judged here is RPP's turn under MPPI too, which
/// hands RPP the opening, the final turn and the turns in between that `MppiFollower::hands_over`
/// names, and arcs on through a turn where the circle is clear.
/// A circle needs none of this: its turn sweeps nothing new.
pub fn plan_turning(
    cost: &Grid<u8>,
    start: (f64, f64),
    goal: (f64, f64),
    opts: &PlanOpts,
    t: &Turns,
) -> Result<Vec<(f64, f64)>, PlanError> {
    // Every check below steps in cells: a grid with no cell size, or a start on no cell, has
    // none to step through.
    if !(cost.res > 0.0 && cost.cell_of(start.0, start.1).is_some()) {
        return Err(PlanError::StartOffGrid);
    }
    let fp = opts.footprint;
    if fp.is_circle() {
        return plan(cost, start, goal, opts).map(|p| pull(&p, cost, &fp, opts.cost_weight));
    }
    let direct = route(cost, start, t.start_yaw, goal, opts, t, true);
    let free_here = fp.turn_hit(cost, start.0, start.1).is_none();
    // Without a plan there is no arc: the circle decides which error a failed plan reports.
    let fine = |p: &Vec<(f64, f64)>| {
        !starts_with_turn(p, t.start_yaw, t)
            || !start_turn_hit(cost, &fp, p[0], p, t.start_yaw, 0.0, t)
    };
    match direct {
        Ok(p) if fine(&p) => return Ok(p),
        Err(e) if e != PlanError::TurnBlocked && free_here => return Err(e),
        _ => {}
    }
    // A straight lead-out: at least the carrot's distance, so the start does not turn, and a
    // clear turn over its last carrot at speed: RPP may realign that far short of the turn (the
    // carrot swings past `rotate_to_heading_rad`, or the follower takes the folded leg). Clear
    // means the corner circle, or, given the rest of the plan, the turn's arc onto it from each
    // point there ([`start_turn_hit`]).
    let (s, c) = t.start_yaw.sin_cos();
    let at = |d: f64| (start.0 + d * c, start.1 + d * s);
    let pressed = fp.pressed(cost, start.0, start.1, t.start_yaw);
    let escaping = !pressed.is_empty() || cost.at_xy(start.0, start.1).is_none_or(|c| !clear(c));
    let step = cost.res;
    let mut d = t.lookahead_m;
    // Each lead-out point may cost an approach's six A*s; only the nearest tries one, after the
    // rest.
    let turn_ok = |d: f64, rest: Option<&[(f64, f64)]>| {
        let n = segment_samples(start, at(d), cost.res);
        (0..=n).all(|k| {
            let dk = d * k as f64 / n as f64;
            let q = at(dk);
            d - dk > TURN_WINDOW * t.track_lookahead_m
                || match rest {
                    None => fp.turn_hit(cost, q.0, q.1).is_none(),
                    Some(r) => !lead_turn_hit(cost, &fp, q, r, t.start_yaw, t),
                }
        })
    };
    let mut first_ok = None;
    let mut arc_tries = 0;
    while d <= LEAD_MAX_M + 1e-9 {
        let p = at(d);
        let n = segment_samples(start, p, cost.res);
        let lead_ok = (0..=n).all(|k| {
            let q = at(d * k as f64 / n as f64);
            // As `first_blocked` judges a first segment: escaping, or clear from the start.
            cost.at_xy(q.0, q.1).is_some_and(|c| {
                if escaping {
                    !centre_blocked(c) && fp.keeps_off(&pressed, cost, q.0, q.1, t.start_yaw)
                } else {
                    clear(c) && !box_hits(cost, &fp, q.0, q.1, t.start_yaw)
                }
            })
        });
        if !lead_ok {
            break;
        }
        if turn_ok(d, None) {
            first_ok.get_or_insert(p);
            if let Ok(rest) = route(cost, p, t.start_yaw, goal, opts, t, false) {
                return Ok([vec![start], rest].concat());
            }
        } else if arc_tries < LEAD_ARC_TRIES && turn_ok(d, Some(&[p, goal])) {
            // Only where the turn straight at the goal clears its arc, a cheap guess, does the
            // plan on get an A*; the arc it turns onto is then judged on that plan.
            arc_tries += 1;
            if let Ok(rest) = route(cost, p, t.start_yaw, goal, opts, t, false)
                && turn_ok(d, Some(&rest))
            {
                return Ok([vec![start], rest].concat());
            }
        }
        d += step;
    }
    if let Some(p) = first_ok
        && let Ok(rest) = route(cost, p, t.start_yaw, goal, opts, t, true)
    {
        return Ok([vec![start], rest].concat());
    }
    match direct {
        Err(e) if e != PlanError::TurnBlocked && !free_here => Err(e),
        _ => Err(PlanError::TurnBlocked),
    }
}

#[cfg(test)]
mod tests {
    use super::super::first_blocked;
    use super::super::fixtures::*;
    use super::*;

    use crate::costmap::{CostParams, costmap};
    use crate::test_support::OCC;

    /// Closed loop: RPP (`FollowParams::default`) drives `path` from `start` onto `goal_yaw`
    /// through the box guard on `c`, 0.05 s ticks. `Ok` on arrival, `Err` with the guard's
    /// verdict when it holds the base a second.
    fn drive_through_guard(
        c: &Grid<u8>,
        path: &[(f64, f64)],
        start: crate::Pose2,
        goal_yaw: f64,
    ) -> Result<crate::Pose2, crate::guard::Verdict> {
        use crate::follow::{Base, DiffDriveBase, Follower, Limits};
        use crate::guard::{Aimed, GuardParams, Verdict, guard_aimed};
        let base = DiffDriveBase {
            limits: Limits::default(),
        };
        let gp = GuardParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..GuardParams::default()
        };
        let mut f = Follower::new(FollowParams::default());
        let (mut pose, mut held) = (start, 0);
        for _ in 0..4000 {
            let here = c.at_xy(pose.x_m, pose.y_m).unwrap_or(0);
            let cmd = f.step(pose, path, goal_yaw, here, &base.limits, 0.05);
            if f.done() {
                return Ok(pose);
            }
            let aimed = Aimed {
                cmd,
                turn_to: f.turning_to(),
            };
            let (out, v) = guard_aimed(aimed, pose, Some(c), 0, &[], &base, &gp);
            if let Verdict::Stopped(_) = v {
                f.note_stopped();
                held += 1;
                if held > 20 {
                    return Err(v);
                }
            } else {
                held = 0;
            }
            pose = base.step(pose, out, 0.05);
        }
        panic!("never arrived: {pose:?}");
    }

    /// An arrival on the heading after a turn counts as a turn only on a leg shorter than
    /// [`APPROACH_MIN_CARROTS`] carrots at speed (0.45 m each here): 2 m does not, 0.5 m does.
    #[test]
    fn only_a_short_leg_on_the_heading_counts_as_a_turn() {
        let t = turns(0.0, std::f64::consts::FRAC_PI_2);
        assert!(!ends_with_turn(
            &[(0.0, 0.0), (1.0, 0.0), (1.0, 2.0)],
            0.0,
            &t
        ));
        assert!(ends_with_turn(
            &[(0.0, 0.0), (1.0, 0.0), (1.0, 0.5)],
            0.0,
            &t
        ));
        assert!(
            !ends_with_turn(&[(1.0, 0.0), (1.0, 0.5)], 0.0, &t),
            "no turn before it"
        );
    }

    /// Facing +x in the 0.7 m corridor, 0.225 m from its east mouth, with the goal back west of
    /// it: the plain plan turns in place at once, which the guard refuses. The turning plan
    /// drives out of the mouth first and turns where the corner circle is clear.
    #[test]
    fn a_start_that_may_not_turn_leads_out_ahead_to_where_it_may() {
        use crate::guard::{StopReason, Verdict};
        let c = costmap(&long_corridor(), &box_params());
        let (start, goal) = ((2.775, 1.025), (0.45, 1.0));
        let pose = crate::Pose2 {
            x_m: start.0,
            y_m: start.1,
            theta_rad: 0.0,
        };
        let goal_yaw = std::f64::consts::PI;
        let plain = crate::planner::simplify(
            &plan(&c, start, goal, &box_opts()).unwrap(),
            &c,
            &box_opts().footprint,
        );
        assert_eq!(
            drive_through_guard(&c, &plain, pose, goal_yaw),
            Err(Verdict::Stopped(StopReason::TurnBlocked))
        );
        let p = plan_turning(&c, start, goal, &box_opts(), &turns(0.0, goal_yaw)).unwrap();
        // Straight ahead first, out past the corner circle's reach of the mouth (x 3.0).
        assert!(p[1].0 > 3.3 && (p[1].1 - start.1).abs() < 1e-9, "{p:?}");
        assert_eq!(
            first_blocked(&p, &c, &crate::footprint::REFERENCE_BOX),
            None
        );
        let end = drive_through_guard(&c, &p, pose, goal_yaw).expect("arrives");
        let last = *p.last().unwrap();
        assert!((end.x_m - last.0).hypot(end.y_m - last.1) < 0.1, "{end:?}");
    }

    /// Deeper in (1.4 m from the mouth) no lead-out within 1 m frees the turn: refused at once.
    #[test]
    fn a_start_with_no_lead_out_is_turn_blocked() {
        let c = costmap(&long_corridor(), &box_params());
        assert_eq!(
            plan_turning(
                &c,
                (1.625, 1.025),
                (0.45, 1.0),
                &box_opts(),
                &turns(0.0, 0.0)
            ),
            Err(PlanError::TurnBlocked)
        );
        // Facing its way out there is no turn to make.
        assert!(
            plan_turning(
                &c,
                (1.625, 1.025),
                (0.45, 1.0),
                &box_opts(),
                &turns(std::f64::consts::PI, std::f64::consts::PI)
            )
            .is_ok()
        );
        // A grid with no cell size has no cell for the start.
        let flat = Grid::new(0.0, 0.0, 0.0, 20, 20, 0u8);
        assert_eq!(
            plan_turning(&flat, (0.5, 0.5), (0.8, 0.5), &box_opts(), &turns(0.0, 0.0)),
            Err(PlanError::StartOffGrid)
        );
    }

    /// A goal in the corridor's mouth whose heading needs a turn there: the end moves within the
    /// tolerance to where the corner circle is clear, and RPP arrives and turns.
    #[test]
    fn a_goal_that_may_not_be_turned_on_moves_to_where_it_may() {
        let c = costmap(&long_corridor(), &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let (start, goal) = ((0.625, 1.025), (3.2, 1.0));
        let up = std::f64::consts::FRAC_PI_2;
        assert!(
            bx.turn_hit(&c, goal.0, goal.1).is_some(),
            "blocked at the goal"
        );
        let p = plan_turning(&c, start, goal, &box_opts(), &turns(0.0, up)).unwrap();
        let end = *p.last().unwrap();
        assert!(
            crate::footprint::lethal_within(&c, end.0, end.1, 0.4714 + 0.08).is_none(),
            "{end:?}"
        );
        assert!((end.0 - goal.0).hypot(end.1 - goal.1) <= 0.25, "{end:?}");
        let pose = crate::Pose2 {
            x_m: start.0,
            y_m: start.1,
            theta_rad: 0.0,
        };
        drive_through_guard(&c, &p, pose, up).expect("arrives and turns");
        // Deep in the corridor nothing within 0.25 m may turn.
        assert_eq!(
            plan_turning(&c, start, (2.0, 1.0), &box_opts(), &turns(0.0, up)),
            Err(PlanError::TurnBlocked)
        );
        // Arriving on the goal's heading needs no turn at all.
        assert!(plan_turning(&c, start, (2.0, 1.0), &box_opts(), &turns(0.0, 0.0)).is_ok());
    }

    /// A 4 m x 5 m room split at y = 3 m by a 0.1 m wall with a 0.8 m doorway (x 1.6 .. 2.4),
    /// and a post at (2.425, 1.625): 0.425 m beside the doorway's axis, outside the box's
    /// 0.315 m half-width, inside its 0.4714 m corner circle.
    fn doorway() -> Grid<i8> {
        let (w, h) = (80, 100);
        let mut g = Grid::new(0.0, 0.0, 0.05, w, h, -10i8);
        for x in 0..w {
            g.data[x] = OCC;
            g.data[(h - 1) * w + x] = OCC;
        }
        for y in 0..h {
            g.data[y * w] = OCC;
            g.data[y * w + w - 1] = OCC;
        }
        for y in 60..62 {
            for x in (0..32).chain(48..w) {
                g.data[y * w + x] = OCC;
            }
        }
        g.data[32 * w + 48] = OCC;
        g
    }

    /// The doorway goal (2.0, 3.0), facing north through it. Its corner circle reaches both jambs
    /// and nothing within the tolerance turns, so the turn onto its heading is made back on the
    /// doorway's axis, past the post, and the base drives straight in, from either side.
    #[test]
    fn a_goal_that_may_not_be_turned_on_is_approached_straight_on_its_heading() {
        let c = costmap(&doorway(), &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let (goal, up) = ((2.0, 3.0), std::f64::consts::FRAC_PI_2);
        assert!(bx.turn_hit(&c, goal.0, goal.1).is_some(), "the jambs");
        assert!(!box_hits(&c, &bx, goal.0, goal.1, up), "the box fits");
        let t = turns(0.0, up);
        // From (0.6, 2.0) a plain plan ends on a 0.2 m leg on the heading after a turn, which RPP
        // cuts, so that arrival counts as a turn.
        for start in [(0.6, 2.0), (0.6, 1.0), (1.0, 0.6), (3.4, 1.0), (3.4, 2.4)] {
            let p = plan_turning(&c, start, goal, &box_opts(), &t)
                .unwrap_or_else(|e| panic!("from {start:?}: {e:?}"));
            assert_eq!(first_blocked(&p, &c, &bx), None, "{p:?}");
            assert_eq!(*p.last().unwrap(), goal, "{p:?}");
            let (a, b) = (p[p.len() - 2], p[p.len() - 1]);
            assert!(
                ((b.1 - a.1).atan2(b.0 - a.0) - up).abs() < 1e-9
                    && b.1 - a.1 >= APPROACH_MIN_CARROTS * t.track_lookahead_m - 1e-9,
                "{p:?}"
            );
            // Where the turn is made its arc is clear, the post included. Its corner circle need
            // not be: from (3.4, 2.4) the turn point is (2.0, 1.45), 0.2 m nearer the
            // goal than on the circle, and the post is inside that circle, behind the turn.
            let w = TURN_WINDOW * t.track_lookahead_m;
            assert!(
                turn_clear_at_end(&c, &bx, &p[..p.len() - 1], w, up, 0.0, &t),
                "{a:?}"
            );
            let pose = crate::Pose2 {
                x_m: start.0,
                y_m: start.1,
                theta_rad: 0.0,
            };
            let end = drive_through_guard(&c, &p, pose, up).expect("arrives");
            assert!((end.x_m - goal.0).hypot(end.y_m - goal.1) < 0.1, "{end:?}");
        }
        // Facing along the wall the approach would start in a jamb: still refused.
        assert_eq!(
            plan_turning(&c, (0.6, 2.0), goal, &box_opts(), &turns(0.0, 0.0)),
            Err(PlanError::TurnBlocked)
        );
    }

    /// The mirror at the start: a base in the doorway that may not turn there leads out
    /// straight, turns where it may and comes back through; one standing across the doorway has
    /// a jamb ahead, no lead-out, and would need to reverse, which RPP never does.
    #[test]
    fn a_start_in_a_doorway_leads_out_or_is_turn_blocked() {
        let c = costmap(&doorway(), &box_params());
        let up = std::f64::consts::FRAC_PI_2;
        let door = (2.0, 3.0);
        let pose = |yaw| crate::Pose2 {
            x_m: door.0,
            y_m: door.1,
            theta_rad: yaw,
        };
        let p = plan_turning(&c, door, (2.0, 4.4), &box_opts(), &turns(-up, up)).unwrap();
        assert!(p[1].1 < door.1 && (p[1].0 - door.0).abs() < 1e-9, "{p:?}");
        assert_eq!(
            first_blocked(&p, &c, &crate::footprint::REFERENCE_BOX),
            None
        );
        drive_through_guard(&c, &p, pose(-up), up).expect("out, round and back through");
        assert_eq!(
            plan_turning(&c, door, (1.0, 1.0), &box_opts(), &turns(0.0, 0.0)),
            Err(PlanError::TurnBlocked)
        );
    }

    /// The turn window runs back along the way in, across its vertices: a post 0.425 m beside
    /// the way, 0.575 m short of the turn point, is in the window of a carrot at speed (0.45 m)
    /// only on the leg before the last, and in neither the 0.2 m window nor the turn point's
    /// own corner circle.
    #[test]
    fn the_turn_window_covers_the_way_into_the_turn_point() {
        let mut g = room();
        let (ix, iy) = g.cell_of(2.16, 1.41).unwrap();
        g.data[iy * 80 + ix] = OCC;
        let c = costmap(&g, &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let path = [(1.0, 1.0), (2.4, 1.0), (2.75, 1.0)];
        assert!(bx.turn_hit(&c, 2.4, 1.0).is_none(), "the last leg is clear");
        let (up, t) = (
            std::f64::consts::FRAC_PI_2,
            turns(0.0, std::f64::consts::FRAC_PI_2),
        );
        assert!(!turn_clear_at_end(&c, &bx, &path, 0.45, up, 0.0, &t));
        assert!(turn_clear_at_end(&c, &bx, &path, 0.2, up, 0.0, &t));
    }

    /// The lead-out is at most 1 m: 1.25 m from the mouth's turn point is refused, not driven.
    #[test]
    fn a_lead_out_longer_than_its_limit_is_turn_blocked() {
        let c = costmap(&long_corridor(), &box_params());
        let to_mouth = plan_turning(
            &c,
            (2.475, 1.025),
            (0.45, 1.0),
            &box_opts(),
            &turns(0.0, std::f64::consts::PI),
        );
        assert_eq!(to_mouth, Err(PlanError::TurnBlocked));
        // 0.3 m further out the same plan leads out.
        assert!(
            plan_turning(
                &c,
                (2.775, 1.025),
                (0.45, 1.0),
                &box_opts(),
                &turns(0.0, std::f64::consts::PI)
            )
            .is_ok()
        );
    }

    /// A base already on a speck leads out only as the box rule allows: a post ahead may not
    /// come under the box on the lead. With the reference box the turn window alone keeps a lead
    /// short of any such post inside 1 m, so a small box (circumscribed 0.18 m) shows the rule.
    #[test]
    fn a_pressed_start_leads_out_only_by_the_box_rule() {
        let small = Footprint::Rect {
            x_min_m: -0.1,
            x_max_m: 0.15,
            y_min_m: -0.1,
            y_max_m: 0.1,
        };
        let mut g = room();
        for (x, y) in [(1.075, 1.075), (1.225, 0.975)] {
            let (ix, iy) = g.cell_of(x, y).unwrap();
            g.data[iy * 80 + ix] = OCC;
        }
        let c = costmap(
            &g,
            &CostParams {
                footprint: small,
                inflation_radius_m: 0.3,
                ..CostParams::default()
            },
        );
        let opts = PlanOpts {
            footprint: small,
            ..PlanOpts::default()
        };
        let start = (1.025, 1.025);
        assert!(
            small.first_hit(&c, start.0, start.1, 0.0).is_some(),
            "pressed"
        );
        match plan_turning(
            &c,
            start,
            (0.3, 1.025),
            &opts,
            &turns(0.0, std::f64::consts::PI),
        ) {
            Ok(p) => assert_eq!(first_blocked(&p, &c, &small), None, "{p:?}"),
            Err(e) => assert_eq!(e, PlanError::TurnBlocked),
        }
    }

    /// [`room`] with occupied cells at each `(x, y)`.
    fn room_with(cells: &[(f64, f64)]) -> Grid<i8> {
        let mut g = room();
        for &(x, y) in cells {
            let (ix, iy) = g.cell_of(x, y).unwrap();
            g.data[iy * 80 + ix] = OCC;
        }
        g
    }

    /// Facing a wall 0.525 m ahead (outside the corner circle, inside a lead-out's reach) with a
    /// cell behind to the right, inside the circle but off the arc of the turn left the goal
    /// needs: the turn is judged on that arc and planned
    /// at once, where the circle had no lead-out and refused it.
    #[test]
    fn a_start_whose_circle_is_blocked_turns_at_once_when_its_arc_is_clear() {
        let mut cells: Vec<(f64, f64)> =
            (0..20).map(|k| (1.525, 0.525 + 0.05 * k as f64)).collect();
        cells.push((0.825, 0.675));
        let c = costmap(&room_with(&cells), &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let start = (1.025, 1.025);
        assert!(
            bx.turn_hit(&c, start.0, start.1).is_some(),
            "the cell is in the circle"
        );
        let goal = (0.6, 1.6);
        let t = turns(0.0, std::f64::consts::FRAC_PI_2);
        let p = plan_turning(&c, start, goal, &box_opts(), &t).expect("turns on its arc");
        let h = (p[1].1 - start.1).atan2(p[1].0 - start.0);
        assert!(h > 1.0, "no lead-out: {p:?}");
        assert_eq!(first_blocked(&p, &c, &bx), None, "{p:?}");
        let pose = crate::Pose2 {
            x_m: start.0,
            y_m: start.1,
            theta_rad: 0.0,
        };
        drive_through_guard(&c, &p, pose, t.goal_yaw).expect("the guard admits the turn");
    }

    /// Arriving east on a long straight leg at a goal facing 60 deg left, one cell inside its
    /// corner circle (and the tolerance's). Behind and right of the goal, off the final turn's arc
    /// ([`ARRIVE_SLACK_RAD`] and `xy_tol_m` round it included), the goal is kept where asked and
    /// RPP turns there through the guard. Ahead and left, on the arc, it is never kept: it moves,
    /// is approached, or is refused, as on the circle.
    #[test]
    fn a_final_turn_whose_circle_is_blocked_is_kept_only_when_its_arc_is_clear() {
        let bx = crate::footprint::REFERENCE_BOX;
        let (start, goal) = ((0.525, 1.025), (2.525, 1.025));
        let t = turns(0.0, 60f64.to_radians());
        let pose = crate::Pose2 {
            x_m: start.0,
            y_m: start.1,
            theta_rad: 0.0,
        };
        for (cell, kept) in [((2.225, 0.675), true), ((2.725, 1.375), false)] {
            let c = costmap(&room_with(&[cell]), &box_params());
            assert!(bx.turn_hit(&c, goal.0, goal.1).is_some(), "{cell:?}");
            let arc = final_turn_hit(&c, &bx, &[start, goal], 0.0, &t);
            assert_eq!(arc, !kept, "{cell:?}");
            match plan_turning(&c, start, goal, &box_opts(), &t) {
                Ok(p) => {
                    assert_eq!(*p.last().unwrap() == goal, kept, "{p:?}");
                    let end = drive_through_guard(&c, &p, pose, t.goal_yaw).expect("arrives");
                    assert!(!kept || (end.x_m - goal.0).hypot(end.y_m - goal.1) < 0.1);
                }
                Err(e) => assert!(!kept && e == PlanError::TurnBlocked, "{e:?}"),
            }
        }
    }

    /// The same start with the cell on the turn's arc instead, ahead and left: refused facing
    /// the wall as on the circle, and with no wall led out ahead to where the turn is clear.
    #[test]
    fn a_start_whose_arc_is_blocked_leads_out_or_is_turn_blocked() {
        let mut cells: Vec<(f64, f64)> =
            (0..20).map(|k| (1.525, 0.525 + 0.05 * k as f64)).collect();
        cells.push((1.225, 1.375));
        let (start, goal) = ((1.025, 1.025), (0.6, 1.6));
        let t = turns(0.0, std::f64::consts::FRAC_PI_2);
        let c = costmap(&room_with(&cells), &box_params());
        assert_eq!(
            plan_turning(&c, start, goal, &box_opts(), &t),
            Err(PlanError::TurnBlocked)
        );
        let c = costmap(&room_with(&cells[20..]), &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let p = plan_turning(&c, start, goal, &box_opts(), &t).expect("a lead-out");
        assert!(p[1].0 > start.0 && (p[1].1 - start.1).abs() < 1e-9, "{p:?}");
        assert_eq!(first_blocked(&p, &c, &bx), None, "{p:?}");
        let pose = crate::Pose2 {
            x_m: start.0,
            y_m: start.1,
            theta_rad: 0.0,
        };
        drive_through_guard(&c, &p, pose, t.goal_yaw).expect("out and round");
    }

    /// A start whose first leg (20 deg, 0.1 m) is shorter than the carrot's distance: the
    /// carrot is on the next leg (80 deg), 61 deg off from rest and 68 at speed. A cell the box
    /// would reach only past 41 deg is outside the first leg's arc and inside the carrot's, and
    /// the opening turn is judged on the carrot's.
    #[test]
    fn the_opening_arc_reaches_the_carrots_bearing_past_the_first_leg() {
        let c = costmap(&room_with(&[(1.025, 1.425)]), &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let s = (1.025, 1.025);
        let t = turns(0.0, 0.0);
        let at = |from: (f64, f64), deg: f64, l: f64| {
            let (y, x) = deg.to_radians().sin_cos();
            (from.0 + l * x, from.1 + l * y)
        };
        let knee = at(s, 20.0, 0.1);
        let bent = [s, knee, at(knee, 80.0, 1.0)];
        assert!(start_turn_hit(&c, &bx, s, &bent, 0.0, 0.0, &t));
        assert!(!start_turn_hit(
            &c,
            &bx,
            s,
            &[s, at(s, 20.0, 1.0)],
            0.0,
            0.0,
            &t
        ));
    }

    /// The arc runs the guard's 3 deg past its end: a cell the box first reaches 1.5 deg past
    /// the turn's end blocks it, one 4 deg past does not.
    #[test]
    fn a_cell_inside_the_margin_past_the_arc_blocks_the_turn() {
        let c = costmap(&room_with(&[(1.025, 1.425)]), &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let s = (1.025, 1.025);
        let first = (0..1800)
            .map(|k| (k as f64 * 0.05).to_radians())
            .find(|&th| bx.first_hit(&c, s.0, s.1, th).is_some())
            .expect("the box reaches it turning left");
        let t = turns(0.0, 0.0);
        let to = |past_deg: f64| {
            let h = first - past_deg.to_radians();
            [s, (s.0 + h.cos(), s.1 + h.sin())]
        };
        assert!(start_turn_hit(&c, &bx, s, &to(1.5), 0.0, 0.0, &t));
        assert!(!start_turn_hit(&c, &bx, s, &to(4.0), 0.0, 0.0, &t));
    }

    /// A turn within the margin of half a revolution may go either way: judged on the circle,
    /// so a cell either side of the base blocks it.
    #[test]
    fn a_half_turn_is_judged_on_the_circle() {
        let bx = crate::footprint::REFERENCE_BOX;
        let s = (1.025, 1.025);
        let t = turns(0.0, 0.0);
        let back = [s, (0.025, 1.0)];
        for cell in [(1.025, 1.425), (1.025, 0.625)] {
            let c = costmap(&room_with(&[cell]), &box_params());
            assert!(start_turn_hit(&c, &bx, s, &back, 0.0, 0.0, &t), "{cell:?}");
        }
    }

    /// A start whose plan opens with a half turn back west, judged on the corner circle, which a
    /// row of cells 0.4 m to its right blocks the whole way along a lead-out (a cell ahead and
    /// left, 0.42 m out, is on any turn left's way there too). The row is off every turn to the
    /// left: the lead-out's own turn is judged on its arc onto the plan from its end, so the base
    /// leads out 0.65 m and turns there, where on the circle no lead-out was clear.
    #[test]
    fn a_lead_out_turns_where_its_arc_is_clear_though_its_circle_is_not() {
        let (w, h) = (80, 80);
        let mut g = Grid::new(0.0, 0.0, 0.05, w, h, -10i8);
        for k in 0..w {
            g.data[k] = OCC;
            g.data[(h - 1) * w + k] = OCC;
            g.data[k * w] = OCC;
            g.data[k * w + w - 1] = OCC;
        }
        let mut cells: Vec<(f64, f64)> = (0..41).map(|k| (1.3 + 0.05 * k as f64, 1.125)).collect();
        cells.push((1.475, 1.925));
        for (x, y) in cells {
            let (ix, iy) = g.cell_of(x, y).unwrap();
            g.data[iy * w + ix] = OCC;
        }
        let c = costmap(&g, &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let (start, goal) = ((1.525, 1.525), (0.475, 2.125));
        let t = turns(0.0, 150f64.to_radians());
        let p = plan_turning(&c, start, goal, &box_opts(), &t).expect("a lead-out");
        assert!(p[1].0 > start.0 && (p[1].1 - start.1).abs() < 1e-9, "{p:?}");
        let n = segment_samples(start, p[1], c.res);
        assert!(
            (0..=n).all(|k| {
                let f = k as f64 / n as f64;
                let q = (start.0 + f * (p[1].0 - start.0), start.1);
                bx.turn_hit(&c, q.0, q.1).is_some()
            }),
            "the circle is blocked all along: {p:?}"
        );
        assert_eq!(first_blocked(&p, &c, &bx), None, "{p:?}");
        let pose = crate::Pose2 {
            x_m: start.0,
            y_m: start.1,
            theta_rad: 0.0,
        };
        drive_through_guard(&c, &p, pose, t.goal_yaw).expect("out and round");
    }

    /// A path swapped while the base moves at 0.3 m/s puts the carrot 0.45 m out, not 0.3: on a
    /// first leg 0.35 m long, then 90 deg left, the carrot from rest and the first leg lie dead
    /// ahead and only the carrot at speed is off the nose (16 deg), past a cell the box reaches
    /// 6 deg into a turn left. The opening arc must hold that carrot.
    #[test]
    fn the_opening_arc_holds_the_carrot_at_speed() {
        let c = costmap(&room_with(&[(1.325, 1.375)]), &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let s = (1.025, 1.025);
        let t = turns(0.0, 0.0);
        assert!((t.track_lookahead_m - 0.45).abs() < 1e-9 && (t.lookahead_m - 0.3).abs() < 1e-9);
        let knee = (s.0 + 0.35, s.1);
        let path = [s, knee, (knee.0, knee.1 + 1.0)];
        assert!(bx.first_hit(&c, s.0, s.1, 0.0).is_none(), "off the nose");
        assert!(start_turn_hit(&c, &bx, s, &path, 0.0, 0.0, &t));
        // At 0.2 m/s the carrot at speed is the carrot from rest: no turn to judge.
        let slow = Turns::rpp(&FollowParams::default(), 0.2, 0.0, 0.0);
        assert!(!start_turn_hit(&c, &bx, s, &path, 0.0, 0.0, &slow));
    }

    /// A lead-out's end turning back 107 deg left, a cell behind and left of it that the turn on
    /// the line clears and the turn [`LEAD_SIDE_M`] into it does not, where MPPI hands it over.
    #[test]
    fn a_lead_out_turn_is_judged_off_its_line_into_the_turn() {
        let c = costmap(&room_with(&[(0.725, 1.425)]), &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let s = (1.025, 1.025);
        let t = turns(0.0, 0.0);
        let rest = [s, (0.725, 2.025)];
        assert!(bx.first_hit(&c, s.0, s.1, 0.0).is_none());
        let on_line = start_turn_hit(&c, &bx, s, &rest, 0.0, ARRIVE_SLACK_RAD, &t);
        assert!(!on_line && lead_turn_hit(&c, &bx, s, &rest, 0.0, &t));
    }

    /// Arriving east at a goal facing north, a cell ahead and left of it that the turn on the
    /// path and to either side of it clears: RPP's final turn starts anywhere within `xy_tol_m`,
    /// past the end too, and from there it does not.
    #[test]
    fn a_final_turn_is_judged_past_the_end_too() {
        let c = costmap(&room_with(&[(2.475, 1.275)]), &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let path = [(0.525, 1.025), (2.025, 1.025)];
        let up = std::f64::consts::FRAC_PI_2;
        let t = turns(0.0, up);
        assert!(bx.first_hit(&c, 2.025, 1.025, 0.0).is_none());
        assert!(!turn_clear_at_end(&c, &bx, &path, t.xy_tol_m, up, 0.0, &t));
    }
}
