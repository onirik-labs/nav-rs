//! A global planner on the cost grid: 8-connected A* with cost-weighted edges, the goal snapped to
//! the nearest cell the robot's centre may occupy, and a string-pull that never trades a cheap
//! cell for a costlier one. A box footprint is checked at each edge's heading wherever an
//! obstacle is within its circumscribed radius; [`first_blocked`] runs the same check, so a
//! path check never refuses a path its planner made.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::costmap::{
    CostParams, INSCRIBED, LETHAL, MAX_NON_INSCRIBED, centre_blocked, costmap, nearest_lethal_m,
};
use crate::follow::FollowParams;
use crate::footprint::{Footprint, Pressed};
use crate::guard::{TRIM_MARGIN_RAD, arc_hit};
use crate::wrap;
use crate::zones::{ZoneLayer, covers_marked_centre};
use crate::{Grid, Pose2};

/// Why there is no plan. The discriminants are stable wire codes: never renumber.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PlanError {
    StartOffGrid = 1,
    GoalOffGrid = 2,
    /// The start cell is an obstacle (an inscribed start is allowed: the robot has to leave it).
    StartInLethal = 3,
    /// No cell within `goal_tolerance_m` of the goal is clear for the footprint.
    GoalInLethal = 4,
    NoPath = 5,
    /// A turn in place the plan needs (RPP aligning at the start, or onto the goal's heading) has
    /// an occupied cell in the box's corner circle, and no lead-out, goal nearby or straight
    /// approach onto the goal's heading avoids it.
    TurnBlocked = 6,
    /// The footprint at the goal (on its heading) touches a keep-out zone inflated by its margin:
    /// refused, never snapped out ([`plan_with_zones`]).
    GoalInKeepout = 7,
    /// The footprint at the start touches a keep-out zone inflated by its margin.
    StartInKeepout = 8,
    /// No path with the keep-out zones, but one without them: the zones block the way.
    RouteBlockedByKeepout = 9,
}

impl PlanError {
    pub fn from_code(c: u8) -> Option<Self> {
        Some(match c {
            1 => Self::StartOffGrid,
            2 => Self::GoalOffGrid,
            3 => Self::StartInLethal,
            4 => Self::GoalInLethal,
            5 => Self::NoPath,
            6 => Self::TurnBlocked,
            7 => Self::GoalInKeepout,
            8 => Self::StartInKeepout,
            9 => Self::RouteBlockedByKeepout,
            _ => return None,
        })
    }

    /// A keep-out zone, not an obstacle, refused the plan.
    pub fn is_keepout(self) -> bool {
        matches!(
            self,
            Self::GoalInKeepout | Self::StartInKeepout | Self::RouteBlockedByKeepout
        )
    }

    /// Whether clearing the costmap round the base and planning again may help (Nav2's
    /// clear-then-retry): a speckle on the start, the goal or the way. Never a keep-out: a zone
    /// is not a speckle, and no clearing may lift it.
    pub fn is_recoverable(self) -> bool {
        match self {
            Self::StartInLethal | Self::GoalInLethal | Self::NoPath => true,
            Self::StartOffGrid
            | Self::GoalOffGrid
            | Self::TurnBlocked
            | Self::GoalInKeepout
            | Self::StartInKeepout
            | Self::RouteBlockedByKeepout => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct PlanOpts {
    /// How far the goal may move to the nearest clear cell.
    pub goal_tolerance_m: f64,
    /// Edge multiplier at cost 252: an edge costs `len * (1 + cost_weight * cost / 252)`.
    pub cost_weight: f64,
    /// Expansions before giving up (NoPath). 400x400 is 160k cells.
    pub max_expansions: usize,
    /// The outline checked along every edge; a circle needs no check past the cost grid's own.
    pub footprint: Footprint,
}

impl Default for PlanOpts {
    fn default() -> Self {
        Self {
            goal_tolerance_m: 0.25,
            cost_weight: 3.0,
            max_expansions: 400_000,
            footprint: Footprint::default(),
        }
    }
}

fn clear(c: u8) -> bool {
    c < INSCRIBED
}

/// Past any footprint radius: where an inscribed cell's obstacle is looked for.
const ESCAPE_REACH_M: f64 = 1.0;

/// The eight A* steps, in the order the headings below are numbered.
const STEPS: [(isize, isize); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

/// Every cell whose centre is within `r` of an occupied ([`LETHAL`]) cell's: the only cells where
/// a box footprint can touch something.
pub(crate) fn near_occupied(cost: &Grid<u8>, r: f64) -> Vec<bool> {
    let (w, h) = (cost.width as isize, cost.height as isize);
    let n = (r / cost.res).ceil() as isize;
    let r2 = (r / cost.res) * (r / cost.res) + 1e-9;
    let disc: Vec<(isize, isize)> = (-n..=n)
        .flat_map(|dy| (-n..=n).map(move |dx| (dx, dy)))
        .filter(|&(dx, dy)| ((dx * dx + dy * dy) as f64) <= r2)
        .collect();
    let mut near = vec![false; cost.data.len()];
    let lethal = |x: isize, y: isize| {
        x < 0 || y < 0 || x >= w || y >= h || cost.data[(y * w + x) as usize] == LETHAL
    };
    for y in 0..h {
        for x in 0..w {
            if cost.data[(y * w + x) as usize] != LETHAL {
                continue;
            }
            near[(y * w + x) as usize] = true;
            // An inner cell (4-neighbours all lethal or off the grid) stamps nothing new: a free
            // cell's nearest lethal one has a free 4-neighbour, since a step toward the free cell
            // along its larger offset is nearer. A wall's interior was most of a crop's
            // preparation.
            if lethal(x - 1, y) && lethal(x + 1, y) && lethal(x, y - 1) && lethal(x, y + 1) {
                continue;
            }
            for &(dx, dy) in &disc {
                let (nx, ny) = (x + dx, y + dy);
                if nx >= 0 && ny >= 0 && nx < w && ny < h {
                    near[(ny * w + nx) as usize] = true;
                }
            }
        }
    }
    near
}

/// The footprint check one search shares: an outline at one of the eight headings, per cell,
/// computed once. `None` for a circle, which the cost grid already checks.
struct BoxCheck<'a> {
    cost: &'a Grid<u8>,
    fp: Footprint,
    near: Vec<bool>,
    /// Per cell, bit `d` set: heading `d` computed; `hit` bit `d`: that outline hits.
    done: Vec<u8>,
    hit: Vec<u8>,
}

impl<'a> BoxCheck<'a> {
    fn new(cost: &'a Grid<u8>, fp: Footprint) -> Option<Self> {
        (!fp.is_circle()).then(|| Self {
            cost,
            fp,
            near: near_occupied(cost, fp.circumscribed_m()),
            done: vec![0; cost.data.len()],
            hit: vec![0; cost.data.len()],
        })
    }

    /// Whether the outline at cell `k`'s centre, heading `STEPS[d]`, covers an occupied cell.
    fn hits(&mut self, k: usize, d: usize) -> bool {
        if !self.near[k] {
            return false;
        }
        let b = 1u8 << d;
        if self.done[k] & b == 0 {
            let w = self.cost.width;
            let (x, y) = self.cost.center(k % w, k / w);
            let (dx, dy) = STEPS[d];
            let theta = (dy as f64).atan2(dx as f64);
            if self.fp.first_hit(self.cost, x, y, theta).is_some() {
                self.hit[k] |= b;
            }
            self.done[k] |= b;
        }
        self.hit[k] & b != 0
    }
}

/// Whether every sample of `a -> b` keeps the outline, at `theta`, off occupied cells except as
/// `pressed` allows ([`Footprint::keeps_off`]): how a base already on something may leave it, or
/// slide along a wall at its side. Always true for a circle (its centre rule is the cost grid's).
fn escape_ok(
    cost: &Grid<u8>,
    fp: &Footprint,
    pressed: &Pressed,
    a: (f64, f64),
    b: (f64, f64),
    theta: f64,
) -> bool {
    if fp.is_circle() {
        return true;
    }
    let n = segment_samples(a, b, cost.res);
    (0..=n).all(|k| {
        let t = k as f64 / n as f64;
        let (x, y) = (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
        fp.keeps_off(pressed, cost, x, y, theta)
    })
}

/// Whether the outline at `(x, y, theta)` covers an occupied cell; never for a circle.
fn box_hits(cost: &Grid<u8>, fp: &Footprint, x: f64, y: f64, theta: f64) -> bool {
    !fp.is_circle() && fp.first_hit(cost, x, y, theta).is_some()
}

/// The nearest clear cell to `(gx, gy)` within `tol` metres, by distance to the goal POINT.
fn snap_goal(cost: &Grid<u8>, gx: f64, gy: f64, tol: f64) -> Option<(usize, usize)> {
    let fits = |x: usize, y: usize| clear(cost.at(x, y));
    let (cx, cy) = cost.cell_of(gx, gy)?;
    if fits(cx, cy) {
        return Some((cx, cy));
    }
    let r = (tol / cost.res).ceil() as isize;
    let mut best: Option<(f64, usize, usize)> = None;
    for dy in -r..=r {
        for dx in -r..=r {
            let (x, y) = (cx as isize + dx, cy as isize + dy);
            if x < 0 || y < 0 || x >= cost.width as isize || y >= cost.height as isize {
                continue;
            }
            let (x, y) = (x as usize, y as usize);
            let (px, py) = cost.center(x, y);
            let d = (px - gx).hypot(py - gy);
            if d > tol || !fits(x, y) {
                continue;
            }
            if d <= tol && best.is_none_or(|(bd, ..)| d < bd) {
                best = Some((d, x, y));
            }
        }
    }
    best.map(|(_, x, y)| (x, y))
}

/// A* from cell `si` to the first popped cell `is_goal` accepts, its heuristic toward `target`:
/// that cell and the parent links back to `si`.
fn search(
    cost: &Grid<u8>,
    start: (f64, f64),
    si: usize,
    target: (usize, usize),
    is_goal: &dyn Fn(usize) -> bool,
    opts: &PlanOpts,
    boxes: &mut Option<BoxCheck>,
) -> Result<(usize, Vec<usize>), PlanError> {
    let (gx, gy) = target;
    let w = cost.width;
    let n = w * cost.height;
    let mut g = vec![f64::INFINITY; n];
    let mut parent = vec![usize::MAX; n];
    let mut closed = vec![false; n];
    let res = cost.res;
    // Octile distance at the cheapest edge multiplier (1): admissible.
    let h = |i: usize| -> f64 {
        let (x, y) = ((i % w) as f64, (i / w) as f64);
        let (dx, dy) = ((x - gx as f64).abs(), (y - gy as f64).abs());
        res * (dx.max(dy) + (std::f64::consts::SQRT_2 - 1.0) * dx.min(dy))
    };
    // Non-negative f64s order like their bits; the index breaks ties deterministically.
    let mut open = BinaryHeap::new();
    g[si] = 0.0;
    open.push(Reverse((h(si).to_bits(), si)));
    let mut expansions = 0usize;
    // Each escaping cell's distance to the nearest obstacle, computed when first needed.
    let mut away: HashMap<usize, f64> = HashMap::new();
    let mut clearance = |k: usize| -> f64 {
        *away.entry(k).or_insert_with(|| {
            let (px, py) = cost.center(k % w, k / w);
            nearest_lethal_m(cost, px, py, ESCAPE_REACH_M)
        })
    };
    // Cells reached while the outline still overlaps what the start is pressed against, and the
    // first cell of their chain: the cells under the box at the EXACT start, facing that cell,
    // are the only ones it may stay on, no deeper (`escape_ok`, as `first_blocked` judges it).
    let mut boxed = vec![false; n];
    let mut root = vec![usize::MAX; n];
    let mut pressed: HashMap<usize, Pressed> = HashMap::new();
    let heading_from_start = |j: usize| {
        let (x, y) = cost.center(j % w, j / w);
        (y - start.1).atan2(x - start.0)
    };
    while let Some(Reverse((_, i))) = open.pop() {
        if closed[i] {
            continue;
        }
        if is_goal(i) {
            return Ok((i, parent));
        }
        closed[i] = true;
        expansions += 1;
        if expansions > opts.max_expansions {
            return Err(PlanError::NoPath);
        }
        let (x, y) = ((i % w) as isize, (i / w) as isize);
        for (d, (dx, dy)) in STEPS.into_iter().enumerate() {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= cost.height as isize {
                continue;
            }
            let j = ny as usize * w + nx as usize;
            let c = cost.data[j];
            if closed[j] {
                continue;
            }
            // Only the start can be inscribed, and from there only a cell no closer to the
            // obstacle it is pressed against may follow, until a clear one: the robot has to
            // leave, and must not leave through a gap too narrow for it.
            let escaping = !clear(cost.data[i]);
            let ok = |k: usize| {
                if escaping {
                    !centre_blocked(cost.data[k])
                } else {
                    clear(cost.data[k])
                }
            };
            if !ok(j) || (escaping && !clear(c) && clearance(j) < clearance(i)) {
                continue;
            }
            // No corner cutting: a diagonal needs both orthogonal cells passable.
            if dx != 0
                && dy != 0
                && (!ok(y as usize * w + nx as usize) || !ok(ny as usize * w + x as usize))
            {
                continue;
            }
            // The outline at this edge's heading, at both ends: the robot leaves `i` facing it.
            // Out of the start the edge is the path's first segment, from the exact start.
            let mut j_boxed = false;
            if let Some(b) = boxes.as_mut() {
                let (from, theta) = if i == si {
                    (start, heading_from_start(j))
                } else {
                    (cost.center(i % w, i / w), (dy as f64).atan2(dx as f64))
                };
                let at_start = i == si
                    && !pressed
                        .entry(j)
                        .or_insert_with(|| b.fp.pressed(cost, start.0, start.1, theta))
                        .is_empty();
                let hit = if i == si {
                    at_start || box_hits(cost, &b.fp, from.0, from.1, theta) || b.hits(j, d)
                } else {
                    (!boxed[i] && b.hits(i, d)) || b.hits(j, d)
                };
                if hit {
                    let r = if i == si { j } else { root[i] };
                    let may = (escaping || boxed[i] || at_start)
                        && clearance(j) >= clearance(i)
                        && pressed.get(&r).is_some_and(|set| {
                            escape_ok(cost, &b.fp, set, from, cost.center(j % w, j / w), theta)
                        });
                    if !may {
                        continue;
                    }
                    j_boxed = true;
                    root[j] = r;
                }
            }
            let len = if dx != 0 && dy != 0 {
                std::f64::consts::SQRT_2
            } else {
                1.0
            };
            let step =
                res * len * (1.0 + opts.cost_weight * f64::from(c) / f64::from(MAX_NON_INSCRIBED));
            let ng = g[i] + step;
            if ng < g[j] {
                g[j] = ng;
                parent[j] = i;
                boxed[j] = j_boxed;
                if !j_boxed {
                    root[j] = usize::MAX;
                }
                open.push(Reverse(((ng + h(j)).to_bits(), j)));
            }
        }
    }
    Err(PlanError::NoPath)
}

/// A* from `start` to `goal` (metres, `cost`'s frame). The path runs from the exact start through
/// cell centres to the goal (or the snapped cell's centre). Not simplified: see [`simplify`].
pub fn plan(
    cost: &Grid<u8>,
    start: (f64, f64),
    goal: (f64, f64),
    opts: &PlanOpts,
) -> Result<Vec<(f64, f64)>, PlanError> {
    let (sx, sy) = cost
        .cell_of(start.0, start.1)
        .ok_or(PlanError::StartOffGrid)?;
    cost.cell_of(goal.0, goal.1).ok_or(PlanError::GoalOffGrid)?;
    if centre_blocked(cost.at(sx, sy)) {
        return Err(PlanError::StartInLethal);
    }
    let mut boxes = BoxCheck::new(cost, opts.footprint);
    let (gx, gy) =
        snap_goal(cost, goal.0, goal.1, opts.goal_tolerance_m).ok_or(PlanError::GoalInLethal)?;
    let goal_cell = cost.cell_of(goal.0, goal.1).unwrap_or((usize::MAX, 0));
    let w = cost.width;
    let (si, gi) = (sy * w + sx, gy * w + gx);
    let tol = opts.goal_tolerance_m;
    let mut found = search(cost, start, si, (gx, gy), &|i| i == gi, opts, &mut boxes);
    if found == Err(PlanError::NoPath) && boxes.is_some() {
        // The snap judges the centre only, and the box may fit that cell at no heading anything
        // can arrive at (NoPath with a fitting cell 0.1 m away): end at the first cell within
        // the tolerance that A* reaches with the box clear instead.
        let near = |i: usize| {
            let (px, py) = cost.center(i % w, i / w);
            clear(cost.data[i]) && (px - goal.0).hypot(py - goal.1) <= tol
        };
        found = search(cost, start, si, (gx, gy), &near, opts, &mut boxes);
    }
    let (gi, parent) = found?;
    let snapped = (gi % w, gi / w) != goal_cell;
    let mut cells = vec![gi];
    while let Some(&last) = cells.last() {
        if last == si {
            break;
        }
        cells.push(parent[last]);
    }
    cells.reverse();
    let mut path: Vec<(f64, f64)> = cells.iter().map(|&i| cost.center(i % w, i / w)).collect();
    path[0] = start;
    if !snapped {
        let last = path.len() - 1;
        let from = path[last.saturating_sub(1)];
        // A* checked the cell's centre; the exact goal is up to half a cell off it, and a tail the
        // path check would refuse is worse than stopping on the centre.
        if segment_box_clear(cost, &opts.footprint, from, goal) {
            if last > 0 {
                path[last] = goal;
            } else {
                path.push(goal);
            }
        }
    }
    Ok(path)
}

/// The longest straight lead-out [`plan_turning`] tries ahead of a start that may not turn: about
/// a body length and a half, so the lead-out stays near the start.
const LEAD_MAX_M: f64 = 1.0;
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
    crate::footprint::occupied_within(cost, q.0, q.1, fp.circumscribed_m() + t.xy_tol_m).is_some()
}

/// Whether arriving along `path` needs a turn in place onto `goal_yaw`: its last leg is off the
/// heading, or on it but shorter than [`APPROACH_MIN_CARROTS`] carrots at speed after a turn, so
/// RPP, cutting that turn, arrives off the heading.
fn ends_with_turn(path: &[(f64, f64)], arrive_yaw: f64, t: &Turns) -> bool {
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
    let path = simplify(&plan(cost, start, goal, opts)?, cost, fp);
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
        .map(|p| simplify(&p, cost, fp))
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
            let mut p = simplify(&plan(cost, start, a, exact).ok()?, cost, fp);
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

/// [`plan`] then [`simplify`] for a base that turns in place as RPP does (`t`): a box may turn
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
    let fp = opts.footprint;
    if fp.is_circle() {
        return plan(cost, start, goal, opts).map(|p| simplify(&p, cost, &fp));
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

/// [`plan_turning`] on `logits` costed with `params`, kept out of `zones`' polygons inflated by
/// their margin, with the failures a zone causes told apart.
///
/// `logits` must be denoised already (a zone painted before the speck filter can be filtered out)
/// and must NOT already carry the zones: this paints them itself, and tells a zone's failure from
/// an obstacle's by solving again on `logits` as given. Pre-painted logits make that second solve
/// see the zones as obstacles, so a zone's failure reads as an obstacle's (a recoverable
/// [`PlanError::NoPath`] for a [`PlanError::RouteBlockedByKeepout`]). A caller that builds its own
/// costmap paints with [`ZoneLayer::paint`] and repaints ([`crate::zones::repaint`]) after any
/// step that writes free cells (a recovery clear, `mask_box`).
///
/// - The footprint at the goal, on `t.goal_yaw`, touches the inflated zones (any cell of the
///   mask, or within the margin of a polygon, [`ZoneLayer::touches`]):
///   [`PlanError::GoalInKeepout`], checked before the goal could be snapped, so a goal inside a
///   zone is refused, never moved out.
/// - The footprint at the start, on `t.start_yaw`, touches a BARE zone (margin 0):
///   [`PlanError::StartInKeepout`]. A start in the margin only plans out of it by the planner's
///   escape ([`Footprint::keeps_off`]: what is under the outline goes no deeper, nothing new comes
///   under it). When the CENTRE stands on a margin cell, the margin cells under the outline are
///   lifted for this solve so the centre can leave; the margin cells round them still stop any
///   motion deeper or sideways. Every plan from a start in the margin is checked never to come back
///   onto the margin once it has left it. Such a plan starts on a cell lethal in the fully
///   painted grid, so [`first_blocked`] on that grid refuses it at its first sample, as it
///   refuses any start on an obstacle; a box with only its outline in the margin is not affected.
/// - Every plan is checked against the bare zones: the outline at each segment's heading (the
///   first segment at `t.start_yaw` too), at quarter-cell samples, never touches one; one that
///   does is [`PlanError::RouteBlockedByKeepout`].
/// - [`PlanError::NoPath`] or [`PlanError::TurnBlocked`] with the zones, but a plan without them:
///   [`PlanError::RouteBlockedByKeepout`]. Only those failures pay for the second solve. A NoPath
///   from the expansion budget ([`PlanOpts::max_expansions`]: the zones' detour searched more
///   cells than it allows) is attributed the same way, and so becomes fatal where NoPath would
///   have been cleared and retried.
/// - [`PlanError::GoalInLethal`] where the goal's cell is clear without the zones and inscribed
///   or lethal with them: [`PlanError::GoalInKeepout`].
///
/// Every other result is [`plan_turning`]'s on the logits with the zones painted: an obstacle's
/// error stays an obstacle's even where a zone's inflation shares the blame. Off the grid is
/// checked first, as [`plan`] does. `None`, or a layer with no polygons, is [`plan_turning`] on
/// `costmap(logits, params)`.
pub fn plan_with_zones(
    logits: &Grid<i8>,
    params: &CostParams,
    start: (f64, f64),
    goal: (f64, f64),
    opts: &PlanOpts,
    t: &Turns,
    zones: Option<&ZoneLayer>,
) -> Result<Vec<(f64, f64)>, PlanError> {
    let Some(zones) = zones.filter(|z| !z.is_empty()) else {
        return plan_turning(&costmap(logits, params), start, goal, opts, t);
    };
    let (sx, sy) = logits
        .cell_of(start.0, start.1)
        .ok_or(PlanError::StartOffGrid)?;
    let (gx, gy) = logits
        .cell_of(goal.0, goal.1)
        .ok_or(PlanError::GoalOffGrid)?;
    let mut painted = logits.clone();
    let mask = zones.paint(&mut painted);
    let bare = zones.bare();
    let bare_mask = bare.rasterise(logits);
    let fp = opts.footprint;
    if zones.touches(&mask, &fp, goal.0, goal.1, t.goal_yaw) {
        return Err(PlanError::GoalInKeepout);
    }
    if bare.touches(&bare_mask, &fp, start.0, start.1, t.start_yaw) {
        return Err(PlanError::StartInKeepout);
    }
    let in_margin = zones.touches(&mask, &fp, start.0, start.1, t.start_yaw);
    if in_margin && mask.at(sx, sy) && !bare_mask.at(sx, sy) {
        // The centre on a margin cell: lift the margin cells under the outline (centre rule),
        // back to what the logits say there.
        let (s, c) = t.start_yaw.sin_cos();
        for (k, l) in painted.data.iter_mut().enumerate() {
            if !mask.data[k] || bare_mask.data[k] {
                continue;
            }
            let (px, py) = mask.center(k % mask.width, k / mask.width);
            let (dx, dy) = (px - start.0, py - start.1);
            if fp.contains_local(c * dx + s * dy, -s * dx + c * dy) {
                *l = logits.data[k];
            }
        }
    }
    let cost = costmap(&painted, params);
    let without = || plan_turning(&costmap(logits, params), start, goal, opts, t);
    match plan_turning(&cost, start, goal, opts, t) {
        Ok(p) => {
            if enters_bare(&p, &bare, &bare_mask, &fp, t.start_yaw, cost.res)
                || (in_margin && returns_to_margin(&p, &mask, &fp, t.start_yaw, cost.res))
            {
                Err(PlanError::RouteBlockedByKeepout)
            } else {
                Ok(p)
            }
        }
        Err(PlanError::NoPath | PlanError::TurnBlocked) if without().is_ok() => {
            Err(PlanError::RouteBlockedByKeepout)
        }
        Err(PlanError::GoalInLethal)
            if clear(costmap(logits, params).at(gx, gy)) && !clear(cost.at(gx, gy)) =>
        {
            Err(PlanError::GoalInKeepout)
        }
        r => r,
    }
}

/// Whether the outline along `path` touches a bare zone: at quarter-cell samples of each
/// segment, on its heading, and on `start_yaw` along the first (the base has not turned yet).
fn enters_bare(
    path: &[(f64, f64)],
    bare: &ZoneLayer,
    mask: &Grid<bool>,
    fp: &Footprint,
    start_yaw: f64,
    res: f64,
) -> bool {
    path.windows(2).enumerate().any(|(i, w)| {
        let (a, b) = (w[0], w[1]);
        let theta = (b.1 - a.1).atan2(b.0 - a.0);
        let n = segment_samples(a, b, res);
        (0..=n).any(|k| {
            let f = k as f64 / n as f64;
            let (x, y) = (a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1));
            bare.touches(mask, fp, x, y, theta)
                || (i == 0 && bare.touches(mask, fp, x, y, start_yaw))
        })
    })
}

/// Whether `path`, from a start in the margin, comes back onto a cell of `mask` (the outline at
/// each segment's heading covering a marked centre, the planner's rule) after the first sample
/// where it covers none, on the first segment at `start_yaw` too (the base has not turned yet).
fn returns_to_margin(
    path: &[(f64, f64)],
    mask: &Grid<bool>,
    fp: &Footprint,
    start_yaw: f64,
    res: f64,
) -> bool {
    let mut left = false;
    for (i, w) in path.windows(2).enumerate() {
        let (a, b) = (w[0], w[1]);
        let theta = (b.1 - a.1).atan2(b.0 - a.0);
        let n = segment_samples(a, b, res);
        for k in 0..=n {
            let f = k as f64 / n as f64;
            let (x, y) = (a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1));
            let on = covers_marked_centre(mask, fp, x, y, theta);
            if left && on {
                return true;
            }
            left |= !on && (i > 0 || !covers_marked_centre(mask, fp, x, y, start_yaw));
        }
    }
    false
}

/// Quarter-cell steps along a straight segment, at least one.
fn segment_samples(a: (f64, f64), b: (f64, f64), res: f64) -> usize {
    let len = (b.0 - a.0).hypot(b.1 - a.1);
    ((len / (res * 0.25)).ceil() as usize).max(1)
}

/// The cells a straight segment crosses, sampled at a quarter cell.
fn segment_cells(
    cost: &Grid<u8>,
    a: (f64, f64),
    b: (f64, f64),
) -> impl Iterator<Item = Option<u8>> + '_ {
    let n = segment_samples(a, b, cost.res);
    (0..=n).map(move |k| {
        let t = k as f64 / n as f64;
        cost.at_xy(a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
    })
}

/// Whether `path` keeps the footprint off obstacles in `cost`, judged from its first clear
/// vertex: a robot inside the inscribed ring, or whose outline overlaps an obstacle, starts on
/// an escaping path (see [`plan`]), which only has to keep its centre off obstacles until then.
/// Off the grid counts as clear: a crop only judges what it covers.
pub fn plan_valid(path: &[(f64, f64)], cost: &Grid<u8>, fp: &Footprint) -> bool {
    first_blocked(path, cost, fp).is_none()
}

/// The heading of segment `i` of `path`, or of the last one for the final vertex.
fn heading_at(path: &[(f64, f64)], i: usize) -> f64 {
    let i = i.min(path.len().saturating_sub(2));
    let (a, b) = (path[i], path[i + 1]);
    (b.1 - a.1).atan2(b.0 - a.0)
}

/// Where [`plan_valid`] first finds `path` blocked: the first quarter-cell sample on an obstacle
/// (before the first clear vertex) or, after it, on an inscribed cell or with the outline at the
/// segment's heading on an occupied one; `None` for a valid path.
pub fn first_blocked(path: &[(f64, f64)], cost: &Grid<u8>, fp: &Footprint) -> Option<(f64, f64)> {
    if path.len() < 2 {
        return None;
    }
    let first_clear = path
        .iter()
        .enumerate()
        .position(|(i, p)| {
            cost.at_xy(p.0, p.1).is_none_or(clear)
                && !box_hits(cost, fp, p.0, p.1, heading_at(path, i))
        })
        .unwrap_or(path.len() - 1);
    // What the base is on at the start, facing its first segment: the lead may stay on those
    // cells, no deeper, and slide along a wall in contact (`plan`'s escape, sample for sample).
    let pressed = if fp.is_circle() {
        Pressed::default()
    } else {
        fp.pressed(cost, path[0].0, path[0].1, heading_at(path, 0))
    };
    path.windows(2).enumerate().find_map(|(i, w)| {
        let (a, b) = (w[0], w[1]);
        let theta = (b.1 - a.1).atan2(b.0 - a.0);
        let ok = |p: (f64, f64), c: u8| {
            if i < first_clear {
                !centre_blocked(c) && escape_ok(cost, fp, &pressed, p, p, theta)
            } else {
                clear(c) && !box_hits(cost, fp, p.0, p.1, theta)
            }
        };
        let n = segment_samples(a, b, cost.res);
        (0..=n).find_map(|k| {
            let t = k as f64 / n as f64;
            let p = (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
            cost.at_xy(p.0, p.1).is_some_and(|c| !ok(p, c)).then_some(p)
        })
    })
}

/// String-pull: replace runs of points with straight segments that stay clear AND never cross a
/// cell costlier than the run they replace, so the shortcut does not hug what A* stayed off. A
/// box outline must clear every sample of a shortcut at its own heading.
pub fn simplify(path: &[(f64, f64)], cost: &Grid<u8>, fp: &Footprint) -> Vec<(f64, f64)> {
    if path.len() <= 2 {
        return path.to_vec();
    }
    let cell_cost = |p: (f64, f64)| cost.at_xy(p.0, p.1).unwrap_or(0);
    let mut out = vec![path[0]];
    let mut i = 0;
    while i < path.len() - 1 {
        let mut best = i + 1;
        let mut run_max = cell_cost(path[i]).max(cell_cost(path[i + 1]));
        for j in i + 2..path.len() {
            run_max = run_max.max(cell_cost(path[j]));
            let ok = segment_cells(cost, path[i], path[j])
                .flatten()
                .all(|c| clear(c) && c <= run_max)
                && segment_box_clear(cost, fp, path[i], path[j]);
            if !ok {
                break;
            }
            best = j;
        }
        out.push(path[best]);
        i = best;
    }
    out
}

/// Whether the outline clears every quarter-cell sample of `a -> b` at the segment's heading.
fn segment_box_clear(cost: &Grid<u8>, fp: &Footprint, a: (f64, f64), b: (f64, f64)) -> bool {
    if fp.is_circle() {
        return true;
    }
    let theta = (b.1 - a.1).atan2(b.0 - a.0);
    let n = segment_samples(a, b, cost.res);
    (0..=n).all(|k| {
        let t = k as f64 / n as f64;
        !box_hits(
            cost,
            fp,
            a.0 + t * (b.0 - a.0),
            a.1 + t * (b.1 - a.1),
            theta,
        )
    })
}

/// Total length of a polyline, metres.
pub fn path_length(path: &[(f64, f64)]) -> f64 {
    path.windows(2)
        .map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1))
        .sum()
}

/// A global planner: a path for the base from `start` to `goal` on a map.
///
/// The seam for a planner of your own. The built-in ones wrap this module's A* entry points and
/// add nothing to them: [`AStar`] is [`plan`], [`TurningAStar`] is [`plan_turning`], both on a
/// cost grid, and [`ZonedAStar`] is [`plan_with_zones`] on the logits (`Planner<Grid<i8>>`).
/// Whatever a planner returns can be checked the way the built-in plans are: [`plan_valid`],
/// [`first_blocked`].
///
/// The path is in the map's frame, from the start to the goal (or where the planner moved the
/// goal within its tolerance). Headings matter only to a planner that models turns.
pub trait Planner<Map: ?Sized = Grid<u8>> {
    fn plan(&mut self, map: &Map, start: Pose2, goal: Pose2) -> Result<Vec<(f64, f64)>, PlanError>;
}

/// [`plan`] as a [`Planner`]: A* through cell centres, not simplified, headings ignored.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AStar {
    pub opts: PlanOpts,
}

impl Planner for AStar {
    fn plan(
        &mut self,
        cost: &Grid<u8>,
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, PlanError> {
        plan(
            cost,
            (start.x_m, start.y_m),
            (goal.x_m, goal.y_m),
            &self.opts,
        )
    }
}

/// [`plan_turning`] as a [`Planner`]: simplified, for a base that turns in place as the
/// follower with `follow` does at up to `v_max` ([`Turns::rpp`] from the two headings).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurningAStar {
    pub opts: PlanOpts,
    pub follow: FollowParams,
    /// The base's top speed, m/s: it sets the follower's lookahead at speed.
    pub v_max: f64,
}

impl TurningAStar {
    fn turns(&self, start: Pose2, goal: Pose2) -> Turns {
        Turns::rpp(&self.follow, self.v_max, start.theta_rad, goal.theta_rad)
    }
}

impl Planner for TurningAStar {
    fn plan(
        &mut self,
        cost: &Grid<u8>,
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, PlanError> {
        plan_turning(
            cost,
            (start.x_m, start.y_m),
            (goal.x_m, goal.y_m),
            &self.opts,
            &self.turns(start, goal),
        )
    }
}

/// [`plan_with_zones`] as a [`Planner`] on the logits: the costmap is built from them with
/// `cost`, the keep-out `zones` painted in first, and a zone's refusals are told from an
/// obstacle's.
#[derive(Clone, Debug, PartialEq)]
pub struct ZonedAStar {
    pub turning: TurningAStar,
    pub cost: CostParams,
    pub zones: Option<ZoneLayer>,
}

impl Planner<Grid<i8>> for ZonedAStar {
    fn plan(
        &mut self,
        logits: &Grid<i8>,
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, PlanError> {
        plan_with_zones(
            logits,
            &self.cost,
            (start.x_m, start.y_m),
            (goal.x_m, goal.y_m),
            &self.turning.opts,
            &self.turning.turns(start, goal),
            self.zones.as_ref(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::costmap::{CostParams, costmap, nearest_lethal_m};
    use crate::test_support::{OCC, floor};

    /// Stamping only the cells on an obstacle's edge marks what stamping every occupied one does:
    /// blocks, a wall on the border, specks, at radii from under a cell to many.
    #[test]
    fn near_occupied_stamps_from_edges_as_from_every_cell() {
        let mut g = Grid::new(0.0, 0.0, 0.05, 40, 30, 0u8);
        let mut z = 12345u64;
        for i in 0..g.data.len() {
            let (x, y) = (i % 40, i / 40);
            z = z
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let block = (8..20).contains(&x) && (5..17).contains(&y);
            if block || x == 39 || y == 0 && x < 15 || z >> 60 == 0 {
                g.data[i] = LETHAL;
            }
        }
        for r in [0.02, 0.05, 0.12, 0.3, 0.5] {
            let n = (r / g.res).ceil() as isize;
            let r2 = (r / g.res) * (r / g.res) + 1e-9;
            let brute: Vec<bool> = (0..g.data.len())
                .map(|i| {
                    let (x, y) = ((i % 40) as isize, (i / 40) as isize);
                    (-n..=n).any(|dy| {
                        (-n..=n).any(|dx| {
                            let (u, v) = (x + dx, y + dy);
                            ((dx * dx + dy * dy) as f64) <= r2
                                && (0..40).contains(&u)
                                && (0..30).contains(&v)
                                && g.data[(v * 40 + u) as usize] == LETHAL
                        })
                    })
                })
                .collect();
            assert_eq!(near_occupied(&g, r), brute, "r {r}");
        }
    }
    /// A circle footprint, for the tests that do not exercise the outline check.
    const FP: Footprint = Footprint::Circle { radius_m: 0.20 };

    /// A 4 m x 2 m room at 0.05 m with walls all round.
    fn room() -> Grid<i8> {
        let (w, h) = (80, 40);
        let mut g = Grid::new(0.0, 0.0, 0.05, w, h, -10i8);
        for x in 0..w {
            g.data[x] = OCC;
            g.data[(h - 1) * w + x] = OCC;
        }
        for y in 0..h {
            g.data[y * w] = OCC;
            g.data[y * w + w - 1] = OCC;
        }
        g
    }

    fn params() -> CostParams {
        CostParams {
            footprint: FP,
            inflation_radius_m: 0.40,
            cost_scaling: 4.0,
            unknown_cost: 60,
            ..CostParams::default()
        }
    }

    fn wall_x(g: &mut Grid<i8>, x: usize, ys: std::ops::Range<usize>) {
        for y in ys {
            g.data[y * g.width + x] = OCC;
        }
    }

    #[test]
    fn a_plan_goes_through_the_gap_and_never_onto_an_inscribed_cell() {
        let mut g = room();
        // A wall across the room at x = 2 m with a 0.6 m gap at the top (y 1.3..1.9).
        wall_x(&mut g, 40, 0..26);
        let c = costmap(&g, &params());
        let p = plan(&c, (0.5, 0.5), (3.5, 0.5), &PlanOpts::default()).expect("a path");
        assert_eq!(p[0], (0.5, 0.5));
        assert_eq!(*p.last().unwrap(), (3.5, 0.5));
        assert!(plan_valid(&p, &c, &FP));
        // It must pass the wall through the gap.
        let crossing = p
            .windows(2)
            .find(|w| w[0].0 < 2.0 && w[1].0 >= 2.0)
            .unwrap();
        assert!(
            crossing[0].1 > 1.3,
            "crossed the wall at y = {}",
            crossing[0].1
        );
        for q in &p[1..p.len() - 1] {
            assert!(c.at_xy(q.0, q.1).unwrap() < INSCRIBED);
        }
    }

    /// A wall across the room at x = 2 m: a 0.6 m gap at the top seen free for many frames
    /// (-126), and below it a 0.6 m stretch of wall seen free only weakly (-25). The shortcut is
    /// shorter, so the default threshold plans through the wall; a stricter one
    /// (`free_logit_max` -26) sends the plan round by the gap. -26 is
    /// below what `validate` admits ([`crate::costmap::FREE_LOGIT_MAX`]): this tests the costmap's
    /// rule only.
    #[test]
    fn a_wall_grazed_free_for_one_frame_is_not_a_way_through() {
        let mut g = room();
        for v in g.data.iter_mut().filter(|v| **v == -10) {
            *v = -126;
        }
        wall_x(&mut g, 40, 0..26);
        for y in 2..14 {
            g.data[y * 80 + 40] = -25;
        }
        let crossing = |t: i8| {
            let c = costmap(
                &g,
                &CostParams {
                    unknown_policy: crate::costmap::UnknownPolicy::Forbid,
                    free_logit_max: t,
                    ..params()
                },
            );
            let p = plan(&c, (0.5, 0.4), (3.5, 0.4), &PlanOpts::default()).expect("a path");
            p.windows(2)
                .find(|w| w[0].0 < 2.0 && w[1].0 >= 2.0)
                .unwrap()[0]
                .1
        };
        assert!(crossing(-1) < 0.7, "through the grazed wall");
        assert!(crossing(-26) > 1.3, "round by the gap");
    }

    #[test]
    fn a_goal_walled_off_is_no_path() {
        let mut g = room();
        wall_x(&mut g, 40, 0..40);
        let c = costmap(&g, &params());
        assert_eq!(
            plan(&c, (0.5, 0.5), (3.5, 0.5), &PlanOpts::default()),
            Err(PlanError::NoPath)
        );
    }

    #[test]
    fn a_goal_in_unknown_space_is_reached_through_it() {
        let mut g = room();
        for y in 1..39 {
            for x in 45..79 {
                g.data[y * 80 + x] = nav_core::cells::GRID_UNKNOWN;
            }
        }
        let c = costmap(&g, &params());
        let p = plan(&c, (0.5, 1.0), (3.5, 1.0), &PlanOpts::default()).expect("a path");
        assert_eq!(*p.last().unwrap(), (3.5, 1.0));
        assert!(plan_valid(&p, &c, &FP));
    }

    /// Forbid refuses unknown on the way, not only at the goal: a band across the room cuts off
    /// a free goal behind it, and a goal inside unknown is refused outright.
    #[test]
    fn forbid_refuses_unknown_on_the_way_and_at_the_goal() {
        let forbid = CostParams {
            unknown_policy: crate::costmap::UnknownPolicy::Forbid,
            ..params()
        };
        let mut g = room();
        for y in 1..39 {
            for x in 40..60 {
                g.data[y * 80 + x] = nav_core::cells::GRID_UNKNOWN;
            }
        }
        let go = |g: &Grid<i8>, p: &CostParams, to| {
            plan(&costmap(g, p), (0.5, 1.0), to, &PlanOpts::default())
        };
        assert!(go(&g, &params(), (3.5, 1.0)).is_ok(), "traverse crosses it");
        assert_eq!(go(&g, &forbid, (3.5, 1.0)), Err(PlanError::NoPath));
        // 0.5 m inside it: farther than `goal_tolerance_m` can snap.
        assert!(go(&g, &forbid, (2.5, 1.0)).is_err(), "a goal in unknown");
    }

    #[test]
    fn a_goal_on_an_obstacle_snaps_within_tolerance_and_no_further() {
        let mut g = room();
        // A 0.3 m block centred on (2.5, 1.0); its inscribed ring reaches 0.15 + 0.2 = 0.35 m.
        for y in 17..23 {
            for x in 47..53 {
                g.data[y * 80 + x] = OCC;
            }
        }
        let c = costmap(&g, &params());
        let opts = PlanOpts {
            goal_tolerance_m: 0.5,
            ..PlanOpts::default()
        };
        let p = plan(&c, (0.5, 1.0), (2.5, 1.0), &opts).expect("snapped");
        let end = *p.last().unwrap();
        let d = (end.0 - 2.5).hypot(end.1 - 1.0);
        assert!(d <= 0.5 && d > 0.3, "snapped {d} m away");
        assert!(c.at_xy(end.0, end.1).unwrap() < INSCRIBED);
        let tight = PlanOpts {
            goal_tolerance_m: 0.2,
            ..PlanOpts::default()
        };
        assert_eq!(
            plan(&c, (0.5, 1.0), (2.5, 1.0), &tight),
            Err(PlanError::GoalInLethal)
        );
    }

    #[test]
    fn an_obstacle_dropped_on_a_plan_invalidates_it() {
        let g = room();
        let c = costmap(&g, &params());
        let p = plan(&c, (0.5, 1.0), (3.5, 1.0), &PlanOpts::default()).unwrap();
        assert!(plan_valid(&p, &c, &FP));
        let mut g2 = g.clone();
        g2.data[20 * 80 + 40] = OCC;
        let c2 = costmap(&g2, &params());
        assert!(!plan_valid(&p, &c2, &FP));
        // Simplified, the same: the straight line crosses the drop.
        assert!(!plan_valid(&simplify(&p, &c, &FP), &c2, &FP));
    }

    #[test]
    fn a_straight_corridor_simplifies_to_its_two_ends() {
        let c = costmap(&room(), &params());
        let p = plan(&c, (0.5, 1.0), (3.5, 1.0), &PlanOpts::default()).unwrap();
        assert!(p.len() > 10);
        assert_eq!(simplify(&p, &c, &FP), vec![(0.5, 1.0), (3.5, 1.0)]);
    }

    /// A start inside the ring (an obstacle within the radius) is not NoPath: the plan leaves
    /// through cells no closer to the wall, then goes on as usual.
    #[test]
    fn a_start_inside_the_inscribed_ring_leaves_it_without_closing_on_the_obstacle() {
        let mut g = room();
        wall_x(&mut g, 30, 10..30);
        let c = costmap(&g, &params());
        // 0.15 m right of the wall cells' centres (x = 1.525): inscribed.
        let start = (1.675, 1.0);
        assert_eq!(c.at_xy(start.0, start.1), Some(INSCRIBED));
        let p = plan(&c, start, (3.5, 1.0), &PlanOpts::default()).expect("a path out");
        assert_eq!(p[0], start);
        assert!(plan_valid(&p, &c, &FP));
        let lead: Vec<_> = p
            .iter()
            .take_while(|q| c.at_xy(q.0, q.1).unwrap() >= INSCRIBED)
            .collect();
        assert!(!lead.is_empty() && lead.len() < p.len());
        let d: Vec<f64> = lead[1..]
            .iter()
            .map(|q| nearest_lethal_m(&c, q.0, q.1, 1.0))
            .collect();
        assert!(d.windows(2).all(|w| w[1] >= w[0] - 1e-9), "{d:?}");
        // The goal on the wall's far side is reached round it, never through the ring.
        let round = plan(&c, start, (0.5, 1.0), &PlanOpts::default()).expect("round the wall");
        assert!(plan_valid(&round, &c, &FP));
        // A path whose inscribed lead crosses the wall itself is not valid.
        assert!(!plan_valid(&[start, (1.3, 1.0), (0.5, 1.0)], &c, &FP));
    }

    /// Pressed against one side of a gap narrower than the robot: the escape may not squeeze
    /// through it, since every cell in the gap is closer to the far jamb.
    #[test]
    fn an_inscribed_start_does_not_escape_through_a_gap_too_narrow_for_the_robot() {
        let mut g = room();
        // A wall across at x = 2 m with a 0.3 m gap (y 0.95..1.25), under the 0.4 m diameter.
        wall_x(&mut g, 40, 0..19);
        wall_x(&mut g, 40, 25..40);
        let c = costmap(&g, &params());
        // 0.158 m from the lower jamb's corner cell, inside the 0.2 m ring.
        let start = (1.875, 0.975);
        assert_eq!(c.at_xy(start.0, start.1), Some(INSCRIBED));
        assert_eq!(
            plan(&c, start, (3.5, 1.0), &PlanOpts::default()),
            Err(PlanError::NoPath)
        );
    }

    /// The cost weight must buy distance from obstacles: unweighted, the plan grazes a pillar's
    /// inflation; weighted, it pays length to stay on cheaper cells.
    #[test]
    fn the_cost_weight_trades_length_for_clearance() {
        let mut g = room();
        // A pillar at (2.025, 0.825): the straight line at y = 0.5 passes 0.325 m from it, cost
        // 153.
        g.data[16 * 80 + 40] = OCC;
        let c = costmap(&g, &params());
        let worst = |w: f64| {
            let opts = PlanOpts {
                cost_weight: w,
                ..PlanOpts::default()
            };
            let p = plan(&c, (0.5, 0.5), (3.5, 0.5), &opts).unwrap();
            assert!(plan_valid(&p, &c, &FP));
            p.iter().map(|q| c.at_xy(q.0, q.1).unwrap()).max().unwrap()
        };
        let (bare, weighted) = (worst(0.0), worst(3.0));
        assert!(bare >= 153, "unweighted worst cost {bare}");
        assert!(weighted < bare, "{weighted} vs {bare}");
    }

    /// A 0.7 m corridor across the room: wall cells' centres 0.375 m either side of y = 1.0, on
    /// x 1.0 .. 3.0. The box (half-width 0.315 padded) fits; the 0.42 m circle (0.84 m) does not.
    fn corridor() -> Grid<i8> {
        let mut g = room();
        for y in (0..13).chain(27..40) {
            for x in 20..60 {
                g.data[y * 80 + x] = OCC;
            }
        }
        g
    }

    fn box_params() -> CostParams {
        CostParams {
            footprint: crate::footprint::REFERENCE_BOX,
            inflation_radius_m: 0.8,
            cost_scaling: 4.0,
            ..CostParams::default()
        }
    }

    #[test]
    fn a_corridor_the_box_fits_and_the_circle_does_not_is_planned_only_with_the_box() {
        let g = corridor();
        let bx = crate::footprint::REFERENCE_BOX;
        let c = costmap(&g, &box_params());
        let opts = PlanOpts {
            footprint: bx,
            ..PlanOpts::default()
        };
        let p = plan(&c, (0.45, 1.0), (3.55, 1.0), &opts).expect("the box fits");
        assert!(plan_valid(&p, &c, &bx));
        let s = simplify(&p, &c, &bx);
        assert!(plan_valid(&s, &c, &bx), "{s:?}");
        // Through the corridor, not round it: the room has no other way.
        assert!(s.iter().all(|q| (q.1 - 1.0).abs() < 0.1), "{s:?}");
        let circle = Footprint::Circle { radius_m: 0.42 };
        let cc = costmap(
            &g,
            &CostParams {
                footprint: circle,
                ..box_params()
            },
        );
        let opts_c = PlanOpts {
            footprint: circle,
            ..PlanOpts::default()
        };
        assert_eq!(
            plan(&cc, (0.45, 1.0), (3.55, 1.0), &opts_c),
            Err(PlanError::NoPath)
        );
    }

    /// The box is checked at the heading of travel: a 0.5 m gap the robot could cross nose
    /// first is not one it can pass along sideways, and a path laid across it is blocked.
    #[test]
    fn the_box_blocks_a_path_whose_heading_puts_its_side_on_a_wall() {
        let g = corridor();
        let bx = crate::footprint::REFERENCE_BOX;
        let c = costmap(&g, &box_params());
        // Down the corridor's middle: clear. Shifted 0.08 m toward a wall: the side (0.315) is
        // on the wall cells 0.295 m away.
        assert!(plan_valid(&[(1.2, 1.0), (2.8, 1.0)], &c, &bx));
        let off = [(0.5, 1.0), (1.2, 1.08), (2.8, 1.08)];
        assert!(first_blocked(&off, &c, &bx).is_some());
        // A circle of the same inscribed radius sees nothing there.
        let tiny = Footprint::Circle { radius_m: 0.1107 };
        assert!(plan_valid(&off, &c, &tiny));
    }

    /// A speck under the box's side at the start: the plan leaves without closing on it, and the
    /// path is valid by the same rule.
    #[test]
    fn a_start_whose_box_overlaps_an_obstacle_leaves_it() {
        let mut g = room();
        let start = (1.0, 1.0);
        // 0.25 m left of the start, inside the 0.315 half-width, outside the 0.1107 m ring.
        let (ix, iy) = g.cell_of(1.0, 1.25).unwrap();
        g.data[iy * 80 + ix] = OCC;
        let bx = crate::footprint::REFERENCE_BOX;
        let c = costmap(&g, &box_params());
        assert!(c.at_xy(start.0, start.1).unwrap() < INSCRIBED);
        assert!(bx.first_hit(&c, start.0, start.1, 0.0).is_some());
        let opts = PlanOpts {
            footprint: bx,
            ..PlanOpts::default()
        };
        let p = plan(&c, start, (3.0, 1.0), &opts).expect("a way out");
        assert!(plan_valid(&p, &c, &bx), "{p:?}");
    }

    /// A 0.5 m gap in a wall across the room: wide for the 0.1107 m inscribed ring, narrow for
    /// the 0.61 m box. A* without the outline would plan through it.
    #[test]
    fn a_gap_narrower_than_the_box_is_no_path_for_it() {
        let mut g = room();
        // Wall at x = 2 m, gap rows 15..25 (y 0.75 .. 1.25).
        wall_x(&mut g, 40, 0..15);
        wall_x(&mut g, 40, 25..40);
        let c = costmap(&g, &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let tiny = Footprint::Circle { radius_m: 0.1107 };
        let go = |fp| {
            plan(
                &c,
                (0.5, 1.0),
                (3.5, 1.0),
                &PlanOpts {
                    footprint: fp,
                    ..PlanOpts::default()
                },
            )
        };
        assert!(go(tiny).is_ok(), "the centre fits");
        assert_eq!(go(bx), Err(PlanError::NoPath));
    }

    /// The string-pull keeps a detour whose shortcut would put the box's side on a speck: the
    /// run's cost (a vertex 0.15 m from a post) is high enough that cost alone would take it.
    #[test]
    fn simplify_keeps_a_detour_the_box_needs() {
        let mut g = room();
        let mut occ = |x: f64, y: f64| {
            let (ix, iy) = g.cell_of(x, y).unwrap();
            g.data[iy * 80 + ix] = OCC;
        };
        // A speck 0.2 m left of the straight line y = 1.0 at x = 2.0, a post near the detour.
        occ(2.0, 1.2);
        occ(2.0, 0.45);
        let c = costmap(&g, &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let path = [(1.0, 1.0), (2.025, 0.625), (3.0, 1.0)];
        assert!(
            !segment_box_clear(&c, &bx, path[0], path[2]),
            "the shortcut hits"
        );
        let tiny = Footprint::Circle { radius_m: 0.1107 };
        assert_eq!(
            simplify(&path, &c, &tiny),
            vec![path[0], path[2]],
            "cost alone takes it"
        );
        assert_eq!(simplify(&path, &c, &bx), path.to_vec());
    }

    /// Posts 0.2 m either side of the goal: its centre is clear (past the 0.1107 m ring) but the
    /// box hits at every heading. The goal snaps to a cell the box fits instead of NoPath.
    #[test]
    fn a_goal_the_box_cannot_stand_on_snaps_to_one_it_can() {
        let mut g = room();
        for x in [1.8, 2.2] {
            let (ix, iy) = g.cell_of(x, 1.0).unwrap();
            g.data[iy * 80 + ix] = OCC;
        }
        let c = costmap(&g, &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let opts = PlanOpts {
            footprint: bx,
            goal_tolerance_m: 0.5,
            ..PlanOpts::default()
        };
        let p = plan(&c, (0.5, 1.0), (2.0, 1.0), &opts).expect("snapped");
        let end = *p.last().unwrap();
        let d = (end.0 - 2.0).hypot(end.1 - 1.0);
        assert!(d > 0.2 && d <= 0.5, "snapped {d} m: {end:?}");
        assert!(plan_valid(&p, &c, &bx), "{p:?}");
    }

    /// A post 0.35 m ahead of the goal cell's centre and 0.33 m ahead of the goal point: a box
    /// with a 0.3407 m nose (the 0.025 m pad, so whole cells can straddle it) clears the centre
    /// and not the point, so the path ends on the centre and stays valid by the path check's rule.
    #[test]
    fn a_goal_point_the_box_does_not_fit_ends_on_its_cell_centre() {
        let mut g = room();
        let (ix, iy) = g.cell_of(2.375, 1.025).unwrap();
        g.data[iy * 80 + ix] = OCC;
        let bx = Footprint::Rect {
            x_min_m: -0.1007,
            x_max_m: 0.3407,
            y_min_m: -0.305,
            y_max_m: 0.305,
        };
        let c = costmap(
            &g,
            &CostParams {
                footprint: bx,
                ..box_params()
            },
        );
        let opts = PlanOpts {
            footprint: bx,
            ..PlanOpts::default()
        };
        let p = plan(&c, (0.5, 1.025), (2.045, 1.025), &opts).expect("a path");
        let end = *p.last().unwrap();
        assert!(
            (end.0 - 2.025).abs() < 1e-9 && (end.1 - 1.025).abs() < 1e-9,
            "{end:?}"
        );
        assert!(plan_valid(&p, &c, &bx), "{p:?}");
    }

    /// The guard's second obstacle case, for the planner: pressed on a speck at its left side, the
    /// base may leave, but a lead that slides a post at its right front corner under the box is
    /// blocked, though the nearest cell's centre distance alone would allow it. A* plans round it
    /// and its path passes the path check.
    #[test]
    fn a_pressed_start_may_not_bring_a_second_obstacle_under_the_box() {
        let mut g = room();
        // Cell centres (1.025, 1.275) and (1.425, 0.725): 0.275 m either side of y = 1.0.
        for (x, y) in [(1.01, 1.26), (1.41, 0.71)] {
            let (ix, iy) = g.cell_of(x, y).unwrap();
            g.data[iy * 80 + ix] = OCC;
        }
        let c = costmap(&g, &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let start = (1.0, 1.0);
        assert!(bx.first_hit(&c, start.0, start.1, 0.0).is_some(), "pressed");
        let lead = [start, (1.6, 1.0), (3.0, 1.0)];
        let at = first_blocked(&lead, &c, &bx).expect("the post comes under the box");
        assert!(at.0 > 1.0 && at.0 < 1.6, "{at:?}");
        let opts = PlanOpts {
            footprint: bx,
            ..PlanOpts::default()
        };
        let p = plan(&c, start, (3.0, 1.0), &opts).expect("a way out");
        assert!(plan_valid(&p, &c, &bx), "{p:?}");
    }

    /// A channel 0.6 m between wall cell centres: the base on its centre line has both walls
    /// 0.015 m under its sides, so only a slide along them reaches the goal.
    #[test]
    fn a_start_pressed_on_a_wall_plans_a_slide_along_it() {
        let mut g = room();
        for x in 10..70 {
            g.data[25 * 80 + x] = OCC;
            g.data[13 * 80 + x] = OCC;
        }
        let c = costmap(&g, &box_params());
        let bx = crate::footprint::REFERENCE_BOX;
        let start = (1.025, 0.975);
        assert!(bx.first_hit(&c, start.0, start.1, 0.0).is_some(), "pressed");
        assert!(
            bx.first_hit(&c, start.0, start.1 - 0.01, 0.0).is_some(),
            "no room to leave"
        );
        let opts = PlanOpts {
            footprint: bx,
            ..PlanOpts::default()
        };
        let p = plan(&c, start, (2.525, 0.975), &opts).expect("a slide");
        assert_eq!(first_blocked(&p, &c, &bx), None, "{p:?}");
        let s = simplify(&p, &c, &bx);
        assert_eq!(first_blocked(&s, &c, &bx), None, "{s:?}");
        assert!(p.iter().all(|q| (q.1 - 0.975).abs() < 1e-9), "{p:?}");
    }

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

    /// [`corridor`]'s, in a room 6 m long: the corridor's east mouth opens on 3 m of floor.
    fn long_corridor() -> Grid<i8> {
        let (w, h) = (120, 40);
        let mut g = Grid::new(0.0, 0.0, 0.05, w, h, -10i8);
        for x in 0..w {
            g.data[x] = OCC;
            g.data[(h - 1) * w + x] = OCC;
        }
        for y in 0..h {
            g.data[y * w] = OCC;
            g.data[y * w + w - 1] = OCC;
        }
        for y in (0..13).chain(27..40) {
            for x in 20..60 {
                g.data[y * w + x] = OCC;
            }
        }
        g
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

    fn turns(start_yaw: f64, goal_yaw: f64) -> Turns {
        Turns::rpp(
            &FollowParams::default(),
            crate::follow::Limits::default().v_max,
            start_yaw,
            goal_yaw,
        )
    }

    fn box_opts() -> PlanOpts {
        PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..PlanOpts::default()
        }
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
        let plain = simplify(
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
            crate::footprint::occupied_within(&c, end.0, end.1, 0.4714 + 0.08).is_none(),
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

    fn still(start_yaw: f64, goal_yaw: f64) -> Turns {
        Turns::rpp(&FollowParams::default(), 0.2, start_yaw, goal_yaw)
    }

    fn zones(polygons: Vec<Vec<[f64; 2]>>) -> crate::zones::ZoneLayer {
        crate::zones::ZoneLayer::new(polygons, crate::zones::DEFAULT_MARGIN_M, 3).unwrap()
    }

    /// A 1 m square at x 3..4, y 1.5..2.5.
    fn square() -> Vec<[f64; 2]> {
        vec![[3.0, 1.5], [4.0, 1.5], [4.0, 2.5], [3.0, 2.5]]
    }

    /// The wire codes: the keep-out ones appended at 7 to 9, nothing renumbered; only an
    /// obstacle's failures may be cleared and retried, never a zone's.
    #[test]
    fn keepout_codes_are_appended_and_never_recoverable() {
        use PlanError::*;
        let all = [
            (StartOffGrid, 1, false),
            (GoalOffGrid, 2, false),
            (StartInLethal, 3, true),
            (GoalInLethal, 4, true),
            (NoPath, 5, true),
            (TurnBlocked, 6, false),
            (GoalInKeepout, 7, false),
            (StartInKeepout, 8, false),
            (RouteBlockedByKeepout, 9, false),
        ];
        for (e, c, recoverable) in all {
            assert_eq!(e as u8, c);
            assert_eq!(PlanError::from_code(c), Some(e));
            assert_eq!(e.is_recoverable(), recoverable, "{e:?}");
            assert_eq!(e.is_keepout(), c >= 7, "{e:?}");
        }
        assert_eq!(PlanError::from_code(10), None);
    }

    /// A goal 0.05 m inside the zone's 0.10 m margin: the planner alone, on the painted grid,
    /// snaps it out to a clear cell within its tolerance and plans there; with the zones it is
    /// refused, before any snap. A goal clear of the margin plans.
    #[test]
    fn a_goal_inside_a_zone_is_not_snapped_out() {
        let g = floor();
        let z = zones(vec![square()]);
        let opts = PlanOpts {
            goal_tolerance_m: 0.5,
            footprint: FP,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let inside = (2.95, 2.0);
        let mut painted = g.clone();
        z.paint(&mut painted);
        let snapped = plan_turning(&costmap(&painted, &params()), (0.5, 2.0), inside, &opts, &t)
            .expect("the planner alone snaps it out");
        assert_ne!(*snapped.last().unwrap(), inside);
        assert_eq!(
            plan_with_zones(&g, &params(), (0.5, 2.0), inside, &opts, &t, Some(&z)),
            Err(PlanError::GoalInKeepout)
        );
        // Deep inside, too.
        assert_eq!(
            plan_with_zones(&g, &params(), (0.5, 2.0), (3.5, 2.0), &opts, &t, Some(&z)),
            Err(PlanError::GoalInKeepout)
        );
        let clear = (2.5, 2.0);
        let p = plan_with_zones(&g, &params(), (0.5, 2.0), clear, &opts, &t, Some(&z))
            .expect("a goal clear of the margin");
        assert_eq!(*p.last().unwrap(), clear);
        // The box, on the goal's heading, against the margin's first cell (x 2.85..2.90):
        // nose-on (0.3507 m) at x 2.5 it reaches x 2.8507 and touches; side-on (0.315 m
        // half-width) it reaches 2.815 and plans.
        let boxed = PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..opts
        };
        let go = |yaw: f64| {
            plan_with_zones(
                &g,
                &params(),
                (0.5, 2.0),
                (2.5, 2.0),
                &boxed,
                &still(0.0, yaw),
                Some(&z),
            )
        };
        assert_eq!(go(0.0), Err(PlanError::GoalInKeepout));
        assert!(go(std::f64::consts::FRAC_PI_2).is_ok());
    }

    /// A band of zone across the floor: no path with it, one without it. A real wall across
    /// stays an obstacle's NoPath, with or without a zone; a band with a gap is planned through,
    /// off every zone cell.
    #[test]
    fn no_path_with_zones_but_one_without_is_route_blocked_by_keepout() {
        let g = floor();
        let opts = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let (s, e) = ((0.5, 2.0), (5.5, 2.0));
        let band = vec![[2.8, -1.0], [3.2, -1.0], [3.2, 5.0], [2.8, 5.0]];
        assert!(plan_with_zones(&g, &params(), s, e, &opts, &t, None).is_ok());
        assert_eq!(
            plan_with_zones(&g, &params(), s, e, &opts, &t, Some(&zones(vec![band]))),
            Err(PlanError::RouteBlockedByKeepout)
        );
        // The box the robot runs, through `route` and its lead-outs: the same attribution.
        let boxed = PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..opts
        };
        let band_z = zones(vec![vec![[2.8, -1.0], [3.2, -1.0], [3.2, 5.0], [2.8, 5.0]]]);
        assert!(plan_with_zones(&g, &params(), s, e, &boxed, &t, None).is_ok());
        assert_eq!(
            plan_with_zones(&g, &params(), s, e, &boxed, &t, Some(&band_z)),
            Err(PlanError::RouteBlockedByKeepout)
        );
        let mut walled = g.clone();
        wall_x(&mut walled, 90, 0..80);
        let far_box = zones(vec![vec![[0.2, 0.2], [0.4, 0.2], [0.3, 0.4]]]);
        assert_eq!(
            plan_with_zones(&walled, &params(), s, e, &boxed, &t, Some(&far_box)),
            Err(PlanError::NoPath)
        );
        let far = zones(vec![vec![[0.2, 0.2], [0.4, 0.2], [0.3, 0.4]]]);
        assert_eq!(
            plan_with_zones(&walled, &params(), s, e, &opts, &t, Some(&far)),
            Err(PlanError::NoPath)
        );
        let gapped = zones(vec![
            vec![[2.8, -1.0], [3.2, -1.0], [3.2, 1.6], [2.8, 1.6]],
            vec![[2.8, 2.6], [3.2, 2.6], [3.2, 5.0], [2.8, 5.0]],
        ]);
        let p = plan_with_zones(&g, &params(), s, e, &opts, &t, Some(&gapped)).expect("the gap");
        let mask = gapped.rasterise(&g);
        let n = p.len();
        for (i, w) in p.windows(2).enumerate() {
            for k in 0..=20 {
                let f = k as f64 / 20.0;
                let q = (
                    w[0].0 + f * (w[1].0 - w[0].0),
                    w[0].1 + f * (w[1].1 - w[0].1),
                );
                // The planner's rule: the sample's cell, by its centre.
                let (ix, iy) = g.cell_of(q.0, q.1).unwrap();
                let c = g.center(ix, iy);
                assert!(
                    !crate::zones::footprint_touches(&mask, &FP, c.0, c.1, 0.0),
                    "segment {i} of {n} at {q:?}"
                );
            }
        }
    }

    /// The base inside a zone (a new set over it, or a fix that moved it): refused as such,
    /// where without the zone the same start plans. Off the grid is still off the grid.
    #[test]
    fn a_start_inside_a_zone_is_start_in_keepout() {
        let g = floor();
        let z = zones(vec![square()]);
        let opts = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let goal = (0.5, 0.5);
        for start in [(3.5, 2.0), (2.95, 2.0), (2.8, 2.0)] {
            assert!(plan_with_zones(&g, &params(), start, goal, &opts, &t, None).is_ok());
            assert_eq!(
                plan_with_zones(&g, &params(), start, goal, &opts, &t, Some(&z)),
                Err(PlanError::StartInKeepout),
                "{start:?}"
            );
        }
        assert_eq!(
            plan_with_zones(&g, &params(), (-1.0, 2.0), goal, &opts, &t, Some(&z)),
            Err(PlanError::StartOffGrid)
        );
    }

    /// The bare distance from the outline to the zones along `path`, at quarter-cell samples on
    /// each segment's heading.
    fn depths(path: &[(f64, f64)], z: &ZoneLayer, fp: &Footprint) -> Vec<f64> {
        let bare = z.bare();
        path.windows(2)
            .flat_map(|w| {
                let th = (w[1].1 - w[0].1).atan2(w[1].0 - w[0].0);
                (0..=20).map(move |k| {
                    let f = f64::from(k) / 20.0;
                    (
                        w[0].0 + f * (w[1].0 - w[0].0),
                        w[0].1 + f * (w[1].1 - w[0].1),
                        th,
                    )
                })
            })
            .map(|(x, y, th)| bare.distance_m(fp, x, y, th))
            .collect()
    }

    /// Whether `path` leaves the margin without ever going deeper: the bare distance never
    /// shrinks (1 mm of slack) while the outline is on the mask, and once off it, it never comes
    /// back onto it (the planner's centre rule).
    fn leaves_without_deepening(path: &[(f64, f64)], z: &ZoneLayer, g: &Grid<i8>, fp: &Footprint) {
        let mask = z.rasterise(g);
        let d = depths(path, z, fp);
        let mut left = false;
        let mut k = 0;
        for w in path.windows(2) {
            let th = (w[1].1 - w[0].1).atan2(w[1].0 - w[0].0);
            for j in 0..=20 {
                let f = f64::from(j) / 20.0;
                let q = (
                    w[0].0 + f * (w[1].0 - w[0].0),
                    w[0].1 + f * (w[1].1 - w[0].1),
                );
                let on = crate::zones::covers_marked_centre(&mask, fp, q.0, q.1, th);
                assert!(!(left && on), "back on the margin at {q:?}: {path:?}");
                if !left && k > 0 {
                    assert!(d[k] >= d[k - 1] - 1e-3, "deeper at {q:?}: {:?}", &d[..=k]);
                }
                left |= !on;
                k += 1;
            }
        }
        assert!(left, "never left the margin: {path:?}");
    }

    /// A band of zone along y 0 .. 1.52 (not on a cell border), x 0.5 .. 5.5.
    fn ledge() -> Vec<[f64; 2]> {
        vec![[0.5, 0.0], [5.5, 0.0], [5.5, 1.52], [0.5, 1.52]]
    }

    /// The box facing away from the ledge, its padded rear edge (0.1107 m behind the axle) 0.04 m
    /// off the bare zone: inside the 0.10 m margin, off the zone. To a goal up and to the right
    /// it may not turn there (a rear corner would swing deeper), so it leads out straight up and
    /// turns past the margin, never deeper. A circle in the margin plans out too, and so does the
    /// box with its centre on a margin cell (0.30 m of margin).
    #[test]
    fn a_start_in_the_margin_plans_out_without_going_deeper() {
        let g = floor();
        let z = zones(vec![ledge()]);
        let boxed = PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..PlanOpts::default()
        };
        let up = std::f64::consts::FRAC_PI_2;
        let start = (1.5, 1.52 + 0.04 + 0.1107);
        let fp = crate::footprint::REFERENCE_BOX;
        let mask = z.rasterise(&g);
        assert!(z.touches(&mask, &fp, start.0, start.1, up), "in the margin");
        assert!(
            !z.bare()
                .touches(&z.bare().rasterise(&g), &fp, start.0, start.1, up)
        );
        let goal = (4.5, 3.0);
        let p = plan_with_zones(
            &g,
            &box_params(),
            start,
            goal,
            &boxed,
            &still(up, 0.0),
            Some(&z),
        )
        .expect("plans out of the margin");
        leaves_without_deepening(&p, &z, &g, &fp);
        let mut painted = g.clone();
        z.paint(&mut painted);
        assert_eq!(
            first_blocked(&p, &costmap(&painted, &box_params()), &fp),
            None,
            "the path check on the painted grid passes it"
        );
        // A circle (0.20 m) 0.05 m off the bare zone.
        let c = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let cs = (2.0, 1.52 + 0.05 + 0.20);
        assert!(z.touches(&mask, &FP, cs.0, cs.1, 0.0));
        let p = plan_with_zones(&g, &params(), cs, goal, &c, &still(0.0, 0.0), Some(&z))
            .expect("the circle plans out");
        leaves_without_deepening(&p, &z, &g, &FP);
        assert_eq!(first_blocked(&p, &costmap(&painted, &params()), &FP), None);
        // The centre on a margin cell: 0.30 m of margin, the zone behind the base (its rear edge
        // 0.1107 m back, 0.069 m off the zone).
        let wide = crate::zones::ZoneLayer::new(vec![ledge()], 0.30, 3).unwrap();
        let s = (1.5, 1.52 + 0.069 + 0.1107);
        let wmask = wide.rasterise(&g);
        let (sx, sy) = g.cell_of(s.0, s.1).unwrap();
        assert!(wmask.at(sx, sy), "the centre on a margin cell");
        assert!(
            !wide
                .bare()
                .touches(&wide.bare().rasterise(&g), &fp, s.0, s.1, up)
        );
        let p = plan_with_zones(
            &g,
            &box_params(),
            s,
            (1.5, 3.5),
            &boxed,
            &still(up, up),
            Some(&wide),
        )
        .expect("plans out with its centre on the margin");
        leaves_without_deepening(&p, &wide, &g, &fp);
        let mut wpainted = g.clone();
        wide.paint(&mut wpainted);
        // Known limit: the start stands on a cell lethal in the fully painted grid, so the path
        // check there refuses it at once, as it refuses any start on an obstacle.
        assert_eq!(
            first_blocked(&p, &costmap(&wpainted, &box_params()), &fp),
            Some(s)
        );
    }

    /// The box's side over the bare zone (0.01 m into it), or a circle on it: refused.
    #[test]
    fn a_start_on_the_bare_zone_is_start_in_keepout() {
        let g = floor();
        let z = zones(vec![ledge()]);
        let boxed = PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..PlanOpts::default()
        };
        let goal = (4.5, 3.0);
        let start = (1.5, 1.52 - 0.01 + 0.315);
        assert!(
            plan_with_zones(
                &g,
                &box_params(),
                start,
                goal,
                &boxed,
                &still(0.0, 0.0),
                None
            )
            .is_ok()
        );
        assert_eq!(
            plan_with_zones(
                &g,
                &box_params(),
                start,
                goal,
                &boxed,
                &still(0.0, 0.0),
                Some(&z)
            ),
            Err(PlanError::StartInKeepout)
        );
        let c = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        assert_eq!(
            plan_with_zones(
                &g,
                &params(),
                (2.0, 1.70),
                goal,
                &c,
                &still(0.0, 0.0),
                Some(&z)
            ),
            Err(PlanError::StartInKeepout)
        );
    }

    /// The negative control: the box's side 0.15 m off the zone, past the margin and its cells,
    /// plans as it would without the zone.
    #[test]
    fn a_start_just_outside_the_margin_plans() {
        let g = floor();
        let z = zones(vec![ledge()]);
        let boxed = PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..PlanOpts::default()
        };
        let start = (1.5, 1.52 + 0.15 + 0.315);
        let fp = crate::footprint::REFERENCE_BOX;
        assert!(!z.touches(&z.rasterise(&g), &fp, start.0, start.1, 0.0));
        let p = plan_with_zones(
            &g,
            &box_params(),
            start,
            (4.5, 3.0),
            &boxed,
            &still(0.0, 0.0),
            Some(&z),
        )
        .expect("plans");
        let d = depths(&p, &z, &fp);
        assert!(d.iter().all(|&d| d > 0.1), "{d:?}");
    }

    /// The 0.7 m corridor of `long_corridor` built of zones instead of walls (0.94 m between the
    /// bare zones: the box fits with its margin, its corner circle does not): no turn there and
    /// no lead-out, as with walls, but only the zones block it, so it is a keep-out failure.
    #[test]
    fn a_turn_blocked_only_by_zones_is_route_blocked_by_keepout() {
        let mut g = long_corridor();
        for y in (0..13).chain(27..40) {
            for x in 20..60 {
                g.data[y * g.width + x] = -10;
            }
        }
        let z = zones(vec![
            vec![[1.0, 0.1], [3.0, 0.1], [3.0, 0.53], [1.0, 0.53]],
            vec![[1.0, 1.47], [3.0, 1.47], [3.0, 1.9], [1.0, 1.9]],
        ]);
        let (start, goal) = ((1.625, 1.025), (0.45, 1.0));
        let t = turns(0.0, 0.0);
        let fp = crate::footprint::REFERENCE_BOX;
        assert!(!z.touches(&z.rasterise(&g), &fp, start.0, start.1, 0.0));
        let mut painted = g.clone();
        z.paint(&mut painted);
        assert_eq!(
            plan_turning(
                &costmap(&painted, &box_params()),
                start,
                goal,
                &box_opts(),
                &t
            ),
            Err(PlanError::TurnBlocked),
            "painted, the turn is blocked"
        );
        assert!(plan_with_zones(&g, &box_params(), start, goal, &box_opts(), &t, None).is_ok());
        assert_eq!(
            plan_with_zones(&g, &box_params(), start, goal, &box_opts(), &t, Some(&z)),
            Err(PlanError::RouteBlockedByKeepout)
        );
        // The control: the walled corridor with a zone far off stays an obstacle's TurnBlocked.
        let far = zones(vec![vec![[5.0, 0.2], [5.5, 0.2], [5.2, 0.5]]]);
        assert_eq!(
            plan_with_zones(
                &long_corridor(),
                &box_params(),
                start,
                goal,
                &box_opts(),
                &t,
                Some(&far)
            ),
            Err(PlanError::TurnBlocked)
        );
    }

    /// The goal cell inscribed only by a zone's margin cells (the costmap's 0.20 m circle against
    /// a 0.10 m footprint, so the footprint check passes and the snap, with no tolerance, does
    /// not): a keep-out failure. A goal on a wall stays GoalInLethal.
    #[test]
    fn a_goal_inscribed_only_by_a_zone_is_goal_in_keepout() {
        let g = floor();
        let z = zones(vec![vec![[3.02, 1.5], [4.0, 1.5], [4.0, 2.5], [3.02, 2.5]]]);
        let small = PlanOpts {
            footprint: Footprint::Circle { radius_m: 0.10 },
            goal_tolerance_m: 0.0,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let goal = (2.775, 2.025);
        assert!(plan_with_zones(&g, &params(), (0.5, 2.0), goal, &small, &t, None).is_ok());
        let mut painted = g.clone();
        z.paint(&mut painted);
        assert_eq!(
            plan_turning(&costmap(&painted, &params()), (0.5, 2.0), goal, &small, &t),
            Err(PlanError::GoalInLethal),
            "painted, the goal cell is inscribed"
        );
        assert_eq!(
            plan_with_zones(&g, &params(), (0.5, 2.0), goal, &small, &t, Some(&z)),
            Err(PlanError::GoalInKeepout)
        );
        let mut walled = g.clone();
        wall_x(&mut walled, 20, 30..50);
        assert_eq!(
            plan_with_zones(
                &walled,
                &params(),
                (0.5, 2.0),
                (1.025, 2.025),
                &small,
                &t,
                Some(&z)
            ),
            Err(PlanError::GoalInLethal)
        );
    }

    /// The input contract: the logits must not carry the zones already. Painted twice, the
    /// band's route failure reads as an obstacle's NoPath (recoverable: cleared and retried
    /// forever) instead of RouteBlockedByKeepout.
    #[test]
    fn pre_painted_logits_lose_the_attribution() {
        let g = floor();
        let opts = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let (s, e) = ((0.5, 2.0), (5.5, 2.0));
        let band = zones(vec![vec![[2.8, -1.0], [3.2, -1.0], [3.2, 5.0], [2.8, 5.0]]]);
        assert_eq!(
            plan_with_zones(&g, &params(), s, e, &opts, &t, Some(&band)),
            Err(PlanError::RouteBlockedByKeepout)
        );
        let mut pre = g.clone();
        band.paint(&mut pre);
        let misused = plan_with_zones(&pre, &params(), s, e, &opts, &t, Some(&band));
        assert_eq!(misused, Err(PlanError::NoPath));
        assert!(misused.unwrap_err().is_recoverable());
    }

    /// A plan the painted solve accepts but whose outline crosses a bare zone is refused: here
    /// the costmap's 0.05 m circle passes a 0.3 m gap the 0.20 m footprint does not fit.
    #[test]
    fn a_plan_whose_outline_enters_a_bare_zone_is_route_blocked_by_keepout() {
        let g = floor();
        let thin = CostParams {
            footprint: Footprint::Circle { radius_m: 0.05 },
            ..params()
        };
        let opts = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let gap = crate::zones::ZoneLayer::new(
            vec![
                vec![[2.8, -1.0], [3.2, -1.0], [3.2, 1.86], [2.8, 1.86]],
                vec![[2.8, 2.16], [3.2, 2.16], [3.2, 5.0], [2.8, 5.0]],
            ],
            0.0,
            3,
        )
        .unwrap();
        let (s, e) = ((0.5, 2.0), (5.5, 2.0));
        let mut painted = g.clone();
        gap.paint(&mut painted);
        assert!(plan_turning(&costmap(&painted, &thin), s, e, &opts, &t).is_ok());
        assert_eq!(
            plan_with_zones(&g, &thin, s, e, &opts, &t, Some(&gap)),
            Err(PlanError::RouteBlockedByKeepout)
        );
        // On the start's heading along the first segment: a box facing the zone's cells (from y
        // 2.40) 0.02 m short of them (nose 0.3507), sliding along, stays clear; facing along it it
        // is clear too; a segment whose start heading puts the nose over a zone further along is
        // caught.
        let z = zones(vec![vec![[2.0, 2.42], [3.0, 2.42], [3.0, 3.0], [2.0, 3.0]]]);
        let bare = z.bare();
        let bm = bare.rasterise(&g);
        let fp = crate::footprint::REFERENCE_BOX;
        let up = std::f64::consts::FRAC_PI_2;
        let path = [(1.0, 2.40 - 0.3507 - 0.02), (2.5, 2.40 - 0.3507 - 0.02)];
        assert!(!enters_bare(&path, &bare, &bm, &fp, up, g.res));
        assert!(!enters_bare(&path, &bare, &bm, &fp, 0.0, g.res));
        let closer = [(1.0, 2.40 - 0.3507 + 0.01), (2.5, 2.40 - 0.3507 + 0.01)];
        assert!(!enters_bare(&closer, &bare, &bm, &fp, 0.0, g.res));
        assert!(enters_bare(&closer, &bare, &bm, &fp, up, g.res));
    }

    /// `Some` of a layer with no polygons is `None`, result for result.
    #[test]
    fn an_empty_layer_is_no_layer() {
        let g = floor();
        let empty = crate::zones::ZoneLayer::new(vec![], 0.1, 1).unwrap();
        let mut walled = g.clone();
        wall_x(&mut walled, 60, 0..80);
        let opts = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let boxed = box_opts();
        let cases = [
            (&g, (0.5, 2.0), (5.5, 2.0), opts),
            (&walled, (0.5, 2.0), (5.5, 2.0), opts),
            (&g, (0.5, 2.0), (3.0, 2.0), boxed),
            (&g, (-1.0, 2.0), (3.0, 2.0), opts),
            (&g, (0.5, 2.0), (30.0, 2.0), opts),
        ];
        for (grid, s, e, o) in cases {
            for t in [still(0.0, 0.0), still(std::f64::consts::PI, 1.0)] {
                assert_eq!(
                    plan_with_zones(grid, &params(), s, e, &o, &t, Some(&empty)),
                    plan_with_zones(grid, &params(), s, e, &o, &t, None),
                    "{s:?} -> {e:?}"
                );
            }
        }
    }

    /// The [`Planner`] trait's three A* wrappers return what the functions they wrap do, plan
    /// or refusal: open floor, a wall across it, a zone on the way, a goal off the grid.
    #[test]
    fn the_planner_trait_plans_what_the_free_functions_do() {
        let pose = |(x_m, y_m): (f64, f64), theta_rad| Pose2 {
            x_m,
            y_m,
            theta_rad,
        };
        let g = floor();
        let mut walled = g.clone();
        wall_x(&mut walled, 60, 0..80);
        let layer = zones(vec![square()]);
        let follow = FollowParams::default();
        let mut planned = 0;
        for grid in [&g, &walled] {
            let cost = costmap(grid, &params());
            for (s, e) in [((0.5, 2.0), (5.5, 2.0)), ((0.5, 2.0), (30.0, 2.0))] {
                for opts in [
                    PlanOpts {
                        footprint: FP,
                        ..PlanOpts::default()
                    },
                    box_opts(),
                ] {
                    let (from, to) = (pose(s, std::f64::consts::PI), pose(e, 1.0));
                    let t = Turns::rpp(&follow, 0.2, from.theta_rad, to.theta_rad);
                    let raw = AStar { opts }.plan(&cost, from, to);
                    assert_eq!(raw, plan(&cost, s, e, &opts));
                    let mut turning = TurningAStar {
                        opts,
                        follow,
                        v_max: 0.2,
                    };
                    let turned = turning.plan(&cost, from, to);
                    assert_eq!(turned, plan_turning(&cost, s, e, &opts, &t));
                    for zones in [None, Some(layer.clone())] {
                        let want =
                            plan_with_zones(grid, &params(), s, e, &opts, &t, zones.as_ref());
                        let mut zoned = ZonedAStar {
                            turning,
                            cost: params(),
                            zones,
                        };
                        assert_eq!(zoned.plan(grid, from, to), want);
                    }
                    planned += usize::from(turned.is_ok());
                }
            }
        }
        assert!(planned > 0, "at least one case must plan");
    }
}
