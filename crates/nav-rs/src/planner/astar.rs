//! Plain A*: the search through cell centres, the box footprint check it shares, the goal snap
//! and the string-pull.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::Grid;
use crate::costmap::{LETHAL, MAX_NON_INSCRIBED, centre_blocked, nearest_lethal_m};
use crate::footprint::{Footprint, Pressed};

use super::check::{box_hits, escape_ok, segment_box_clear, segment_cells};
use super::{PlanError, PlanOpts, clear};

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

/// The nearest clear cell to `(gx, gy)` within `tol` metres, by distance to the goal POINT.
pub(super) fn snap_goal(cost: &Grid<u8>, gx: f64, gy: f64, tol: f64) -> Option<(usize, usize)> {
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
            if best.is_none_or(|(bd, ..)| d < bd) {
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
    let goal_cell = cost.cell_of(goal.0, goal.1).ok_or(PlanError::GoalOffGrid)?;
    if centre_blocked(cost.at(sx, sy)) {
        return Err(PlanError::StartInLethal);
    }
    let mut boxes = BoxCheck::new(cost, opts.footprint);
    let (gx, gy) =
        snap_goal(cost, goal.0, goal.1, opts.goal_tolerance_m).ok_or(PlanError::GoalInLethal)?;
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

/// String-pull: replace runs of points with straight segments that stay clear and either cross no cell
/// costlier than the run they replace, or cost no more than it as [`plan`] counts it with the default
/// weight of [`PlanOpts`]. The first keeps a shortcut from hugging what A* stayed off; the second
/// takes the search's 45 degree steps out along a slope of cost. A box outline must clear every
/// sample of a shortcut at its own heading.
pub fn simplify(path: &[(f64, f64)], cost: &Grid<u8>, fp: &Footprint) -> Vec<(f64, f64)> {
    pull(path, cost, fp, PlanOpts::default().cost_weight)
}

/// What driving `a -> b` costs, the mean multiplier over the samples by the length, and its
/// costliest cell; `None` where the centre may not go.
pub(super) fn price(
    cost: &Grid<u8>,
    cost_weight: f64,
    a: (f64, f64),
    b: (f64, f64),
) -> Option<(f64, u8)> {
    let (mut sum, mut n, mut most) = (0.0, 0.0, 0);
    for c in segment_cells(cost, a, b).flatten() {
        if !clear(c) {
            return None;
        }
        sum += 1.0 + cost_weight * f64::from(c) / f64::from(MAX_NON_INSCRIBED);
        n += 1.0;
        most = most.max(c);
    }
    let len = (b.0 - a.0).hypot(b.1 - a.1);
    Some((if n > 0.0 { len * sum / n } else { len }, most))
}

/// [`simplify`] with the weight that the path was searched with.
pub(super) fn pull(
    path: &[(f64, f64)],
    cost: &Grid<u8>,
    fp: &Footprint,
    cost_weight: f64,
) -> Vec<(f64, f64)> {
    if path.len() <= 2 {
        return path.to_vec();
    }
    let price = |a, b| price(cost, cost_weight, a, b);
    // A step that may not be judged, as from a start pressed to a wall, joins no run.
    let steps: Vec<Option<(f64, u8)>> = path.windows(2).map(|s| price(s[0], s[1])).collect();
    let mut out = vec![path[0]];
    let mut i = 0;
    while i < path.len() - 1 {
        let mut run = steps[i];
        let mut best = i + 1;
        for j in i + 2..path.len() {
            run = run
                .zip(steps[j - 1])
                .map(|(a, b)| (a.0 + b.0, a.1.max(b.1)));
            let Some(run) = run else { break };
            if price(path[i], path[j]).is_some_and(|p| p.1 <= run.1 || p.0 <= run.0 + 1e-9)
                && segment_box_clear(cost, fp, path[i], path[j])
            {
                best = j;
            }
        }
        out.push(path[best]);
        i = best;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::fixtures::*;
    use super::super::{first_blocked, plan_valid};
    use super::*;

    use crate::costmap::{CostParams, INSCRIBED, costmap};
    use crate::test_support::OCC;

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
                g.data[y * 80 + x] = crate::cells::GRID_UNKNOWN;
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
                g.data[y * 80 + x] = crate::cells::GRID_UNKNOWN;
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
    fn a_straight_corridor_simplifies_to_its_two_ends() {
        let c = costmap(&room(), &params());
        let p = plan(&c, (0.5, 1.0), (3.5, 1.0), &PlanOpts::default()).unwrap();
        assert!(p.len() > 10);
        assert_eq!(simplify(&p, &c, &FP), vec![(0.5, 1.0), (3.5, 1.0)]);
    }

    fn is_straight(p: &[(f64, f64)]) -> bool {
        p.len() == 2
    }

    /// Cost by `of(x, y)` over 4 m by 2 m.
    fn slope(of: impl Fn(f64, f64) -> u8) -> Grid<u8> {
        let mut c = Grid::new(0.0, 0.0, 0.05, 80, 40, 0);
        for i in 0..c.data.len() {
            let (x, y) = c.center(i % c.width, i / c.width);
            c.data[i] = of(x, y);
        }
        c
    }

    /// The search goes along a slope of cost in steps of 45 degrees. The line across dips into a cell
    /// a little costlier than any of the run, and still costs less.
    #[test]
    fn a_bowed_run_on_a_cost_slope_pulls_straight_when_the_line_costs_no_more() {
        let c = slope(|x, y| 90 + 3 * u8::from((x - 2.0).abs() < 0.5 && y < 1.2));
        let bow = [(0.5, 1.0), (1.0, 1.5), (3.0, 1.5), (3.5, 1.0)];
        assert!(is_straight(&simplify(&bow, &c, &FP)));
    }

    #[test]
    fn a_pull_does_not_cross_what_its_run_went_round() {
        // A costly patch in the middle, and a run round it.
        let c = slope(|x, y| {
            if (x - 2.0).hypot(y - 0.8) < 0.4 {
                200
            } else {
                0
            }
        });
        let round = [(0.5, 0.8), (1.5, 1.3), (2.5, 1.3), (3.5, 0.8)];
        assert!(!is_straight(&simplify(&round, &c, &FP)));
        // To a base that minds cost less the way through is the cheaper one.
        assert!(is_straight(&pull(&round, &c, &FP, 0.01)));
    }

    /// The nearest points of a run may lie behind a patch that a later one can be seen past.
    #[test]
    fn a_point_in_sight_past_one_that_is_not_is_taken() {
        let c = slope(|x, y| {
            if (x - 1.0).abs() < 0.1 && y > 1.1 {
                LETHAL
            } else {
                0
            }
        });
        let run = [(0.5, 1.0), (1.3, 1.0), (1.3, 1.6), (3.5, 1.0)];
        assert!(is_straight(&simplify(&run, &c, &FP)));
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

    /// The string-pull keeps a detour whose shortcut would put the box's side on a speck, though by
    /// the length, with no weight on cost, the shortcut is the cheaper one.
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
            pull(&path, &c, &tiny, 0.0),
            vec![path[0], path[2]],
            "the length alone takes it"
        );
        assert_eq!(pull(&path, &c, &bx, 0.0), path.to_vec());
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
}
