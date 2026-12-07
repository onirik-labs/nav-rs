//! `frontiers.gif`: a base that sees only what is near it and in line of sight explores two rooms,
//! one frontier goal after another, until no frontier is left.

use nav_core::cells::GRID_UNKNOWN;
use nav_rs::costmap::costmap;
use nav_rs::explore::frontiers;
use nav_rs::guard::Verdict;
use nav_rs::sim::{Rect, Sim, room};
use nav_rs::{Grid, Pose2};

use super::{Asset, params, rpp};
use crate::canvas::{Canvas, View};
use crate::encode::Gif;
use crate::layers::{self, pose, xy};
use crate::palette::{FLOOR, FRONTIER, RING};

const WALLS: [Rect; 7] = [
    (-0.1, -4.0, 0.1, -1.2),
    (-0.1, 0.4, 0.1, 4.0),
    (0.1, 1.0, 2.2, 1.1),
    (-4.0, -4.0, 4.0, -3.9),
    (-4.0, 3.9, 4.0, 4.0),
    (-4.0, -4.0, -3.9, 4.0),
    (3.9, -4.0, 4.0, 4.0),
];
const VIEW: View = View::new(-4.0, -4.0, 4.0, 4.0);
/// How far the base sees, m.
const SIGHT_M: f64 = 2.5;
/// Frontier search: clearance round a goal, m, and the fewest cells a frontier counts with.
const CLEARANCE_M: f64 = 0.5;
const MIN_CELLS: usize = 8;
/// The known grid goes to the sim every this many ticks, when it has grown.
const WORLD_EVERY: u64 = 10;
/// A goal still running after this many ticks is given up.
const GOAL_TICKS: u64 = 1200;
const MAX_TICKS: u64 = 4000;
const STRIDE: u64 = 20;
const DELAY: u16 = 8;
const HOLD: u16 = 200;

/// Copy into `known` every unknown cell of `truth` within `r` of `(x, y)` whose centre is in line
/// of sight: the segment to it, sampled every half cell, crosses no occupied cell but the target.
/// The number of cells newly known.
fn reveal(truth: &Grid<i8>, known: &mut Grid<i8>, x: f64, y: f64, r: f64) -> usize {
    let n = (r / truth.res).ceil() as i64;
    let Some((cx, cy)) = truth.cell_of(x, y) else {
        return 0;
    };
    let mut new = 0;
    for dy in -n..=n {
        for dx in -n..=n {
            let (ix, iy) = (cx as i64 + dx, cy as i64 + dy);
            if ix < 0 || iy < 0 || ix as usize >= truth.width || iy as usize >= truth.height {
                continue;
            }
            let (ix, iy) = (ix as usize, iy as usize);
            let (px, py) = truth.center(ix, iy);
            let d = (px - x).hypot(py - y);
            if d > r {
                continue;
            }
            let steps = (d / (truth.res * 0.5)).ceil().max(1.0) as usize;
            let seen = (1..steps).all(|k| {
                let t = k as f64 / steps as f64;
                match truth.cell_of(x + t * (px - x), y + t * (py - y)) {
                    Some((sx, sy)) => (sx, sy) == (ix, iy) || truth.at(sx, sy) <= 0,
                    None => true,
                }
            });
            let i = iy * truth.width + ix;
            if seen && known.data[i] == GRID_UNKNOWN {
                known.data[i] = truth.data[i];
                new += 1;
            }
        }
    }
    new
}

/// What a frame shows before its tick's outline goes on: the known grid, the frontiers, the
/// reveal ring, the plan, the trail and the goal.
fn backdrop(sim: &Sim, known: &Grid<i8>, at: Pose2, trail: &[(f64, f64)]) -> Canvas {
    let mut c = Canvas::new(VIEW, 3, FLOOR);
    layers::cost(&mut c, &costmap(known, &sim.params().cost));
    layers::logits(&mut c, known);
    for f in frontiers(known, at, CLEARANCE_M, MIN_CELLS) {
        c.square((f.x, f.y), 7, FRONTIER);
    }
    c.circle(xy(at), SIGHT_M, RING);
    if sim.state().is_active() {
        layers::plan(&mut c, sim.path());
    }
    layers::trail(&mut c, trail);
    if let (true, Some(goal)) = (sim.state().is_active(), sim.goal()) {
        layers::goal(&mut c, goal);
    }
    c
}

pub fn render() -> Asset {
    let truth = room(8.0, 0.05, &WALLS);
    let mut known = Grid::new(
        truth.origin_x,
        truth.origin_y,
        truth.res,
        truth.width,
        truth.height,
        GRID_UNKNOWN,
    );
    let start = pose(-2.5, -2.0, 90.0);
    reveal(&truth, &mut known, start.x_m, start.y_m, SIGHT_M);
    let mut sim = Sim::new(known.clone(), start, params(rpp())).expect("params");

    let mut gif: Option<Gif> = None;
    let mut trail = vec![xy(start)];
    let (mut goals, mut stops, mut contacts) = (0usize, 0usize, 0usize);
    let (mut ticks, mut goal_ticks) = (0u64, 0u64);
    let mut verdict = Verdict::Admit;
    loop {
        if !sim.state().is_active() {
            sim.set_world(known.clone());
            let found = frontiers(&known, sim.pose(), CLEARANCE_M, MIN_CELLS);
            if !found.iter().any(|f| sim.set_goal(f.goal).is_ok()) {
                break;
            }
            goals += 1;
            goal_ticks = 0;
        }
        assert!(
            ticks < MAX_TICKS,
            "frontiers: still exploring after {ticks} ticks"
        );
        let before = sim.pose();
        let frame = ticks
            .is_multiple_of(STRIDE)
            .then(|| backdrop(&sim, &known, before, &trail));
        let t = sim.step();
        verdict = t.verdict;
        ticks += 1;
        goal_ticks += 1;
        stops += usize::from(matches!(t.verdict, Verdict::Stopped(_)));
        contacts += usize::from(t.contact);
        if let Some(mut c) = frame {
            layers::outline(&mut c, before, 2, layers::verdict_colour(t.verdict));
            gif.get_or_insert_with(|| Gif::new(c.width, c.height))
                .push(&c.px, DELAY);
        }
        trail.push(xy(t.pose));
        let q = sim.pose();
        let new = reveal(&truth, &mut known, q.x_m, q.y_m, SIGHT_M);
        if new > 0 && ticks.is_multiple_of(WORLD_EVERY) {
            sim.set_world(known.clone());
        }
        if goal_ticks > GOAL_TICKS {
            sim.cancel();
        }
    }
    let end = sim.pose();
    let mut c = backdrop(&sim, &known, end, &trail);
    layers::outline(&mut c, end, 2, layers::verdict_colour(verdict));
    let mut gif = gif.expect("frontiers: no tick ran");
    gif.push(&c.px, DELAY);

    let left = frontiers(&known, end, CLEARANCE_M, MIN_CELLS).len();
    let free_truth = truth.data.iter().filter(|&&v| v <= 0).count();
    let free_known = known
        .data
        .iter()
        .filter(|&&v| v != GRID_UNKNOWN && v <= 0)
        .count();
    let coverage = free_known as f64 / free_truth as f64;
    assert_eq!(
        left, 0,
        "frontiers: {left} frontiers left after {ticks} ticks"
    );
    assert!(
        coverage >= 0.99,
        "frontiers: only {coverage:.3} of the free floor known"
    );
    assert_eq!(contacts, 0, "frontiers: the base touched a wall");
    let (bytes, frames) = gif.finish(HOLD);
    Asset {
        file: "frontiers.gif",
        bytes,
        width: c.width,
        height: c.height,
        frames,
        note: format!(
            "done after {ticks} ticks, {goals} goals, {:.1} % of the free floor known, {stops} stops, {contacts} contacts",
            100.0 * coverage
        ),
    }
}
