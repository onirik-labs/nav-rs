//! Frontier exploration: a base that sees only what is near it and in line of sight explores two
//! rooms, one frontier goal after another, until no frontier is left. The known grid starts
//! unknown, is revealed round the base as it moves and is handed to the sim (`set_world`), and
//! the next goal is the first reachable one [`explore::next_goals`] offers. A goal that ends
//! without one new cell seen goes on a skip list, so it is not set again. Unknown space is
//! forbidden to the planner and the guard, so the base only drives where it has seen floor.
//!
//! [`explore::next_goals`]: nav_rs::explore::next_goals
//!
//! ```sh
//! cargo run --release -p nav-rs --example explore
//! ```

use nav_core::cells::GRID_UNKNOWN;
use nav_rs::controller::ControllerSpec;
use nav_rs::costmap::{CostParams, UnknownPolicy};
use nav_rs::explore::{frontiers, known_free, nearest_free, next_goals};
use nav_rs::follow::FollowParams;
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::guard::GuardParams;
use nav_rs::sim::{Rect, Sim, SimParams, room};
use nav_rs::{Grid, Pose2};

/// Two rooms joined by a door, the east one half split by a short wall.
const WALLS: [Rect; 7] = [
    (-0.1, -4.0, 0.1, -1.2),
    (-0.1, 0.4, 0.1, 4.0),
    (0.1, 1.0, 2.2, 1.1),
    (-4.0, -4.0, 4.0, -3.9),
    (-4.0, 3.9, 4.0, 4.0),
    (-4.0, -4.0, -3.9, 4.0),
    (3.9, -4.0, 4.0, 4.0),
];
/// How far the base sees, m.
const SIGHT_M: f64 = 2.5;
/// Frontier search: clearance round a goal, m, and the fewest cells a frontier counts with.
const CLEARANCE_M: f64 = 0.5;
const MIN_CELLS: usize = 8;
/// A goal this near the base, or near one that ended with nothing new, is not set.
const REACHED_M: f64 = 0.25;
/// The known grid goes to the sim every this many ticks, when it has grown.
const WORLD_EVERY: u64 = 10;
/// A goal still running after this many ticks is given up.
const GOAL_TICKS: u64 = 1200;
const MAX_TICKS: u64 = 4000;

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

/// The share of `truth`'s free cells that `known` has seen.
fn coverage(truth: &Grid<i8>, known: &Grid<i8>) -> f64 {
    let free = truth.data.iter().filter(|&&v| v <= 0).count();
    let seen = known
        .data
        .iter()
        .filter(|&&v| v != GRID_UNKNOWN && v <= 0)
        .count();
    seen as f64 / free as f64
}

struct Report {
    goals: usize,
    ticks: u64,
    first_coverage: f64,
    coverage: f64,
    contacts: usize,
    frontiers_left: usize,
    /// Goals that ended without a new cell seen, kept off from then on.
    no_gain: usize,
    pose: Pose2,
    /// The nearest point to the room's centre the base could stand on, by the known grid.
    centre_stand: Option<(f64, f64)>,
    stands_known_free: bool,
}

/// Explore for at most `max_ticks` control ticks.
fn run(max_ticks: u64) -> Report {
    let truth = room(8.0, 0.05, &WALLS);
    let mut known = Grid::new(
        truth.origin_x,
        truth.origin_y,
        truth.res,
        truth.width,
        truth.height,
        GRID_UNKNOWN,
    );
    let start = Pose2 {
        x_m: -2.5,
        y_m: -2.0,
        theta_rad: 90f64.to_radians(),
    };
    reveal(&truth, &mut known, start.x_m, start.y_m, SIGHT_M);
    let first_coverage = coverage(&truth, &known);
    let params = SimParams {
        footprint: REFERENCE_BOX,
        cost: CostParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..CostParams::default()
        },
        guard: GuardParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..GuardParams::default()
        },
        controller: ControllerSpec::Rpp(FollowParams::default()),
        ..SimParams::default()
    };
    let mut sim = Sim::new(known.clone(), start, params).expect("valid parameters");

    let (mut goals, mut contacts, mut ticks, mut goal_ticks) = (0, 0, 0u64, 0u64);
    // Cells revealed since the current goal was set.
    let mut revealed = 0usize;
    let mut skip: Vec<(f64, f64)> = Vec::new();
    let mut current: Option<Pose2> = None;
    while ticks < max_ticks {
        if !sim.state().is_active() {
            // A goal that ended without a single new cell would be set again forever.
            if let Some(g) = current.take()
                && revealed == 0
            {
                skip.push((g.x_m, g.y_m));
            }
            sim.set_world(known.clone());
            let offered = next_goals(&known, sim.pose(), CLEARANCE_M, MIN_CELLS, REACHED_M, &skip);
            let Some(g) = offered.into_iter().find(|&g| sim.set_goal(g).is_ok()) else {
                break;
            };
            current = Some(g);
            goals += 1;
            goal_ticks = 0;
            revealed = 0;
        }
        let t = sim.step();
        ticks += 1;
        goal_ticks += 1;
        contacts += usize::from(t.contact);
        let q = sim.pose();
        let new = reveal(&truth, &mut known, q.x_m, q.y_m, SIGHT_M);
        revealed += new;
        if new > 0 && ticks.is_multiple_of(WORLD_EVERY) {
            sim.set_world(known.clone());
        }
        if goal_ticks > GOAL_TICKS {
            sim.cancel();
        }
    }
    let pose = sim.pose();
    let radius = REFERENCE_BOX.circumscribed_m();
    Report {
        goals,
        ticks,
        first_coverage,
        coverage: coverage(&truth, &known),
        contacts,
        frontiers_left: frontiers(&known, pose, CLEARANCE_M, MIN_CELLS).len(),
        no_gain: skip.len(),
        pose,
        centre_stand: nearest_free(&known, 0.0, 0.0, radius, 2.0),
        stands_known_free: known_free(&known, pose.x_m, pose.y_m, REFERENCE_BOX.inscribed_m()),
    }
}

fn main() {
    let r = run(MAX_TICKS);
    println!("goals: {}, ended with nothing new: {}", r.goals, r.no_gain);
    println!("ticks: {}, time_s: {:.2}", r.ticks, r.ticks as f64 * 0.05);
    println!(
        "coverage: {:.1} % of the free floor known (start {:.1} %), frontiers left: {}",
        100.0 * r.coverage,
        100.0 * r.first_coverage,
        r.frontiers_left
    );
    println!(
        "end pose: x {:.2} m, y {:.2} m, on known free floor: {}",
        r.pose.x_m, r.pose.y_m, r.stands_known_free
    );
    match r.centre_stand {
        Some((x, y)) => println!("nearest standable point to the centre: ({x:.2}, {y:.2})"),
        None => println!("nearest standable point to the centre: none within 2 m"),
    }
    println!("contacts: {}", r.contacts);
    assert!(r.coverage >= 0.99, "only {:.3} known", r.coverage);
    assert_eq!(r.contacts, 0);
}

#[cfg(test)]
mod tests {
    #[test]
    fn smoke() {
        let r = super::run(400);
        assert!(r.goals >= 1);
        assert!(r.coverage > r.first_coverage);
        assert_eq!(r.contacts, 0);
    }
}
