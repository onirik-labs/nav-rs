//! The explorer in closed loop: two rooms and a low box that the range sensor looks over, on
//! nothing but the floor a camera has seen.

mod common;

use common::{LIMITS, pose};
use nav_rs::cells::{GRID_UNKNOWN, is_occupied};
use nav_rs::costmap::{CostParams, UnknownPolicy, costmap};
use nav_rs::explore::{
    Cone, End, Explorer, ExplorerParams, FloorCell, Frontiers, Known, Sight, Step, Strategy, Views,
};
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::guard::GuardParams;
use nav_rs::planner::{PlanOpts, Turns, plan_turning};
use nav_rs::sim::{Rect, Sim, SimParams, room};
use nav_rs::{Grid, Pose2};

/// A 5 m square, a wall with a door in it.
const WALLS: [Rect; 6] = [
    (-2.5, -2.5, 2.5, -2.4),
    (-2.5, 2.4, 2.5, 2.5),
    (-2.5, -2.5, -2.4, 2.5),
    (2.4, -2.5, 2.5, 2.5),
    (0.2, -2.5, 0.3, -0.8),
    (0.2, 0.8, 0.3, 2.5),
];
const LOW: Rect = (1.0, 1.2, 1.5, 1.6);
const CAMERA: Cone = Cone {
    ahead_m: 0.2,
    near_m: 0.4,
    far_m: 1.8,
    half_angle_rad: 0.7,
};
const LIDAR: Cone = Cone {
    ahead_m: 0.0,
    near_m: 0.0,
    far_m: 6.0,
    half_angle_rad: std::f64::consts::PI,
};

/// What both sensors show from `q`.
fn look(map: &mut Grid<FloorCell>, walls: &Grid<i8>, truth: &Grid<i8>, q: Pose2) {
    LIDAR.look(
        walls,
        q,
        |i| is_occupied(walls.data[i]),
        |i| map.data[i].range = walls.data[i],
    );
    CAMERA.look(
        truth,
        q,
        |i| is_occupied(truth.data[i]),
        |i| {
            map.data[i].sight = if is_occupied(truth.data[i]) {
                Sight::Obstacle
            } else {
                Sight::Floor
            }
        },
    );
}

/// The share of the open floor seen, the ticks in contact and the end.
fn explore(strategy: impl Strategy, max_s: f64) -> (f64, usize, End) {
    let walls = room(5.0, 0.05, &WALLS);
    let truth = room(5.0, 0.05, &[&WALLS[..], &[LOW]].concat());
    let start = pose(-1.2, 0.0, 90.0);
    let mut map = Grid::new(
        walls.origin_x,
        walls.origin_y,
        walls.res,
        walls.width,
        walls.height,
        FloorCell::default(),
    );
    // Where somebody has driven it to begin with.
    for i in 0..map.data.len() {
        let (x, y) = map.center(i % map.width, i / map.width);
        map.data[i].driven = (x - start.x_m).hypot(y - start.y_m) < 0.8;
    }
    look(&mut map, &walls, &truth, start);
    let mut known = Known::new(&map, 0.10);

    let cost = CostParams {
        unknown_policy: UnknownPolicy::Forbid,
        ..CostParams::default()
    };
    let params = SimParams {
        footprint: REFERENCE_BOX,
        limits: LIMITS,
        cost,
        guard: GuardParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..GuardParams::default()
        },
        ..SimParams::default()
    };
    let opts = PlanOpts::default();
    let follow = nav_rs::follow::FollowParams::default();
    let mut sim = Sim::new(known.floor().clone(), start, params).unwrap();
    sim.set_truth(truth.clone());
    let mut explorer = Explorer::new(
        ExplorerParams {
            clearance_m: REFERENCE_BOX.circumscribed_m(),
            v_mps: LIMITS.v_max,
            w_radps: LIMITS.w_max,
            max_s,
            ..ExplorerParams::default()
        },
        strategy,
    )
    .unwrap();
    let (mut contacts, mut ticks) = (0, 0u64);
    let end = loop {
        if ticks.is_multiple_of(10) || !sim.state().is_active() {
            look(&mut map, &walls, &truth, sim.pose());
            known = Known::new(&map, 0.10);
            sim.set_world(known.floor().clone());
            let costs = std::cell::OnceCell::new();
            let now_ns = (sim.time_s() * 1e9) as u64;
            let active = sim.state().is_active();
            let step = explorer.step(now_ns, sim.pose(), active, &known, |a, b| {
                plan_turning(
                    costs.get_or_init(|| costmap(known.floor(), &cost)),
                    (a.x_m, a.y_m),
                    (b.x_m, b.y_m),
                    &opts,
                    &Turns::rpp(&follow, LIMITS.v_max, a.theta_rad, b.theta_rad),
                )
                .ok()
            });
            match step {
                // A goal the planner refuses ends at once, and is not offered again.
                Step::Go(goal) => drop(sim.set_goal(goal)),
                Step::Done(end) => break end,
                _ => {}
            }
        }
        contacts += usize::from(sim.step().contact);
        ticks += 1;
    };
    let open = |i: &usize| !is_occupied(truth.data[*i]) && truth.data[*i] != GRID_UNKNOWN;
    let floor: Vec<usize> = (0..truth.data.len()).filter(open).collect();
    let seen = floor.iter().filter(|&&i| map.data[i].sight == Sight::Floor);
    (seen.count() as f64 / floor.len() as f64, contacts, end)
}

#[test]
fn views_see_both_rooms_and_touch_nothing() {
    let (seen, contacts, end) = explore(Views::new(CAMERA).unwrap(), 600.0);
    assert_eq!((contacts, end), (0, End::NothingLeft), "{seen}");
    assert!(seen > 0.85, "{seen}");
}

#[test]
fn frontiers_touch_nothing_and_get_through_the_door() {
    let (seen, contacts, _) = explore(Frontiers::default(), 600.0);
    assert_eq!(contacts, 0, "{seen}");
    assert!(seen > 0.6, "{seen}");
}

#[test]
fn a_budget_ends_it_early() {
    let (seen, contacts, end) = explore(Views::new(CAMERA).unwrap(), 20.0);
    assert_eq!((contacts, end), (0, End::MaxTime), "{seen}");
}
