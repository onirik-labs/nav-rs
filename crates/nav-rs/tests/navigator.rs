//! The simulator run through the navigator: the same ticks as the plain loop where nothing
//! blocks the way, and what each recovery does where something does.

mod common;

use std::time::Duration;

use common::{LIMITS, pose};
use nav_rs::controller::ControllerSpec;
use nav_rs::costmap::{CostParams, UnknownPolicy};
use nav_rs::follow::{FollowParams, Limits};
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::guard::{GuardParams, Verdict};
use nav_rs::mppi::MppiParams;
use nav_rs::navigator::{BlockCause, NavigatorParams, OnBlock, ResolveError};
use nav_rs::sim::{Rect, Sim, SimParams, room};
use nav_rs::state::{AbortReason, Choice, NavState};
use nav_rs::{Grid, Pose2};

fn rpp() -> ControllerSpec {
    ControllerSpec::Rpp(FollowParams {
        xy_tol_m: 0.05,
        ..FollowParams::default()
    })
}

/// MPPI with no time budget and one thread: a run is the same on any machine.
fn mppi() -> ControllerSpec {
    ControllerSpec::Mppi {
        follow: FollowParams {
            xy_tol_m: 0.05,
            ..FollowParams::default()
        },
        mppi: MppiParams {
            budget: Duration::MAX,
            threads: 1,
            ..MppiParams::default()
        },
    }
}

/// The reference box, unknown space forbidden to the costmap and the guard.
fn shared(controller: ControllerSpec, limits: Limits) -> SimParams {
    SimParams {
        footprint: REFERENCE_BOX,
        limits,
        cost: CostParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..CostParams::default()
        },
        guard: GuardParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..GuardParams::default()
        },
        controller,
        ..SimParams::default()
    }
}

fn navigated(p: SimParams, on_block: OnBlock) -> SimParams {
    SimParams {
        navigator: Some(NavigatorParams {
            on_block,
            ..NavigatorParams::default()
        }),
        ..p
    }
}

/// What a run did.
#[derive(Debug, Default)]
struct Run {
    ticks: u64,
    stops: usize,
    contacts: usize,
    replans: usize,
}

/// Step `sim` until the goal ends or `max_ticks` ran; `world_at` swaps the world at a tick.
fn run(sim: &mut Sim, max_ticks: u64, world_at: Option<(u64, &Grid<i8>)>) -> Run {
    let mut r = Run::default();
    for n in 0..max_ticks {
        if let Some((at, w)) = world_at
            && n == at
        {
            sim.set_world(w.clone());
        }
        if !sim.state().is_active() {
            break;
        }
        let t = sim.step();
        r.ticks += 1;
        r.stops += usize::from(matches!(t.verdict, Verdict::Stopped(_)));
        r.contacts += usize::from(t.contact);
        r.replans += usize::from(t.replanned);
    }
    r
}

#[test]
fn the_navigator_drives_the_ticks_the_plain_loop_drives() {
    let default_with = |c| SimParams {
        controller: c,
        ..SimParams::default()
    };
    let walled = room(8.0, 0.05, &[(0.6, -1.5, 3.0, 0.8)]);
    for (name, c) in [("rpp", rpp()), ("mppi", mppi())] {
        let cases: [(&str, SimParams, Grid<i8>, Pose2, Pose2); 3] = [
            (
                "default",
                default_with(c),
                room(6.0, 0.05, &[]),
                pose(0.0, 0.0, 0.0),
                pose(2.0, 1.0, 90.0),
            ),
            (
                "open",
                shared(c, LIMITS),
                room(8.0, 0.05, &[]),
                pose(-1.8, 0.0, 0.0),
                pose(1.8, 0.0, 0.0),
            ),
            (
                "walled",
                shared(c, LIMITS),
                walled.clone(),
                pose(0.0, 0.0, 90.0),
                pose(2.0, 1.6, 0.0),
            ),
        ];
        for (scene, p, world, start, goal) in cases {
            let mut plain = Sim::new(world.clone(), start, p).unwrap();
            let mut nav = Sim::new(world, start, navigated(p, OnBlock::Recover)).unwrap();
            plain.set_goal(goal).unwrap();
            nav.set_goal(goal).unwrap();
            assert_eq!(nav.path(), plain.path(), "{name} {scene}: first plan");
            let mut n = 0;
            while plain.state().is_active() && n < 4000 {
                let (a, b) = (plain.step(), nav.step());
                assert_eq!(a, b, "{name} {scene}: tick {n}");
                n += 1;
            }
            assert_eq!(plain.state(), NavState::Succeeded, "{name} {scene}");
            assert_eq!(nav.state(), NavState::Succeeded, "{name} {scene}");
        }
    }
}

/// The open 8 m room, the base on the left facing the goal on the right.
fn open_room() -> (Grid<i8>, Pose2, Pose2) {
    (
        room(8.0, 0.05, &[]),
        pose(-1.8, 0.0, 0.0),
        pose(1.8, 0.0, 0.0),
    )
}

#[test]
fn a_box_on_the_path_is_planned_round() {
    let (world, start, goal) = open_room();
    let boxed = room(8.0, 0.05, &[(0.4, -0.3, 0.8, 0.3)]);
    for (name, c) in [("rpp", rpp()), ("mppi", mppi())] {
        let p = navigated(shared(c, LIMITS), OnBlock::Recover);
        let mut sim = Sim::new(world.clone(), start, p).unwrap();
        sim.set_goal(goal).unwrap();
        let r = run(&mut sim, 2000, Some((80, &boxed)));
        eprintln!("{name}: {:?} {r:?}", sim.state());
        assert_eq!(sim.state(), NavState::Succeeded, "{name}: {r:?}");
        assert!(r.replans >= 1, "{name}: {r:?}");
        assert_eq!(r.contacts, 0, "{name}");
    }
}

/// A wall across the whole room at x 0.6..0.7, from tick 60.
fn walled_off() -> Grid<i8> {
    room(8.0, 0.05, &[(0.6, -4.0, 0.7, 4.0)])
}

#[test]
fn the_plain_loop_stands_against_a_wall_across_the_way() {
    let (world, start, goal) = open_room();
    let mut sim = Sim::new(world, start, shared(rpp(), LIMITS)).unwrap();
    sim.set_goal(goal).unwrap();
    let r = run(&mut sim, 600, Some((60, &walled_off())));
    assert_eq!(sim.state(), NavState::Following, "{r:?}");
    assert!(r.stops > 100, "{r:?}");
    assert_eq!(r.contacts, 0);
}

/// Pins that the block timeout ends the goal: a wall across the way ends it `Aborted(Blocked)`
/// with the base parked. `a_parked_block_ends_the_goal_blocked_under_recover` (unit) pins the same in the
/// navigator alone.
#[test]
fn a_wall_across_the_way_ends_the_goal_blocked_with_the_base_parked() {
    let (world, start, goal) = open_room();
    for (name, c) in [("rpp", rpp()), ("mppi", mppi())] {
        let p = navigated(shared(c, LIMITS), OnBlock::Recover);
        let mut sim = Sim::new(world.clone(), start, p).unwrap();
        sim.set_goal(goal).unwrap();
        let r = run(&mut sim, 400, Some((60, &walled_off())));
        eprintln!("{name}: {:?} {r:?}", sim.state());
        assert_eq!(
            sim.state(),
            NavState::Aborted(AbortReason::Blocked),
            "{name}: {r:?}"
        );
        assert_eq!(r.contacts, 0, "{name}");
        if name == "rpp" {
            assert!(r.stops < 10, "{name}: it parks, {r:?}");
        }
    }
}

#[test]
fn a_wall_across_the_way_is_reported_and_answered_under_ask() {
    let (world, start, goal) = open_room();
    let p = navigated(shared(rpp(), LIMITS), OnBlock::Ask);
    let mut sim = Sim::new(world, start, p).unwrap();
    sim.set_goal(goal).unwrap();
    let wall = walled_off();
    let mut n = 0;
    while sim.state() != NavState::Blocked && n < 120 {
        if n == 60 {
            sim.set_world(wall.clone());
        }
        sim.step();
        n += 1;
    }
    assert_eq!(sim.state(), NavState::Blocked, "after {n} ticks");
    let report = sim.report().expect("a report").clone();
    assert_eq!(report.cause, BlockCause::PathBlocked);
    let choices: Vec<Choice> = report.options.iter().map(|o| o.choice).collect();
    assert_eq!(
        choices,
        [
            Choice::Reroute,
            Choice::Wait,
            Choice::ResumeGoal,
            Choice::GiveUp
        ]
    );
    assert!(!report.options[0].feasible, "{report:?}");
    assert_eq!(
        sim.resolve(report.seq + 1, Choice::GiveUp),
        Err(ResolveError::Stale {
            current: report.seq
        })
    );
    assert_eq!(sim.resolve(report.seq, Choice::GiveUp), Ok(()));
    assert_eq!(sim.state(), NavState::Aborted(AbortReason::GivenUp));
    assert!(sim.report().is_none());
}

const CLUTTER: [Rect; 5] = [
    (-1.9, -3.4, -1.5, -1.4),
    (-0.6, -0.9, 0.0, 0.7),
    (0.9, -2.2, 1.4, -0.3),
    (1.2, 1.1, 2.6, 1.5),
    (-2.6, 0.9, -1.2, 1.3),
];

#[test]
fn a_cluttered_room_holds_rpp_and_mppi_goes_round() {
    let world = room(8.0, 0.05, &CLUTTER);
    let (start, goal) = (pose(-3.0, -2.6, 0.0), pose(3.0, 2.6, 0.0));
    let at = |c, nav: Option<OnBlock>| {
        let p = shared(c, Limits::default());
        let p = match nav {
            Some(on) => navigated(p, on),
            None => p,
        };
        let mut sim = Sim::new(world.clone(), start, p).unwrap();
        sim.set_goal(goal).unwrap();
        sim
    };
    // The plain loop: MPPI goes round, RPP stands where the guard holds it.
    let mut sim = at(mppi(), None);
    let r = run(&mut sim, 1200, None);
    assert_eq!(sim.state(), NavState::Succeeded, "plain mppi: {r:?}");
    assert_eq!(r.contacts, 0);
    let mut sim = at(rpp(), None);
    let r = run(&mut sim, 2400, None);
    assert_eq!(sim.state(), NavState::Following, "plain rpp: {r:?}");
    assert!(r.stops > 1000, "plain rpp: {r:?}");
    assert_eq!(r.contacts, 0);
    let q = sim.pose();
    assert!(
        (q.x_m + 1.23).hypot(q.y_m - 0.45) < 0.3,
        "plain rpp held at {q:?}"
    );
    // The navigator ends RPP's goal.
    let mut sim = at(rpp(), Some(OnBlock::Recover));
    let r = run(&mut sim, 1200, None);
    eprintln!("navigated rpp, recover: {:?} {r:?}", sim.state());
    assert_eq!(
        sim.state(),
        NavState::Aborted(AbortReason::GuardHeld),
        "{r:?}"
    );
    assert_eq!(r.contacts, 0);
    let mut sim = at(rpp(), Some(OnBlock::Ask));
    let r = run(&mut sim, 1200, None);
    eprintln!(
        "navigated rpp, ask: {:?} {:?} {r:?}",
        sim.state(),
        sim.report().map(|x| x.cause)
    );
    assert!(
        sim.state() == NavState::Succeeded
            || (sim.state() == NavState::Blocked
                && matches!(
                    sim.report().map(|x| x.cause),
                    Some(BlockCause::GuardHeld(_))
                )),
        "{:?} {r:?}",
        sim.state()
    );
}

/// Two rooms joined by a door, the east one half split by a short wall, with outer walls.
const TWO_ROOMS: [Rect; 7] = [
    (-0.1, -4.0, 0.1, -1.2),
    (-0.1, 0.4, 0.1, 4.0),
    (0.1, 1.0, 2.2, 1.1),
    (-4.0, -4.0, 4.0, -3.9),
    (-4.0, 3.9, 4.0, 4.0),
    (-4.0, -4.0, -3.9, 4.0),
    (3.9, -4.0, 4.0, 4.0),
];

/// Whether the centre of cell `(ix, iy)` is in line of sight from `(x, y)`: the segment, sampled
/// every half cell, crosses no occupied cell but the target.
fn in_sight(truth: &Grid<i8>, x: f64, y: f64, ix: usize, iy: usize) -> bool {
    let (px, py) = truth.center(ix, iy);
    let d = (px - x).hypot(py - y);
    let steps = (d / (truth.res * 0.5)).ceil().max(1.0) as usize;
    (1..steps).all(|k| {
        let t = k as f64 / steps as f64;
        match truth.cell_of(x + t * (px - x), y + t * (py - y)) {
            Some(c) => c == (ix, iy) || truth.at(c.0, c.1) <= 0,
            None => true,
        }
    })
}

/// Copy into `known` every unknown cell of `truth` within `r` of `(x, y)` in line of sight. The
/// number of cells newly known.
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
            if (px - x).hypot(py - y) > r {
                continue;
            }
            let i = iy * truth.width + ix;
            if known.data[i] == nav_core::cells::GRID_UNKNOWN && in_sight(truth, x, y, ix, iy) {
                known.data[i] = truth.data[i];
                new += 1;
            }
        }
    }
    new
}

fn free_coverage(truth: &Grid<i8>, known: &Grid<i8>) -> f64 {
    let free = truth.data.iter().filter(|&&v| v <= 0).count();
    let seen = known
        .data
        .iter()
        .filter(|&&v| v != nav_core::cells::GRID_UNKNOWN && v <= 0)
        .count();
    seen as f64 / free as f64
}

/// What a frontier run did.
#[derive(Debug)]
struct Explored {
    ticks: u64,
    goals: usize,
    coverage: f64,
    contacts: usize,
    /// Goals set within `reached_m` of the base.
    goals_on_the_base: usize,
    /// No goal left to set.
    done: bool,
}

/// The frontier loop at a 1.5 m sight: `remedy` picks goals with `next_goals` and a skip list,
/// otherwise the nearest frontier's own goal is set.
fn explore(remedy: bool, max_ticks: u64) -> Explored {
    use nav_rs::explore::{frontiers, next_goals};
    const SIGHT_M: f64 = 1.5;
    const REACHED_M: f64 = 0.25;
    let truth = room(8.0, 0.05, &TWO_ROOMS);
    let mut known = Grid::new(
        truth.origin_x,
        truth.origin_y,
        truth.res,
        truth.width,
        truth.height,
        nav_core::cells::GRID_UNKNOWN,
    );
    let start = pose(-2.5, -2.0, 90.0);
    reveal(&truth, &mut known, start.x_m, start.y_m, SIGHT_M);
    let p = shared(rpp(), Limits::default());
    let mut sim = Sim::new(known.clone(), start, p).unwrap();
    let mut e = Explored {
        ticks: 0,
        goals: 0,
        coverage: 0.0,
        contacts: 0,
        goals_on_the_base: 0,
        done: false,
    };
    let (mut goal_ticks, mut revealed) = (0u64, 0usize);
    let mut skip: Vec<(f64, f64)> = Vec::new();
    let mut current: Option<Pose2> = None;
    while e.ticks < max_ticks {
        if !sim.state().is_active() {
            if let Some(g) = current.take()
                && revealed == 0
            {
                skip.push((g.x_m, g.y_m));
            }
            sim.set_world(known.clone());
            let at = sim.pose();
            let offered: Vec<Pose2> = if remedy {
                next_goals(&known, at, 0.5, 8, REACHED_M, &skip)
            } else {
                frontiers(&known, at, 0.5, 8)
                    .first()
                    .map(|f| f.goal)
                    .into_iter()
                    .collect()
            };
            let Some(g) = offered.into_iter().find(|&g| sim.set_goal(g).is_ok()) else {
                e.done = true;
                break;
            };
            e.goals += 1;
            e.goals_on_the_base += usize::from((g.x_m - at.x_m).hypot(g.y_m - at.y_m) <= REACHED_M);
            current = Some(g);
            goal_ticks = 0;
            revealed = 0;
        }
        let t = sim.step();
        e.ticks += 1;
        goal_ticks += 1;
        e.contacts += usize::from(t.contact);
        let q = sim.pose();
        let new = reveal(&truth, &mut known, q.x_m, q.y_m, SIGHT_M);
        revealed += new;
        if new > 0 && e.ticks.is_multiple_of(10) {
            sim.set_world(known.clone());
        }
        if goal_ticks > 1200 {
            sim.cancel();
        }
    }
    e.coverage = free_coverage(&truth, &known);
    e
}

#[test]
fn a_short_sight_explores_without_resetting_one_goal() {
    let e = explore(true, 1000);
    assert!(e.goals <= 8, "{e:?}");
    assert!(e.coverage >= 0.22, "{e:?}");
    assert_eq!(e.contacts, 0, "{e:?}");
    assert_eq!(e.goals_on_the_base, 0, "{e:?}");
    // The nearest frontier's own goal: set again and again where the base stands.
    let e = explore(false, 1000);
    assert!(e.goals > 500, "{e:?}");
    assert!(e.coverage < 0.15, "{e:?}");
}

#[test]
#[ignore = "a long run: cargo test --release -- --ignored"]
fn a_short_sight_explores_both_rooms() {
    let e = explore(true, 9000);
    assert!(e.done, "{e:?}");
    assert!(e.coverage >= 0.99, "{e:?}");
    assert_eq!(e.contacts, 0, "{e:?}");
    assert!(e.goals <= 60, "{e:?}");
}

#[test]
fn a_room_is_mapped_from_scans() {
    use nav_rs::mapping::{Mapper, MapperParams};
    use nav_rs::sim::RangeSensor;
    let truth = room(8.0, 0.05, &TWO_ROOMS);
    let mut mapper = Mapper::new(
        truth.origin_x,
        truth.origin_y,
        truth.res,
        truth.width,
        truth.height,
        MapperParams::default(),
    )
    .unwrap();
    // The stack drives on what it has mapped; the sensor and contacts read the truth.
    let p = SimParams {
        footprint: REFERENCE_BOX,
        controller: rpp(),
        sensor: RangeSensor {
            noise_m: 0.01,
            ..RangeSensor::default()
        },
        ..SimParams::default()
    };
    let tour = [
        pose(-2.5, -2.0, 90.0),
        pose(-2.0, 2.5, 0.0),
        pose(2.0, -2.0, 0.0),
        pose(3.0, 2.5, 90.0),
    ];
    let mut sim = Sim::new(mapper.map().clone(), tour[0], p).unwrap();
    sim.set_truth(truth.clone());
    let mut contacts = 0;
    let mut reached = 0;
    for (k, &goal) in tour.iter().enumerate().skip(1) {
        sim.set_world(mapper.map().clone());
        sim.set_goal(goal).unwrap();
        for n in 0..3000u64 {
            let scan = sim.scan();
            mapper.integrate(sim.pose(), &scan);
            if n % 10 == 0 {
                sim.set_world(mapper.map().clone());
            }
            if !sim.state().is_active() {
                break;
            }
            contacts += usize::from(sim.step().contact);
        }
        assert_eq!(sim.state(), NavState::Succeeded, "leg {k}");
        reached += 1;
    }
    assert_eq!(reached, 3);
    assert_eq!(contacts, 0);
    let map = mapper.map();
    let (mut visible, mut read_free) = (0usize, 0usize);
    for iy in 0..truth.height {
        for ix in 0..truth.width {
            let i = iy * truth.width + ix;
            if truth.data[i] > 0 {
                continue;
            }
            let (x, y) = truth.center(ix, iy);
            let seen = tour.iter().any(|t| {
                (x - t.x_m).hypot(y - t.y_m) <= 5.0 && in_sight(&truth, t.x_m, t.y_m, ix, iy)
            });
            if seen {
                visible += 1;
                read_free +=
                    usize::from(map.data[i] < 0 && map.data[i] != nav_core::cells::GRID_UNKNOWN);
            }
            // Farther than 2 cells from a wall: never read occupied.
            let clear = (-2i64..=2).all(|dy| {
                (-2i64..=2).all(|dx| {
                    let (jx, jy) = (ix as i64 + dx, iy as i64 + dy);
                    jx < 0
                        || jy < 0
                        || jx as usize >= truth.width
                        || jy as usize >= truth.height
                        || truth.at(jx as usize, jy as usize) <= 0
                })
            });
            if clear {
                assert!(map.data[i] <= 0, "({x:.2}, {y:.2}) reads occupied");
            }
        }
    }
    let share = read_free as f64 / visible as f64;
    assert!(share >= 0.8, "{read_free} of {visible} read free");
}
