use super::super::fixtures::*;
use super::super::{Turns, plan_turning, plan_valid};
use super::*;

use crate::costmap::{CostParams, LETHAL, costmap};
use crate::footprint::REFERENCE_BOX;
use crate::sim::{Noise, room as walled};
use crate::test_support::pose;

/// A box twice as long as it is wide, most of it ahead of the turn centre: its corner sweeps
/// 0.55 m, and it goes straight through 0.36 m.
const LONG: Footprint = Footprint::Rect {
    x_min_m: -0.21,
    x_max_m: 0.52,
    y_min_m: -0.18,
    y_max_m: 0.18,
};

fn cost_of(g: &Grid<i8>, fp: Footprint) -> Grid<u8> {
    costmap(
        g,
        &CostParams {
            footprint: fp,
            ..CostParams::default()
        },
    )
}

fn planner(fp: Footprint) -> SpinAStar {
    let opts = PlanOpts {
        footprint: fp,
        ..PlanOpts::default()
    };
    SpinAStar::new(opts, Limits::default())
}

/// The path is clear, and so is the guard's sweep of the turn at each of its points, one way
/// round or the other.
fn check(path: &[(f64, f64)], cost: &Grid<u8>, fp: &Footprint, start: Pose2, goal_yaw: f64) {
    assert_eq!(path[0], (start.x_m, start.y_m));
    assert!(plan_valid(path, cost, fp), "{path:?}");
    let mut yaw = start.theta_rad;
    for (i, p) in path.iter().enumerate() {
        if path.get(i + 1) == Some(p) {
            // No leg, so no turn onto one.
            continue;
        }
        let to = match path.get(i + 1) {
            Some(q) => (q.1 - p.1).atan2(q.0 - p.0),
            None if goal_yaw.is_nan() => return,
            None => goal_yaw,
        };
        let clear = wrap(to - yaw).abs() <= LEG_YAW_TOL_RAD + 1e-9
            || both_ways(yaw, to)
                .into_iter()
                .any(|by| arc_hit(fp, cost, p.0, p.1, yaw, by, by).is_none());
        assert!(clear, "the turn at {p:?} from {yaw} to {to}: {path:?}");
        yaw = to;
    }
}

/// A 6 m room with a wall across it, a door in it, and boxes strewn about.
fn cluttered(rnd: &mut Noise) -> Grid<i8> {
    let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
    let mut walls = vec![
        (-3.0, -3.0, 3.0, -2.95),
        (-3.0, 2.95, 3.0, 3.0),
        (-3.0, -3.0, -2.95, 3.0),
        (2.95, -3.0, 3.0, 3.0),
        (-3.0, 0.0, -0.5, 0.05),
        (0.4, 0.0, 3.0, 0.05),
    ];
    for _ in 0..8 {
        let (x, y) = (draw(-3.0, 3.0), draw(-3.0, 3.0));
        walls.push((x, y, x + draw(0.05, 0.5), y + draw(0.05, 0.5)));
    }
    walled(6.0, 0.05, &walls)
}

/// Random starts and goals in cluttered rooms: a plan is clear, turns included, and ends on the
/// goal's heading; a refusal comes with a way to the nearest spot, clear too.
#[test]
fn a_plan_and_the_way_to_the_nearest_spot_are_clear() {
    let mut rnd = Noise::new(11);
    let (mut planned, mut refused) = (0, 0);
    for fp in [REFERENCE_BOX, LONG] {
        let mut p = planner(fp);
        for _ in 0..4 {
            let c = cost_of(&cluttered(&mut rnd), fp);
            let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
            for _ in 0..20 {
                let start = pose(draw(-2.8, 2.8), draw(-2.8, 2.8), draw(-180.0, 180.0));
                let mut goal = pose(draw(-2.8, 2.8), draw(-2.8, 2.8), draw(-180.0, 180.0));
                if draw(0.0, 1.0) < 0.5 {
                    goal.theta_rad = f64::NAN;
                }
                if fp
                    .first_hit(&c, start.x_m, start.y_m, start.theta_rad)
                    .is_some()
                {
                    continue;
                }
                let to = |q: (f64, f64)| (q.0 - goal.x_m).hypot(q.1 - goal.y_m);
                match p.plan_or_nearest(&c, start, goal) {
                    Ok(path) => {
                        planned += 1;
                        check(&path, &c, &fp, start, goal.theta_rad);
                        assert!(to(*path.last().unwrap()) <= p.opts.goal_tolerance_m + 1e-9);
                    }
                    Err(Unreached { error, nearest }) => {
                        refused += 1;
                        let n = nearest.unwrap_or_else(|| panic!("{error:?} from {start:?}"));
                        check(&n.path, &c, &fp, start, f64::NAN);
                        assert!((to(*n.path.last().unwrap()) - n.short_m).abs() < 1e-9);
                    }
                }
            }
        }
    }
    assert!(planned > 40 && refused > 5, "{planned} and {refused}");
}

/// Over random plans: the smoothed path has no more points than the one found, is as clear, and
/// ends on the goal itself in most. On open floor it is the straight line.
#[test]
fn smoothing_only_takes_points_away() {
    let mut rnd = Noise::new(31);
    let (mut fewer, mut exact) = (0, 0);
    let mut p = planner(LONG);
    for _ in 0..4 {
        let c = cost_of(&cluttered(&mut rnd), LONG);
        for _ in 0..15 {
            let mut draw = |r: f64| r * (2.0 * rnd.uniform() - 1.0);
            let start = pose(draw(2.8), draw(2.8), draw(180.0));
            let goal = pose(draw(2.8), draw(2.8), draw(180.0));
            if LONG
                .first_hit(&c, start.x_m, start.y_m, start.theta_rad)
                .is_some()
            {
                continue;
            }
            if let Ok(path) = p.plan(&c, start, goal) {
                if path.len() < 2 {
                    continue;
                }
                let found = &p.work.path;
                check(found, &c, &LONG, start, goal.theta_rad);
                check(&path, &c, &LONG, start, goal.theta_rad);
                assert!(path.len() <= found.len(), "{path:?} for {found:?}");
                fewer += usize::from(path.len() < found.len());
                exact += usize::from(path.last() == Some(&(goal.x_m, goal.y_m)));
            }
        }
    }
    assert!(fewer > 10 && exact > 20, "{fewer} fewer, {exact} exact");
    let c = cost_of(&walled(6.0, 0.05, &[]), LONG);
    let (start, goal) = (pose(-1.51, -0.42, 90.0), pose(1.32, 0.74, 0.0));
    let path = p.plan(&c, start, goal);
    assert_eq!(path, Ok(vec![(-1.51, -0.42), (1.32, 0.74)]));
}

/// A goal inside a thick wall is refused as one, and off the map too; the nearest spot stands
/// beside the wall, at the goal's height.
#[test]
fn a_goal_in_a_wall_is_an_error_with_a_nearest_spot() {
    let c = cost_of(&walled(6.0, 0.05, &[(1.0, -3.0, 3.0, 3.0)]), LONG);
    let mut p = planner(LONG);
    let start = pose(-1.0, 0.0, 180.0);
    for (goal, error) in [
        (pose(1.8, 0.0, 0.0), PlanError::GoalInLethal),
        (pose(9.0, 0.0, 0.0), PlanError::GoalOffGrid),
    ] {
        assert_eq!(p.plan(&c, start, goal), Err(error));
        let u = p.plan_or_nearest(&c, start, goal).unwrap_err();
        assert_eq!(u.error, error);
        let n = u.nearest.expect("a spot");
        check(&n.path, &c, &LONG, start, f64::NAN);
        let end = *n.path.last().unwrap();
        // Alongside the wall, as near as it can turn to.
        assert!(end.0 > 0.7 && end.0 < 0.85 && end.1.abs() < 0.06, "{end:?}");
        assert!((n.short_m - (goal.x_m - end.0).hypot(end.1)).abs() < 1e-9);
    }
}

/// A goal beside the wall in the next room, whose only door is too narrow for the outline with its
/// padding and not for the body: the straight line ends at the wall beside the goal, the way left
/// at the door. With the door walled up no way is left, and it is the straight line again.
#[test]
fn a_place_that_cannot_be_reached_ends_at_the_nearest_spot() {
    let pads = LONG.grown(0.04);
    let wall = [(0.0, -3.0, 0.1, 1.3), (0.0, 1.7, 0.1, 3.0)];
    let c = cost_of(&walled(6.0, 0.05, &wall), pads);
    let (start, goal) = (pose(-1.5, -1.5, 0.0), pose(0.6, -1.5, f64::NAN));
    let end = |p: &mut SpinAStar, c: &Grid<u8>| {
        let u = p.plan_or_nearest(c, start, goal).unwrap_err();
        assert_eq!(u.error, PlanError::NoPath);
        let n = u.nearest.expect("a spot");
        check(&n.path, c, &pads, start, f64::NAN);
        *n.path.last().unwrap()
    };
    let line = end(&mut planner(pads), &c);
    assert!((line.1 + 1.5).abs() < 0.1, "{line:?}");
    let mut by_way = planner(pads).nearest_by_way(0.18);
    let door = end(&mut by_way, &c);
    assert!(door.0 > -0.7 && (door.1 - 1.5).abs() < 0.3, "{door:?}");
    let shut = cost_of(&walled(6.0, 0.05, &[(0.0, -3.0, 0.1, 3.0)]), pads);
    assert_eq!(end(&mut by_way, &shut), end(&mut planner(pads), &shut));
}

/// The goal nearer to the wall than the disc fits, and in that wall a hole of one cell: the disc
/// leaves the goal, but not along the wall to the hole, and the way is the one by the door.
#[test]
fn a_goal_beside_a_wall_is_not_left_through_a_hole_in_it() {
    let wall = [
        (0.0, -3.0, 0.1, -0.2),
        (0.0, -0.14, 0.1, 1.3),
        (0.0, 1.7, 0.1, 3.0),
    ];
    let c = cost_of(&walled(6.0, 0.05, &wall), LONG);
    let mut way = way::Way::default();
    let mut from = |c: &Grid<u8>, x: f64, y: f64, goal| {
        way.flood(c, goal, 0.18);
        let (ix, iy) = c.cell_of(x, y).unwrap();
        way.from(iy * c.width + ix)
    };
    let hole = c.cell_of(0.05, -0.175).unwrap();
    assert!(c.at(hole.0, hole.1) < LETHAL);
    let m = from(&c, -0.5, -1.5, (0.2, -1.5)).unwrap();
    assert!(m > 6.0, "{m} m");
    // A niche too narrow for the disc is left by its mouth, however deep.
    let niche = [
        (0.0, 0.0, 1.0, 0.1),
        (0.0, 0.3, 1.0, 0.4),
        (1.0, 0.0, 1.1, 0.4),
    ];
    let c = cost_of(&walled(6.0, 0.05, &niche), LONG);
    let m = from(&c, -1.0, 0.2, (0.9, 0.2)).unwrap();
    assert!((m - 1.9).abs() < 0.1, "{m} m");
    // Nor between two walls that touch at a corner.
    let corner = [(-3.0, 0.0, 0.0, 0.05), (0.0, 0.05, 0.05, 3.0)];
    let c = cost_of(&walled(6.0, 0.05, &corner), LONG);
    let m = from(&c, -0.5, 0.5, (0.03, 0.02));
    assert!(m.is_none(), "{m:?}");
}

/// Where a cell of the grid would do for a goal just off it, the goal is refused all the same.
#[test]
fn a_goal_just_off_an_open_edge_is_off_the_grid() {
    let mut g = walled(6.0, 0.05, &[]);
    g.data.fill(0);
    let c = cost_of(&g, LONG);
    let mut p = planner(LONG);
    let (start, edge) = (pose(1.0, 0.0, 0.0), g.origin_x + g.width as f64 * g.res);
    let at = |x: f64| pose(x, 0.0, f64::NAN);
    assert!(p.plan(&c, start, at(edge - 0.1)).is_ok());
    let u = p.plan_or_nearest(&c, start, at(edge + 0.1)).unwrap_err();
    assert_eq!(u.error, PlanError::GoalOffGrid);
    let end = *u.nearest.expect("a spot").path.last().unwrap();
    assert!(end.0 < edge && end.0 > edge - 0.3, "{end:?}");
}

/// Along a strip 0.8 m wide, where no box of either size turns round: straight through facing
/// along it, and refused facing the other way.
#[test]
fn a_strip_too_narrow_to_turn_round_in_is_driven_straight_through() {
    let g = walled(6.0, 0.05, &[(-3.0, -3.0, 3.0, -0.4), (-3.0, 0.4, 3.0, 3.0)]);
    for fp in [REFERENCE_BOX, LONG] {
        let c = cost_of(&g, fp);
        let mut p = planner(fp);
        let goal = pose(2.0, 0.0, f64::NAN);
        for deg in [0.0, 4.0] {
            let start = pose(-2.0, 0.03, deg);
            assert!(fp.turn_hit(&c, start.x_m, start.y_m).is_some());
            let path = p.plan(&c, start, goal).expect("a way along the strip");
            check(&path, &c, &fp, start, goal.theta_rad);
        }
        let back = pose(-2.0, 0.03, 180.0);
        let u = p.plan_or_nearest(&c, back, goal).unwrap_err();
        assert_eq!(u.error, PlanError::NoPath);
    }
}

/// A goal straight behind the base, which has room to turn 60 deg left and no more: a wall on
/// its right, a block behind on its left, another wall too near ahead for a lead-out. The way is
/// legs and part turns, up past the block and back round it.
#[test]
fn a_goal_behind_a_base_with_room_for_part_of_a_turn_is_reached() {
    let g = walled(
        6.0,
        0.05,
        &[
            (-3.0, -3.0, 3.0, -0.3),
            (0.75, -3.0, 3.0, 3.0),
            (-0.6, 0.4, -0.1, 0.5),
        ],
    );
    let c = cost_of(&g, LONG);
    let (start, goal) = (pose(0.0, 0.0, 0.0), pose(-1.5, 0.05, f64::NAN));
    let sweep = |deg: f64| arc_hit(&LONG, &c, 0.0, 0.0, 0.0, deg.to_radians(), deg);
    assert_eq!(sweep(60.0), None);
    assert!(sweep(-180.0).is_some() && sweep(180.0).is_some());
    let mut p = planner(LONG);
    let turns = Turns::rpp(&Default::default(), 0.3, start.theta_rad, goal.theta_rad);
    assert_eq!(
        plan_turning(&c, (0.0, 0.0), (goal.x_m, goal.y_m), &p.opts, &turns),
        Err(PlanError::TurnBlocked)
    );
    let path = p.plan(&c, start, goal).expect("legs and part turns");
    check(&path, &c, &LONG, start, goal.theta_rad);
    assert!(path.len() > 2, "{path:?}");
}

/// The wrapped cases: a circle plans as [`plan`] does, a start that is the goal is a path of one
/// point, and one on an obstacle or off the grid is refused.
#[test]
fn a_circle_a_start_at_the_goal_and_a_bad_start() {
    let c = costmap(&room(), &params());
    let mut p = planner(FP);
    let (s, e) = (pose(0.5, 1.0, 90.0), pose(3.5, 1.0, 0.0));
    let plain = simplify(&plan(&c, (0.5, 1.0), (3.5, 1.0), &p.opts).unwrap(), &c, &FP);
    assert_eq!(p.plan(&c, s, e), Ok(plain));
    let c = costmap(&room(), &box_params());
    let mut p = SpinAStar::new(box_opts(), Limits::default());
    assert_eq!(
        p.plan(&c, s, pose(0.51, 1.01, 0.0)),
        Ok(vec![(0.5, 1.0); 2])
    );
    for (bad, error) in [
        (pose(0.02, 1.0, 0.0), PlanError::StartInLethal),
        (pose(-1.0, 1.0, 0.0), PlanError::StartOffGrid),
        (pose(f64::NAN, 1.0, 0.0), PlanError::StartOffGrid),
    ] {
        let u = p.plan_or_nearest(&c, bad, e).unwrap_err();
        assert_eq!((u.error, u.nearest), (error, None));
    }
}

/// A box shorter than a step between specks one cell wide: none passes under it between two
/// cells it stands on.
#[test]
fn a_box_shorter_than_a_step_misses_no_speck() {
    let short = Footprint::Rect {
        x_min_m: -0.03,
        x_max_m: 0.03,
        y_min_m: -0.04,
        y_max_m: 0.04,
    };
    let mut rnd = Noise::new(5);
    let mut g = walled(3.0, 0.05, &[]);
    for v in &mut g.data {
        if rnd.uniform() < 0.12 {
            *v = crate::test_support::OCC;
        }
    }
    let c = costmap(
        &g,
        &CostParams {
            footprint: short,
            inflation_radius_m: 0.1,
            ..CostParams::default()
        },
    );
    let mut p = planner(short);
    let mut planned = 0;
    for _ in 0..60 {
        let mut draw = || -1.4 + 2.8 * rnd.uniform();
        let start = pose(draw(), draw(), 90.0 * draw());
        if short
            .first_hit(&c, start.x_m, start.y_m, start.theta_rad)
            .is_some()
        {
            continue;
        }
        let goal = pose(draw(), draw(), f64::NAN);
        if let Ok(path) = p.plan(&c, start, goal) {
            planned += 1;
            check(&path, &c, &short, start, goal.theta_rad);
        }
    }
    assert!(planned > 10, "{planned}");
}

/// What the search leaves out loses nothing: its way costs what the cheapest does by a search
/// that looks at every state, one turn to the next heading at a time.
#[test]
fn the_way_costs_what_the_cheapest_one_does() {
    let mut rnd = Noise::new(21);
    let mut compared = 0;
    let mut p = planner(LONG);
    for _ in 0..12 {
        let c = cost_of(&cluttered(&mut rnd), LONG);
        let mut draw = |r: f64| r * (2.0 * rnd.uniform() - 1.0);
        let start = pose(draw(2.8), draw(2.8), draw(180.0));
        let goal = pose(draw(2.8), draw(2.8), f64::NAN);
        if LONG
            .first_hit(&c, start.x_m, start.y_m, start.theta_rad)
            .is_some()
            || p.plan(&c, start, goal).is_err()
        {
            continue;
        }
        let plan = p.work.table.plan;
        let Map {
            cells,
            prices,
            to_goal,
        } = p.map.as_mut().unwrap();
        let Some(target) = to_goal.target() else {
            continue;
        };
        let nodes = (0..HEADINGS).map(|k| p.work.table.nodes[target * HEADINGS + k]);
        let got = nodes
            .filter(|n| n.plan == plan && n.closed)
            .map(|n| n.g)
            .fold(f32::INFINITY, f32::min);
        if !got.is_finite() {
            // It ended on a first leg.
            continue;
        }
        // Layer 0: arrived straight. Layers 1 and 2: turning left, turning right.
        let id = |i: usize, k: usize, layer: usize| (i * HEADINGS + k) * 3 + layer;
        let lim = p.limits;
        let stop = lim.v_max * (lim.v_max / lim.a_lin + lim.w_max / lim.a_ang);
        let turn = lim.v_max / lim.w_max;
        let mut best = vec![f64::INFINITY; c.data.len() * HEADINGS * 3];
        let mut open = BinaryHeap::new();
        let push = |s: usize, g: f64, best: &mut Vec<f64>, open: &mut BinaryHeap<_>| {
            if g < best[s] {
                best[s] = g;
                open.push(Reverse((g.to_bits(), s)));
            }
        };
        let straight = |i: usize, k: usize, g: f64, cells: &mut Cells| {
            (cells.free(i) >> k & 1 == 1 && cells.drives(i, k))
                .then(|| cells.along(i, STEPS[k]))
                .filter(|&j| cells.free(j) >> k & 1 == 1)
                .map(|j| (id(j, k, 0), g + f64::from(prices.step(k, c.data[j]))))
        };
        for j in &p.work.joins {
            let blocked = cells.blocked(j.cell);
            for k in 0..HEADINGS {
                let by = wrap(heading_rad(k) - j.bearing);
                let ways = both_ways(j.bearing, heading_rad(k)).into_iter();
                let mut clear =
                    ways.filter(|&by| !blocked.meets(&Bins::turn(j.bearing, by, TRIM_MARGIN_RAD)));
                let g = if by.abs() <= LEG_YAW_TOL_RAD {
                    Some(0.0)
                } else {
                    clear.next().map(|by| stop + turn * by.abs())
                };
                if let Some((s, g)) = g.and_then(|g| straight(j.cell, k, f64::from(j.g) + g, cells))
                {
                    push(s, g, &mut best, &mut open);
                }
            }
        }
        let want = loop {
            let Reverse((bits, s)) = open.pop().expect("a way, as the planner found one");
            let g = f64::from_bits(bits);
            let (i, k, layer) = (s / 3 / HEADINGS, s / 3 % HEADINGS, s % 3);
            if i == target && layer == 0 {
                break g;
            }
            if g > best[s] {
                continue;
            }
            if let Some((s, g)) = straight(i, k, g, cells) {
                push(s, g, &mut best, &mut open);
            }
            let stop = if layer == 0 { stop } else { 0.0 };
            let turns = cells.free(i) >> HEADINGS;
            let right = (k + HEADINGS - 1) % HEADINGS;
            if layer != 2 && turns >> k & 1 == 1 {
                let to = id(i, (k + 1) % HEADINGS, 1);
                push(to, g + stop + turn * gap_rad(k), &mut best, &mut open);
            }
            if layer != 1 && turns >> right & 1 == 1 {
                let to = id(i, right, 2);
                push(to, g + stop + turn * gap_rad(right), &mut best, &mut open);
            }
        };
        compared += 1;
        let got = f64::from(got);
        assert!((got - want).abs() < 1e-3 * want, "{got} m, {want} m");
    }
    assert!(compared > 4, "{compared}");
}

/// Three planners that take turns with one table answer as three with their own, whatever map and outline the last one
/// left in it.
#[test]
fn planners_with_one_table_plan_as_with_their_own() {
    let boxes = [REFERENCE_BOX, LONG, REFERENCE_BOX.grown(-0.03)];
    let rooms = [
        walled(8.0, 0.05, &[(0.6, -1.5, 3.0, 0.8)]),
        walled(4.0, 0.05, &[(0.5, -0.4, 0.8, 0.4)]),
        walled(6.0, 0.05, &[(-0.6, 0.8, 1.0, 1.4)]),
    ];
    let mut own = boxes.map(planner);
    let mut shared = boxes.map(planner);
    let mut table = SpinTable::default();
    let mut ways = 0;
    for k in 0..36 {
        let (i, room) = (k % 3, &rooms[k / 2 % 3]);
        let cost = cost_of(room, boxes[i]);
        let turn = k as f64;
        let (start, goal) = (
            pose(0.0, 0.0, 40.0 * turn),
            pose(1.4 * turn.cos(), 1.4 * turn.sin(), f64::NAN),
        );
        let want = own[i].plan_or_nearest(&cost, start, goal);
        let got = shared[i].with_table(&mut table, |p| p.plan_or_nearest(&cost, start, goal));
        assert_eq!(got, want, "plan {k}");
        ways += usize::from(want.is_ok());
        assert_eq!(shared[i].table_bytes(), 0, "it gives the table back");
    }
    assert!(ways > 12, "{ways}");
}

/// The table is by far the most that a planner holds: 256 bytes a cell.
#[test]
fn the_table_follows_the_size_of_the_map() {
    let mut p = planner(REFERENCE_BOX);
    let mut bytes = |side_m: f64| {
        let cost = cost_of(&walled(side_m, 0.05, &[]), REFERENCE_BOX);
        p.plan(&cost, pose(0.0, 0.0, 0.0), pose(0.8, 0.8, f64::NAN))
            .unwrap();
        let least = cost.data.len() * HEADINGS * size_of::<Node>();
        (p.table_bytes(), least)
    };
    for side_m in [4.0, 6.0, 6.1, 6.4, 9.0, 4.0, 4.1] {
        let (held, least) = bytes(side_m);
        assert!(
            (least..=2 * least).contains(&held),
            "{side_m} m: {held} for {least}"
        );
    }
    // It grows by a little more than it takes, and only once for a map that grows by a row.
    let (held, least) = bytes(12.0);
    assert!(held <= least + least / 8, "{held} for {least}");
    assert_eq!(bytes(12.05).0, held);
}
