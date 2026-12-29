//! [`CurveAStar`] in tight places, its ways walked at fine steps with the plain outline: a look of
//! this file's own, not the search's.

use nav_rs::cells::GRID_UNKNOWN;
use nav_rs::costmap::{CostParams, INSCRIBED, LETHAL, NO_INFORMATION, UnknownPolicy, costmap};
use nav_rs::follow::{DiffDriveBase, DiffTwist};
use nav_rs::footprint::{Footprint, Points};
use nav_rs::guard::{Aimed, Areas, GuardParams, Verdict, guard_zoned};
use nav_rs::planner::{
    CurveAStar, CurveFloor, CurveGoal, CurveHold, CurveNearest, CurveParams, CurveProgress,
    CurveUnreached, Gear, Leg, PlanError,
};
use nav_rs::sim::{FLOOR_LOGIT, Noise, WALL_LOGIT};
use nav_rs::{Grid, Pose2, wrap_pi};

mod common;
use common::{LIMITS, pose};

/// x from, x to, y from, y to.
const BOX: [f64; 4] = [-0.53, 0.25, -0.31, 0.31];
const RES: f64 = 0.05;

fn outline([x_min_m, x_max_m, y_min_m, y_max_m]: [f64; 4]) -> Footprint {
    Footprint::Rect {
        x_min_m,
        x_max_m,
        y_min_m,
        y_max_m,
    }
}

fn params(size: [f64; 4]) -> CurveParams {
    CurveParams {
        footprint: outline(size),
        limits: LIMITS,
        ..CurveParams::default()
    }
}

/// As long, and 0.625 m wide.
const SLIM: [f64; 4] = [-0.53, 0.25, -0.3125, 0.3125];

/// A world of boxes `(x0, x1, y0, y1)`: the cells they touch, and points along their sides.
struct Scene {
    size: [f64; 4],
    map: Grid<i8>,
    walls: Vec<[f64; 4]>,
}

impl Scene {
    fn new(width_m: f64, height_m: f64) -> Self {
        let cells = |m: f64| (m / RES).round() as usize;
        let map = Grid::new(0.0, 0.0, RES, cells(width_m), cells(height_m), FLOOR_LOGIT);
        let mut scene = Self {
            size: BOX,
            map,
            walls: Vec::new(),
        };
        let (w, h) = (width_m, height_m);
        for wall in [
            [0.0, w, 0.0, 0.1],
            [0.0, w, h - 0.1, h],
            [0.0, 0.1, 0.0, h],
            [w - 0.1, w, 0.0, h],
        ] {
            scene.put(wall);
        }
        scene
    }

    fn fill(&mut self, [x0, x1, y0, y1]: [f64; 4], logit: i8) {
        let low = |m: f64| (m / RES + 1e-6).floor().max(0.0) as usize;
        let high = |m: f64, n: usize| ((m / RES - 1e-6).ceil() as usize).min(n);
        for y in low(y0)..high(y1, self.map.height) {
            for x in low(x0)..high(x1, self.map.width) {
                self.map.data[y * self.map.width + x] = logit;
            }
        }
    }

    fn put(&mut self, wall: [f64; 4]) {
        self.fill(wall, WALL_LOGIT);
        self.walls.push(wall);
    }

    fn cost(&self) -> Grid<u8> {
        costmap(
            &self.map,
            &CostParams {
                footprint: outline(self.size),
                unknown_policy: UnknownPolicy::Forbid,
                ..CostParams::default()
            },
        )
    }

    /// What a sensor sees of the walls: their sides, every centimetre.
    fn points(&self) -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        for &[x0, x1, y0, y1] in &self.walls {
            let along = |from: f64, to: f64| {
                let n = ((to - from) / 0.01).round() as usize;
                (0..=n).map(move |k| from + (to - from) * k as f64 / n as f64)
            };
            out.extend(along(x0, x1).flat_map(|x| [(x, y0), (x, y1)]));
            out.extend(along(y0, y1).flat_map(|y| [(x0, y), (x1, y)]));
        }
        out
    }
}

/// How far a thing is outside the outline at `at`: less than 0 inside.
fn room(size: [f64; 4], at: Pose2, x: f64, y: f64) -> f64 {
    let (s, c) = at.theta_rad.sin_cos();
    let (dx, dy) = (x - at.x_m, y - at.y_m);
    let (lx, ly) = (c * dx + s * dy, c * dy - s * dx);
    let (ox, oy) = (
        (size[0] - lx).max(lx - size[1]),
        (size[2] - ly).max(ly - size[3]),
    );
    if ox <= 0.0 && oy <= 0.0 {
        ox.max(oy)
    } else {
        ox.max(0.0).hypot(oy.max(0.0))
    }
}

/// What the outline may not touch: cells without points by their centres, points as they are, floor
/// nobody has seen, on the grid and round it.
fn things(cost: &Grid<u8>, seen: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut has_point = vec![false; cost.data.len()];
    for &(x, y) in seen {
        if let Some((ix, iy)) = cost.cell_of(x, y) {
            has_point[iy * cost.width + ix] = true;
        }
    }
    let mut out = seen.to_vec();
    for iy in 0..cost.height {
        for ix in 0..cost.width {
            let c = cost.at(ix, iy);
            if c == NO_INFORMATION || c == LETHAL && !has_point[iy * cost.width + ix] {
                out.push(cost.center(ix, iy));
            }
        }
    }
    let (w, h) = (cost.width as f64 * RES, cost.height as f64 * RES);
    let half = RES / 2.0;
    out.extend((0..cost.width).flat_map(|k| {
        let x = cost.center(k, 0).0;
        [(x, -half), (x, h + half)]
    }));
    out.extend((0..cost.height).flat_map(|k| {
        let y = cost.center(0, k).1;
        [(-half, y), (w + half, y)]
    }));
    out
}

/// Walk the way at steps of at most 2 mm of the farthest corner: the least room to `things`. It
/// joins and starts where it should.
fn walk(size: [f64; 4], things: &[(f64, f64)], start: Pose2, legs: &[Leg]) -> f64 {
    let mut at = start;
    let mut least = f64::INFINITY;
    for leg in legs {
        let f = leg.from;
        assert!(
            (f.x_m - at.x_m).hypot(f.y_m - at.y_m) < 1e-4
                && wrap_pi(f.theta_rad - at.theta_rad).abs() < 1e-4,
            "{leg:?} does not begin at {at:?}"
        );
        assert!(leg.gear == Gear::Turn || leg.length > 0.0, "{leg:?}");
        at = leg.to();
        let reach = leg.metres() / 2.0 + 1.0;
        let mid = leg.at(0.5);
        let near: Vec<_> = things
            .iter()
            .filter(|t| (t.0 - mid.x_m).hypot(t.1 - mid.y_m) < reach)
            .collect();
        let n = ((leg.metres() + 0.62 * leg.turned().abs()) / 0.002).ceil();
        for k in 0..=n as usize {
            let q = leg.at(k as f64 / n);
            for &&(x, y) in &near {
                least = least.min(room(size, q, x, y));
            }
        }
    }
    least
}

fn gears(legs: &[Leg]) -> String {
    legs.iter()
        .map(|l| match l.gear {
            Gear::Ahead if l.curvature == 0.0 => format!("ahead {:.2}", l.length),
            Gear::Ahead => format!("arc {:+.0}", l.turned().to_degrees()),
            Gear::Back if l.curvature == 0.0 => format!("back {:.2}", l.length),
            Gear::Back => format!("back arc {:+.0}", l.turned().to_degrees()),
            _ => format!("turn {:+.0}", l.length.to_degrees()),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// States looked at in a call.
const SLICE: usize = 500;

/// Plan, print what it took and walk the way.
fn run(
    name: &str,
    scene: &Scene,
    with_points: bool,
    backs: bool,
    start: Pose2,
    goal: &CurveGoal,
) -> Result<Vec<Leg>, CurveUnreached> {
    let cost = scene.cost();
    let seen = scene.points();
    let points = with_points.then(|| Points::new(&cost, seen.iter().copied()));
    let mut floor = CurveFloor::new(&cost);
    (floor.points, floor.back) = (points.as_ref(), backs.then_some(&cost));
    let mut planner = CurveAStar::new(params(scene.size));
    // The least of a few times: others use the processor too.
    let [mut read_ms, mut all_ms, mut slowest_ms] = [f64::INFINITY; 3];
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let mut last = None;
    for _ in 0..if cfg!(debug_assertions) { 1 } else { 6 } {
        let whole = std::time::Instant::now();
        planner.begin(&floor, start, goal).unwrap();
        read_ms = read_ms.min(ms(whole));
        let mut slice_ms = 0.0f64;
        last = Some(loop {
            let slice = std::time::Instant::now();
            let progress = planner.go_on(goal, SLICE);
            slice_ms = slice_ms.max(ms(slice));
            if let CurveProgress::Done(end) = progress {
                break end;
            }
        });
        slowest_ms = slowest_ms.min(slice_ms);
        all_ms = all_ms.min(ms(whole));
    }
    let end = last.unwrap();
    let legs = match &end {
        Ok(legs) => legs,
        Err(u) => &u.nearest.as_ref().unwrap().legs,
    };
    let least = walk(
        scene.size,
        &things(&cost, if with_points { &seen } else { &[] }),
        start,
        legs,
    );
    println!(
        "{name} | {} | {} states | read {read_ms:.1} ms, all {all_ms:.1} ms, slowest slice \
         {slowest_ms:.1} ms | room {:.1} mm | {}",
        if end.is_ok() { "found" } else { "not found" },
        planner.states(),
        1e3 * least,
        gears(legs)
    );
    assert!(least > 0.0, "{name}: {least}");
    if let Ok(legs) = &end {
        assert!(goal.will_do(legs.last().map_or(start, Leg::to)), "{name}");
    }
    end
}

/// In the middle of a room with a post just inside the circle a whole turn needs, and the goal
/// behind.
#[test]
fn a_goal_behind_is_reached_where_a_whole_turn_has_no_room() {
    let mut scene = Scene::new(6.0, 6.0);
    // 0.57 m from the turn centre; the rear corners go to 0.61 m.
    scene.put([3.40, 3.50, 3.40, 3.50]);
    let goal = CurveGoal::place((1.0, 3.0), 0.15);
    let start = pose(3.0, 3.0, 0.0);
    for backs in [false, true] {
        assert!(run("post, goal behind", &scene, false, backs, start, &goal).is_ok());
    }
}

/// A door 0.68 m wide in the corner of a room: the wall beside the way to it is 0.27 m from its
/// centre line, which leaves no place on the line to line up on, and ends 0.35 m before it; a thing
/// stands on that line 0.9 m before it.
#[test]
fn a_door_in_a_corner_is_found() {
    let mut scene = Scene::new(6.0, 5.0);
    // The door at x = 4, its line at y = 1.0 to the far side: the frame from 0.66 to 1.34.
    scene.put([4.0, 4.12, 0.0, 0.66]);
    scene.put([4.0, 4.12, 1.34, 5.0]);
    scene.put([0.0, 3.65, 0.55, 0.73]);
    scene.put([3.0, 3.1, 1.0, 1.1]);
    let goal = CurveGoal::place((5.0, 1.0), 0.15);
    let start = pose(2.2, 2.4, -42.0);
    assert!(run("door in a corner", &scene, true, true, start, &goal).is_ok());
}

/// A doorway 0.66 m wide for an outline of 0.625 m, begun 0.9 m before it and well off its line,
/// with a thing 0.3 m beside the way in.
#[test]
fn a_doorway_is_entered_from_askew() {
    let mut scene = Scene::new(6.0, 5.0);
    scene.size = SLIM;
    scene.put([4.0, 4.1, 0.0, 2.17]);
    scene.put([4.0, 4.1, 2.83, 5.0]);
    // 0.3 m from the outline's side on the line in.
    scene.put([3.0, 3.1, 3.1125, 3.2125]);
    let goal = CurveGoal::place((5.0, 2.5), 0.15);
    for deg in [20.0, 40.0, 60.0, -20.0, -40.0, -60.0] {
        for backs in [false, true] {
            let way = run(
                &format!("doorway, {deg} deg off, back {backs}"),
                &scene,
                true,
                backs,
                pose(3.1, 2.5, deg),
                &goal,
            );
            assert!(way.is_ok());
        }
    }
}

/// Rooms on both sides of a corridor, their doors at its sides, with things about: a start in one
/// room and a place in another.
fn flat(seed: u64) -> (Scene, Pose2, (f64, f64)) {
    let mut noise = Noise::new(seed);
    let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * noise.uniform();
    let mut scene = Scene::new(9.0, 7.0);
    let wide = draw(0.9, 1.1);
    let (low, high) = (3.5 - wide / 2.0, 3.5 + wide / 2.0);
    let mut rooms = Vec::new();
    for (y0, y1, wall) in [
        (0.1, low - 0.1, [low - 0.1, low]),
        (high + 0.1, 6.9, [high, high + 0.1]),
    ] {
        let parts = [0.1, draw(2.6, 3.2), draw(5.7, 6.3), 8.9];
        for w in parts.windows(2) {
            let door = draw(0.72, 0.85);
            let at = draw(w[0] + 0.2, w[1] - 0.2 - door);
            scene.put([w[0], at, wall[0], wall[1]]);
            scene.put([at + door, w[1], wall[0], wall[1]]);
            scene.put([w[1] - 0.05, w[1] + 0.05, y0, y1]);
            rooms.push([w[0], w[1], y0, y1]);
        }
    }
    for r in &rooms {
        for _ in 0..2 {
            let (x, y) = (draw(r[0], r[1] - 0.4), draw(r[2], r[3] - 0.4));
            let clear = y > high + 0.9 || y + 0.4 < low - 0.9;
            if clear {
                scene.put([x, x + draw(0.05, 0.4), y, y + draw(0.05, 0.4)]);
            }
        }
    }
    let cost = scene.cost();
    let start_in = draw(0.0, 5.99) as usize;
    let goal_in = (start_in + 1 + draw(0.0, 4.99) as usize) % 6;
    let mut spot = |r: [f64; 4]| {
        (0..1000)
            .map(|_| pose(draw(r[0], r[1]), draw(r[2], r[3]), draw(-180.0, 180.0)))
            .find(|&p| {
                let near = cost.data.iter().enumerate().filter(|(_, c)| **c == LETHAL);
                near.map(|(i, _)| cost.center(i % cost.width, i / cost.width))
                    .all(|(x, y)| room(BOX, p, x, y) > 0.05)
            })
            .expect("a room has room")
    };
    let (start, goal) = (spot(rooms[start_in]), spot(rooms[goal_in]));
    (scene, start, (goal.x_m, goal.y_m))
}

fn cross_flats(seeds: std::ops::RangeInclusive<u64>) {
    for seed in seeds {
        let (scene, start, goal) = flat(seed);
        let goal = CurveGoal::place(goal, 0.15);
        for backs in [false, true] {
            let name = format!("flat {seed}, back {backs}");
            let way = run(&name, &scene, true, backs, start, &goal);
            // In these two it finds none without going back, and has then looked everywhere.
            let needs_back = !backs && [8, 106].contains(&seed);
            assert_eq!(way.is_err(), needs_back, "{name}");
            assert!(!way.is_err_and(|u| u.gave_up), "{name}");
        }
    }
}

#[test]
fn flats_with_narrow_corridors_are_crossed() {
    cross_flats(1..=10);
}

/// Seeds that nothing was chosen by.
#[test]
fn flats_never_looked_at_are_crossed_too() {
    cross_flats(101..=106);
}

fn plan(
    scene: &Scene,
    seen: Option<&[(f64, f64)]>,
    back: Option<&Grid<u8>>,
    start: Pose2,
    goal: &CurveGoal,
) -> Result<Vec<Leg>, CurveUnreached> {
    let cost = scene.cost();
    let points = seen.map(|s| Points::new(&cost, s.iter().copied()));
    let mut floor = CurveFloor::new(&cost);
    (floor.points, floor.back) = (points.as_ref(), back);
    let end = CurveAStar::new(params(scene.size)).plan(&floor, start, goal);
    let legs = match &end {
        Ok(legs) => legs,
        Err(u) => &u.nearest.as_ref().expect("it always answers").legs,
    };
    let least = walk(scene.size, &things(&cost, seen.unwrap_or(&[])), start, legs);
    assert!(least >= 0.0, "{least} m on {}", gears(legs));
    end
}

/// Two rooms and a wall between them with a gap in it, `x` 3 to 3.1 and `y` round 2.
fn two_rooms(gap_m: f64) -> Scene {
    let mut scene = Scene::new(6.0, 4.0);
    scene.put([3.0, 3.1, 0.0, 2.0 - gap_m / 2.0]);
    scene.put([3.0, 3.1, 2.0 + gap_m / 2.0, 4.0]);
    scene
}

/// A gap narrower than the outline by a centimetre is no way, however little else there is, and
/// one wider by two is.
#[test]
fn the_search_never_plans_nearer_than_the_callers_outline() {
    let start = pose(1.5, 2.0, 0.0);
    let goal = CurveGoal::place((4.5, 2.0), 0.1);
    for (gap_m, fits) in [(0.61, false), (0.64, true)] {
        let scene = two_rooms(gap_m);
        let seen = scene.points();
        let end = plan(&scene, Some(&seen), None, start, &goal);
        assert_eq!(end.is_ok(), fits, "{gap_m}: {end:?}");
        if let Err(u) = end {
            assert_eq!(u.error, PlanError::NoPath);
        }
    }
}

/// Seen floor half a metre wide between floor nobody has seen: the axle, the middle and the nose
/// stay on it, the corners do not.
#[test]
fn unseen_floor_under_any_corner_is_no_way() {
    let start = pose(1.2, 2.0, 0.0);
    let goal = CurveGoal::place((4.8, 2.0), 0.1);
    for (wide_m, fits) in [(0.5, false), (0.8, true)] {
        let mut scene = Scene::new(6.0, 4.0);
        scene.fill([2.5, 3.5, 0.1, 2.0 - wide_m / 2.0], GRID_UNKNOWN);
        scene.fill([2.5, 3.5, 2.0 + wide_m / 2.0, 3.9], GRID_UNKNOWN);
        let end = plan(&scene, None, None, start, &goal);
        assert_eq!(end.is_ok(), fits, "{wide_m}");
        if let Err(u) = end {
            // The way left is that of a disc over seen and unseen floor alike.
            let nearest = u.nearest.unwrap();
            assert!(nearest.by_way && nearest.left_m < 2.8, "{nearest:?}");
        }
    }
    // One cell in the way of a rear corner alone, on the way in: nothing of the grid is as near.
    let mut scene = Scene::new(6.0, 4.0);
    scene.fill([1.0, 1.05, 1.75, 1.8], GRID_UNKNOWN);
    let goal = CurveGoal::pose(pose(1.4, 2.0, 0.0), 0.05);
    let free = CurveGoal::pose(pose(1.7, 2.0, 0.0), 0.05);
    let start = pose(3.5, 2.6, 0.0);
    assert!(plan(&scene, None, None, start, &goal).is_err());
    assert!(plan(&scene, None, None, start, &free).is_ok());
}

/// The cells of the frame leave 0.6 m between their centres, the points in them 0.645 m.
#[test]
fn a_door_shut_by_cells_and_open_by_points_is_found() {
    let mut scene = Scene::new(6.0, 4.0);
    scene.put([3.0, 3.1, 0.0, 1.651]);
    scene.put([3.0, 3.1, 2.296, 4.0]);
    let seen = scene.points();
    let start = pose(1.5, 1.4, 90.0);
    let goal = CurveGoal::place((4.5, 2.6), 0.1);
    assert!(plan(&scene, None, None, start, &goal).is_err());
    assert!(plan(&scene, Some(&seen), None, start, &goal).is_ok());
}

/// Nose in a dead end no wider than it: only back leads out.
fn dead_end() -> (Scene, Pose2, CurveGoal<'static>) {
    let mut scene = Scene::new(6.0, 4.0);
    scene.put([4.0, 4.1, 1.6, 2.4]);
    scene.put([3.0, 4.0, 1.5, 1.6]);
    scene.put([3.0, 4.0, 2.4, 2.5]);
    (
        scene,
        pose(3.7, 2.0, 0.0),
        CurveGoal::place((1.0, 1.0), 0.15),
    )
}

#[test]
fn without_leave_to_go_back_no_way_has_a_back_leg() {
    let (scene, start, goal) = dead_end();
    let end = plan(&scene, None, None, start, &goal).unwrap_err();
    let nearest = end.nearest.unwrap();
    assert!(nearest.legs.iter().all(|l| l.gear != Gear::Back));
    // All else as it was, with leave.
    let back = scene.cost();
    let legs = plan(&scene, None, Some(&back), start, &goal).unwrap();
    assert!(
        legs.iter().any(|l| l.gear == Gear::Back),
        "{}",
        gears(&legs)
    );
}

/// Back only over the floor allowed for it, which here ends at some place behind the base, and no
/// farther at once than the most it may.
#[test]
fn no_back_leg_over_floor_never_seen_or_driven() {
    let (scene, start, goal) = dead_end();
    let cost = scene.cost();
    for (to_x, found) in [(1.2, true), (2.9, false)] {
        let mut allowed = scene.map.clone();
        for iy in 0..allowed.height {
            for ix in 0..allowed.width {
                if allowed.center(ix, iy).0 < to_x {
                    allowed.data[iy * allowed.width + ix] = GRID_UNKNOWN;
                }
            }
        }
        let back = Scene {
            map: allowed,
            walls: Vec::new(),
            size: BOX,
        }
        .cost();
        let mut floor = CurveFloor::new(&cost);
        floor.back = Some(&back);
        let end = CurveAStar::new(params(BOX)).plan(&floor, start, &goal);
        assert_eq!(end.is_ok(), found, "{to_x}: {end:?}");
        let legs = end.unwrap_or_else(|u| u.nearest.unwrap().legs);
        let not_back = things(&back, &[]);
        let mut run_m = 0.0;
        for leg in &legs {
            if leg.gear != Gear::Back {
                run_m = 0.0;
                continue;
            }
            run_m += leg.length;
            assert!(run_m <= params(BOX).back_max_m + 1e-9, "{}", gears(&legs));
            assert!(walk(BOX, &not_back, leg.from, &[*leg]) >= 0.0);
        }
    }
}

/// A base that turns about a point well off its middle passes a door that its width fits.
#[test]
fn a_door_is_found_for_a_base_that_turns_off_its_middle() {
    let mut scene = two_rooms(0.7);
    scene.size = [-0.4, 0.3, -0.12, 0.48];
    let goal = CurveGoal::place((4.5, 2.0), 0.15);
    let way = run(
        "off its middle",
        &scene,
        true,
        false,
        pose(1.5, 2.0, 0.0),
        &goal,
    );
    assert!(way.is_ok());
}

/// Through a door with 9 cm to spare on both sides, from beside its line and to places beside it, a way
/// keeps to the middle.
#[test]
fn a_door_is_passed_in_its_middle() {
    let scene = two_rooms(0.8);
    let frames = [(3.0, 1.6), (3.1, 1.6), (3.0, 2.4), (3.1, 2.4)];
    let mut rooms = Vec::new();
    for from in [-0.4, 0.0, 0.4] {
        for to in [-0.4, 0.0, 0.4] {
            let goal = CurveGoal::place((4.6, 2.0 + to), 0.05);
            let start = pose(1.2, 2.0 + from, 0.0);
            let legs = run("a door", &scene, true, false, start, &goal).unwrap();
            rooms.push(walk(scene.size, &frames, start, &legs));
        }
    }
    println!("{rooms:.3?}");
    // By the cost grid alone the nearest is 1 cm.
    assert!(rooms.iter().all(|r| *r > 0.035), "{rooms:.3?}");
}

/// The bends between straight legs, by their radius, m.
fn radii(legs: &[Leg]) -> Vec<f64> {
    let straight = |l: &Leg| l.gear == Gear::Ahead && l.curvature == 0.0;
    let bends = |w: &&[Leg]| straight(&w[0]) && w[1].curvature != 0.0 && straight(&w[2]);
    let bends = legs.windows(3).filter(bends);
    bends.map(|w| 1.0 / w[1].curvature.abs()).collect()
}

/// On from a door to places beside it the bends are wider than the one that the search has.
#[test]
fn a_bend_is_as_wide_as_there_is_room_for() {
    let scene = two_rooms(0.9);
    let start = pose(1.2, 2.0, 0.0);
    let (mut all, mut wide) = (0, 0);
    for k in -4..=4 {
        let goal = CurveGoal::pose(pose(4.6, 2.0 + 0.2 * f64::from(k), 0.0), 0.05);
        let legs = run("beside a door", &scene, true, false, start, &goal).unwrap();
        let radii = radii(&legs);
        println!("{radii:.2?}");
        all += radii.len();
        wide += radii.into_iter().filter(|r| *r > 1.0).count();
    }
    assert!(all > 5 && 2 * wide > all, "{wide} of {all}");
}

/// Floor to go back over that ends under the base changes nothing for a way ahead.
#[test]
fn a_way_ahead_is_as_straight_with_nowhere_to_go_back() {
    let scene = Scene::new(8.0, 8.0);
    let mut allowed = Scene::new(8.0, 8.0);
    allowed.fill([2.1, 8.0, 0.0, 8.0], GRID_UNKNOWN);
    let start = pose(2.0, 2.0, 0.0);
    let goal = CurveGoal::place((3.4, 2.4), 0.1);
    let ways = [None, Some(allowed.cost())]
        .map(|back| plan(&scene, None, back.as_ref(), start, &goal).unwrap());
    assert!(ways[0].len() <= 2, "{}", gears(&ways[0]));
    assert_eq!(ways[0], ways[1]);
}

/// A goal behind a shut door: the way there is no way, so the nearest is by the straight line; one
/// behind floor nobody has seen is measured by the way.
#[test]
fn a_goal_out_of_reach_gives_the_nearest_pose() {
    let start = pose(1.2, 1.0, 180.0);
    let shut = two_rooms(0.0);
    let goal = CurveGoal::place((4.5, 3.0), 0.1);
    assert!(run("shut door", &shut, true, true, start, &goal).is_err());
    let u = plan(&shut, None, None, start, &goal).unwrap_err();
    let nearest = u.nearest.unwrap();
    assert!(!nearest.by_way);
    let line_m = (nearest.at.x_m - 4.5).hypot(nearest.at.y_m - 3.0);
    assert!(
        (nearest.left_m - line_m).abs() < 2.0 * RES && line_m < 1.9,
        "{line_m}, {}",
        nearest.left_m
    );

    let mut unseen = two_rooms(1.0);
    unseen.fill([3.0, 3.1, 1.5, 2.5], GRID_UNKNOWN);
    let u = plan(&unseen, None, None, start, &goal).unwrap_err();
    let nearest = u.nearest.unwrap();
    assert!(nearest.by_way);
    // Before the door, not at the wall beside the goal.
    assert!((nearest.at.y_m - 2.0).abs() < 0.5, "{:?}", nearest.at);
    let end = nearest.legs.last().unwrap().to();
    assert_eq!(end, nearest.at);

    let cost = shut.cost();
    let mut planner = CurveAStar::new(params(BOX));
    for (start, error) in [
        (pose(-1.0, 1.0, 0.0), PlanError::StartOffGrid),
        (pose(3.05, 1.0, 0.0), PlanError::StartInLethal),
    ] {
        let u = planner
            .plan(&CurveFloor::new(&cost), start, &goal)
            .unwrap_err();
        assert_eq!((u.error, u.nearest), (error, None));
    }
}

/// Out of a corridor by a door in its side, through a hall and by a second door back to right behind
/// the corridor's end. Each door leaves the base 2.5 cm: into one it takes far longer than the way
/// left says, and the search must not look at the whole corridor first.
#[test]
fn a_goal_behind_the_wall_is_found_the_long_way_round() {
    let mut scene = Scene::new(11.0, 5.0);
    scene.size = SLIM;
    for y in [[0.0, 2.5], [3.6, 5.0]] {
        scene.put([8.0, 8.1, y[0], y[1]]);
    }
    for x in [[0.0, 6.6], [7.2, 8.6], [9.2, 11.0]] {
        scene.put([x[0], x[1], 1.0, 1.3]);
    }
    let cost = scene.cost();
    let mut floor = CurveFloor::new(&cost);
    floor.back = Some(&cost);
    let start = pose(1.0, 0.55, 0.0);
    let mut planner = CurveAStar::new(CurveParams {
        max_states: 10_000,
        ..params(SLIM)
    });
    let legs = planner.plan(&floor, start, &CurveGoal::place((8.7, 0.55), 0.1));
    let legs = legs.unwrap_or_else(|u| panic!("{:?} left", u.nearest.map(|n| n.left_m)));
    let least = walk(SLIM, &things(&cost, &[]), start, &legs);
    let way_m: f64 = legs.iter().map(Leg::metres).sum();
    println!("{} states, {way_m:.1} m, {least:.3} m", planner.states());
    assert!(least >= 0.0 && way_m < 13.0, "{least} m, {way_m} m");
}

/// Two rooms of many made at random, a wall or three in each. Held up it takes states that lie nearer to the
/// goal before their turn: a cheaper way to one of those has to count still, or what lies behind is never found.
#[test]
fn a_goal_that_is_hard_to_get_to_is_found_though_the_search_was_held_up() {
    type Room<'a> = ([usize; 2], &'a [[f64; 4]], [f64; 3], [f64; 2]);
    let rooms: [Room; 2] = [
        (
            [111, 151],
            &[
                [3.069, 3.169, 6.673, 9.069],
                [3.420, 3.520, 1.319, 4.138],
                [0.971, 1.071, 3.489, 4.156],
            ],
            [2.1544, 5.6959, 82.647],
            [5.3867, 5.7175],
        ),
        (
            [78, 63],
            &[[0.731, 0.831, 0.835, 4.088]],
            [3.0745, 0.9790, 63.893],
            [2.0263, 0.1496],
        ),
    ];
    for ([width, height], walls, [x, y, deg], [to_x, to_y]) in rooms {
        let mut map = Grid::new(0.0, 0.0, RES, width, height, FLOOR_LOGIT);
        for (i, [x0, x1, y0, y1]) in
            (0..map.data.len()).flat_map(|i| walls.iter().map(move |w| (i, *w)))
        {
            let (x, y) = map.center(i % width, i / width);
            if x > x0 && x < x1 && y > y0 && y < y1 {
                map.data[i] = WALL_LOGIT;
            }
        }
        let scene = Scene {
            size: BOX,
            map,
            walls: Vec::new(),
        };
        let cost = scene.cost();
        let mut floor = CurveFloor::new(&cost);
        floor.back = Some(&cost);
        let mut search = CurveAStar::new(params(BOX));
        let legs = search.plan(
            &floor,
            pose(x, y, deg),
            &CurveGoal::place((to_x, to_y), 0.1),
        );
        println!("{} states", search.states());
        assert!(
            legs.is_ok(),
            "{width} x {height} cells: {} states",
            search.states()
        );
    }
}

/// The goal lies right behind the wall, and the gap that is nearly wide enough is 3 m along it: there
/// the base waits best, not at the wall and not at the crack in it.
#[test]
fn with_no_way_the_nearest_pose_is_before_the_widest_gap() {
    let (start, goal) = (pose(1.2, 1.0, 180.0), CurveGoal::place((3.6, 0.9), 0.1));
    let mut scene = Scene::new(6.0, 5.0);
    for y in [[0.0, 0.85], [0.95, 3.6], [4.0, 5.0]] {
        scene.put([3.0, 3.1, y[0], y[1]]);
    }
    let nearest = |scene: &Scene| {
        let u = plan(scene, None, None, start, &goal).unwrap_err();
        u.nearest.unwrap()
    };
    let near = nearest(&scene);
    assert!(!near.by_way, "{near:?}");
    let (x, y) = (near.at.x_m, near.at.y_m);
    assert!(x < 3.0 && (y - 3.8).abs() < 0.5, "{near:?}");
    assert!(near.left_m > 2.5, "{near:?}");
    // Without that gap the crack is what there is.
    scene.put([3.0, 3.1, 3.6, 4.0]);
    let near = nearest(&scene);
    assert!((near.at.y_m - 0.9).abs() < 0.4, "{near:?}");
}

/// A goal shut in on every side, beside a wall: the base goes round the wall to it, and does not wait
/// behind the wall, though the line from there is short.
#[test]
fn a_goal_shut_in_is_come_near_to_on_its_own_side_of_the_wall() {
    let mut scene = two_rooms(0.0);
    scene.fill([3.0, 3.1, 2.7, 3.7], FLOOR_LOGIT);
    scene.walls.retain(|w| w[0] != 3.0);
    scene.put([3.0, 3.1, 0.0, 2.7]);
    scene.put([3.0, 3.1, 3.7, 4.0]);
    for [x0, x1, y0, y1] in [[3.3, 4.0, 0.4, 0.5], [3.3, 4.0, 1.1, 1.2]] {
        scene.put([x0, x1, y0, y1]);
    }
    scene.put([3.3, 3.4, 0.4, 1.2]);
    scene.put([3.9, 4.0, 0.4, 1.2]);
    let goal = CurveGoal::place((3.65, 0.8), 0.1);
    let u = plan(&scene, None, None, pose(1.2, 1.0, 180.0), &goal).unwrap_err();
    let near = u.nearest.unwrap();
    assert!(near.at.x_m > 3.1 && !near.by_way, "{near:?}");
    assert!((0.3..1.2).contains(&near.left_m), "{near:?}");
}

/// A wall with two gaps, each too narrow for the base, the goal right behind it: `near` and `far` are how
/// many cells they are wide, the one 1.6 m along it and the other 4.6 m.
fn two_gaps(near: usize, far: usize) -> Scene {
    let mut scene = Scene::new(6.0, 8.0);
    let top = |y: f64, cells: usize| y + cells as f64 * RES;
    for y in [[0.0, 3.25], [top(3.25, near), 6.25], [top(6.25, far), 8.0]] {
        scene.put([3.0, 3.1, y[0], y[1]]);
    }
    scene
}

/// The disc that the way left is for fits a gap of 11 cells and not one of 10, the next one those of 8.
const FITS: usize = 11;

fn nearest(search: &mut CurveAStar, scene: &Scene, start: Pose2) -> CurveNearest {
    let cost = scene.cost();
    let goal = CurveGoal::place((3.6, 1.9), 0.1);
    let end = search.plan(&CurveFloor::new(&cost), start, &goal);
    end.unwrap_err().nearest.unwrap()
}

/// One cell of a gap comes and goes, and with it the nearest place: the base stays with the first.
#[test]
fn a_place_is_held_while_a_gap_is_wider_and_narrower_by_a_cell() {
    let mut search = CurveAStar::new(params(BOX));
    let start = pose(1.2, 4.5, 90.0);
    for first in [FITS, FITS - 1] {
        let mut hold: Option<CurveHold> = None;
        let mut places = Vec::new();
        for map in 0..6u64 {
            let cells = if map % 2 == 0 {
                first
            } else {
                2 * FITS - 1 - first
            };
            let near = nearest(&mut search, &two_gaps(cells, FITS), start);
            places.push(near.at.y_m);
            let new = CurveHold::new(&search, near);
            match &mut hold {
                Some(hold) => assert!(!hold.yields_to(&new, map), "{first}, {map}"),
                None => hold = Some(new),
            }
        }
        // By itself each search goes to the other gap.
        assert!(
            places.windows(2).all(|w| (w[0] - w[1]).abs() > 2.0),
            "{places:?}"
        );
    }
}

/// The gap before which it waits is walled up: it goes to the other, but not for one map, on which somebody
/// may have walked by.
#[test]
fn a_place_whose_gap_is_shut_is_given_up_on_the_second_map() {
    let mut search = CurveAStar::new(params(BOX));
    let start = pose(1.2, 4.5, 90.0);
    let mut look = |near, far| {
        let near = nearest(&mut search, &two_gaps(near, far), start);
        CurveHold::new(&search, near)
    };
    let (both, one, other) = (look(FITS - 1, FITS), look(FITS - 1, 0), look(0, FITS));
    assert!(both.place().at.y_m > 6.0 && one.place().at.y_m < 4.0);
    let mut hold = both.clone();
    assert!(!hold.yields_to(&one, 1) && !hold.yields_to(&one, 1));
    assert!(hold.is_in_doubt());
    assert!(!hold.yields_to(&both, 2), "they have walked on");
    assert!(!hold.is_in_doubt());
    assert!(!hold.yields_to(&one, 3) && hold.yields_to(&one, 4));
    // Walled up behind its back, the gap that it does not wait for changes nothing.
    let mut hold = both;
    assert!(!hold.yields_to(&other, 1) && !hold.yields_to(&other, 2));
}

/// A wall across the room, between the base and the place that it is on its way to: nothing is shut there.
#[test]
fn a_place_that_is_cut_off_from_the_base_is_given_up_on_the_second_map() {
    let mut search = CurveAStar::new(params(BOX));
    let start = pose(1.2, 4.5, 90.0);
    // The gap on its side is a cell too narrow for the disc: it is on its way to the other one.
    let mut look = |walls: &[[f64; 2]]| {
        let mut scene = two_gaps(FITS - 1, FITS);
        for x in walls {
            scene.put([x[0], x[1], 5.3, 5.4]);
        }
        let near = nearest(&mut search, &scene, start);
        CurveHold::new(&search, near)
    };
    let (open, door, shut) = (
        look(&[]),
        look(&[[0.0, 1.5], [2.05, 3.0]]),
        look(&[[0.0, 3.0]]),
    );
    let at = [&open, &door, &shut].map(|h| h.place().at.y_m);
    assert!(at[0] > 6.0 && at[1] < 5.3 && at[2] < 4.0, "{at:?}");
    let mut hold = open.clone();
    assert!(!hold.yields_to(&shut, 1) && !hold.yields_to(&shut, 1));
    assert!(!hold.yields_to(&open, 2), "they have walked on");
    assert!(!hold.yields_to(&shut, 3) && hold.yields_to(&shut, 4));
    // With a door that the base may just get through it is not.
    let mut hold = open;
    assert!((1..5).all(|map| !hold.yields_to(&door, map)));
}

/// A wall opens where not even a much narrower base got through, or a door that kept the base from a place
/// nearer to the goal: it goes there at once.
#[test]
fn a_place_gives_way_to_one_that_was_not_there_before() {
    let mut search = CurveAStar::new(params(BOX));
    let mut look = |scene: &Scene, start| {
        let near = nearest(&mut search, scene, start);
        CurveHold::new(&search, near)
    };
    let start = pose(1.2, 4.5, 90.0);
    let mut hold = look(&two_gaps(0, FITS), start);
    let new = look(&two_gaps(FITS, FITS), start);
    assert!(new.place().at.y_m < 4.0 && hold.yields_to(&new, 1));

    // In a room of its own before all that, whose door is a cell too narrow at first.
    let start = pose(1.0, 1.0, 90.0);
    let mut behind = |door: f64| {
        let mut scene = two_gaps(FITS - 1, FITS);
        for x in [[0.0, 1.5], [1.5 + door, 3.0]] {
            scene.put([x[0], x[1], 2.0, 2.1]);
        }
        look(&scene, start)
    };
    let (mut hold, new) = (behind(0.55), behind(0.7));
    let (at, on) = (hold.place().at.y_m, new.place().at.y_m);
    assert!(at < 2.2 && on > 5.0, "{at}, {on}");
    assert!(hold.yields_to(&new, 1));
}

#[test]
fn a_goal_may_be_a_heading_or_any_test_of_a_pose() {
    let scene = two_rooms(0.9);
    let start = pose(1.2, 1.0, 180.0);
    let pose_goal = CurveGoal::pose(pose(4.5, 2.5, 217.0), 0.1);
    let legs = plan(&scene, None, None, start, &pose_goal).unwrap();
    assert!(pose_goal.will_do(legs.last().unwrap().to()));
    let accepts = |p: Pose2| p.x_m > 2.6 && p.theta_rad.abs() < 0.03 && (p.y_m - 2.0).abs() < 0.04;
    let first = CurveGoal::first((3.0, 2.0), Some(0.0), &accepts);
    let legs = plan(&scene, None, None, start, &first).unwrap();
    assert!(accepts(legs.last().unwrap().to()));
    let there = CurveGoal::place((start.x_m, start.y_m), 0.1);
    assert_eq!(plan(&scene, None, None, start, &there), Ok(Vec::new()));
}

/// In slices of any size comes out what one call gives, a refusal too.
#[test]
fn a_search_in_slices_ends_as_one_call_does() {
    let start = pose(1.2, 1.0, 180.0);
    let goal = CurveGoal::place((4.5, 3.0), 0.1);
    for gap_m in [0.8, 0.0] {
        let scene = two_rooms(gap_m);
        let cost = scene.cost();
        let mut floor = CurveFloor::new(&cost);
        floor.back = Some(&cost);
        let mut planner = CurveAStar::new(params(BOX));
        let whole = planner.plan(&floor, start, &goal);
        assert_eq!(whole.is_ok(), gap_m > 0.0);
        for slice in [1, 7, 1000] {
            planner.begin(&floor, start, &goal).unwrap();
            let mut calls = 0;
            let end = loop {
                calls += 1;
                if let CurveProgress::Done(end) = planner.go_on(&goal, slice) {
                    break end;
                }
            };
            assert_eq!(end, whole, "slices of {slice}");
            assert!(slice == 1000 || calls > 5, "{calls} calls");
        }
    }
}

/// With its right side 2 cm on a wall and with a post under its rear corner it drives off, and
/// nothing under it gets deeper.
#[test]
fn a_start_on_something_only_moves_away_from_it() {
    let goal = CurveGoal::place((4.5, 2.5), 0.15);
    let start = pose(2.0, 2.0, 0.0);
    for post in [[1.70, 2.6, 1.60, 1.71], [1.45, 1.55, 1.65, 1.75]] {
        let mut scene = Scene::new(6.0, 4.0);
        scene.put(post);
        let cost = scene.cost();
        let floor = CurveFloor::new(&cost);
        let legs = CurveAStar::new(params(BOX))
            .plan(&floor, start, &goal)
            .unwrap_or_else(|u| panic!("{u:?}"));
        let on: Vec<(f64, f64)> = things(&cost, &[])
            .into_iter()
            .filter(|&(x, y)| room(BOX, start, x, y) <= 0.0)
            .collect();
        assert!(!on.is_empty());
        let depth = |at: Pose2| {
            on.iter()
                .map(|t| -room(BOX, at, t.0, t.1))
                .fold(0.0, f64::max)
        };
        let first = depth(start);
        for leg in &legs {
            for k in 0..=100 {
                let now = depth(leg.at(f64::from(k) / 100.0));
                assert!(now <= first + 2e-3, "{now} after {first}: {}", gears(&legs));
            }
        }
        assert_eq!(depth(legs.last().unwrap().to()), 0.0);
    }
}

/// The guard admits every turn that is planned and, up to where it would sweep past the end of a
/// leg, every metre, given the same map and points.
#[test]
fn the_guard_admits_what_is_planned() {
    let mut scene = two_rooms(0.68);
    scene.size = SLIM;
    let seen = scene.points();
    let cost = scene.cost();
    let points = Points::new(&cost, seen.iter().copied());
    let areas = Areas {
        points: Some(&points),
        ..Areas::default()
    };
    let guard = GuardParams {
        footprint: outline(SLIM),
        unknown_policy: UnknownPolicy::Forbid,
        ..GuardParams::default()
    };
    let base = DiffDriveBase { limits: LIMITS };
    let mut asked = 0;
    for (start, goal) in [
        (pose(1.5, 1.4, 90.0), (4.5, 2.6)),
        (pose(4.6, 3.0, 0.0), (1.2, 1.0)),
    ] {
        let legs = plan(
            &scene,
            Some(&seen),
            Some(&cost),
            start,
            &CurveGoal::place(goal, 0.1),
        );
        for leg in legs.unwrap() {
            let sign = if leg.gear == Gear::Back { -1.0 } else { 1.0 };
            let v = 0.05 * sign;
            let (cmd, past_m) = match leg.gear {
                Gear::Turn => (
                    DiffTwist {
                        v: 0.0,
                        w: 0.3f64.copysign(leg.length),
                    },
                    0.0,
                ),
                _ => (
                    DiffTwist {
                        v,
                        w: v * leg.curvature,
                    },
                    0.03,
                ),
            };
            for k in 0..20 {
                let share = f64::from(k) / 20.0;
                if (1.0 - share) * leg.metres() < past_m {
                    continue;
                }
                let aimed = Aimed {
                    cmd,
                    turn_to: (leg.gear == Gear::Turn).then_some(leg.to().theta_rad),
                };
                let (_, verdict) =
                    guard_zoned(aimed, leg.at(share), Some(&cost), 0, areas, &base, &guard);
                assert!(
                    !matches!(verdict, Verdict::Stopped(_)),
                    "{verdict:?} at {share} of {leg:?}"
                );
                asked += 1;
            }
        }
    }
    assert!(asked > 100, "{asked}");
}

/// A search with no room for one more state ends, and says that it gave up.
#[test]
fn a_search_out_of_states_gives_up() {
    let cost = two_rooms(0.8).cost();
    let goal = CurveGoal::place((4.5, 3.0), 0.1);
    for max_states in [0, 1, 50] {
        let mut planner = CurveAStar::new(CurveParams {
            max_states,
            ..params(BOX)
        });
        let end = planner.plan(&CurveFloor::new(&cost), pose(1.2, 1.0, 180.0), &goal);
        let u = end.unwrap_err();
        assert!(u.gave_up && u.nearest.is_some(), "{max_states}: {u:?}");
        assert_eq!(planner.states(), max_states.max(1));
    }
}

/// Read by the cells of `cost`, those of another grid would lie elsewhere.
#[test]
fn points_and_floor_by_other_cells_are_refused() {
    let cost = two_rooms(0.8).cost();
    let fine = Grid::new(0.0, 0.0, RES / 2.0, 2 * cost.width, 2 * cost.height, 0u8);
    let points = Points::new(&fine, [(3.0, 1.0)]);
    let (start, goal) = (pose(1.2, 1.0, 0.0), CurveGoal::place((1.8, 1.0), 0.1));
    let mut planner = CurveAStar::new(params(BOX));
    let mut by_points = CurveFloor::new(&cost);
    by_points.points = Some(&points);
    let mut by_floor = CurveFloor::new(&cost);
    by_floor.back = Some(&fine);
    for floor in [by_points, by_floor] {
        let u = planner.plan(&floor, start, &goal).unwrap_err();
        assert_eq!((u.error, u.nearest), (PlanError::StartOffGrid, None));
    }
    assert!(planner.plan(&CurveFloor::new(&cost), start, &goal).is_ok());
}

/// Begun for any heading and gone on with for one: a turn is made as far as it was looked at. Up a
/// lane as wide as the base there is none by a quarter.
#[test]
fn no_turn_goes_farther_than_was_looked_at() {
    let mut scene = Scene::new(6.0, 5.0);
    scene.put([0.0, 2.65, 2.0, 5.0]);
    scene.put([3.35, 6.0, 2.0, 5.0]);
    let cost = scene.cost();
    let across = |p: Pose2| p.y_m > 3.0 && p.theta_rad.abs() < 0.1;
    let begun = CurveGoal::first((3.0, 3.2), None, &across);
    let mut goal = begun;
    goal.yaw = Some(91f64.to_radians());
    let mut planner = CurveAStar::new(params(BOX));
    planner
        .begin(&CurveFloor::new(&cost), pose(3.0, 1.0, 0.0), &begun)
        .unwrap();
    let end = loop {
        if let CurveProgress::Done(end) = planner.go_on(&goal, SLICE) {
            break end;
        }
    };
    assert!(end.is_err(), "{}", gears(&end.unwrap()));
}

/// Half a step off the heading asked for, beside the goal and in a lane with room for no more than
/// that turn: it is made, though the heading before it is the nearest to it that the search has.
#[test]
fn the_exact_heading_is_turned_to_from_the_nearest() {
    let mut scene = Scene::new(4.0, 2.0);
    scene.put([0.0, 4.0, 0.0, 0.64]);
    scene.put([0.0, 4.0, 1.36, 2.0]);
    let seen = scene.points();
    let mut goal = CurveGoal::pose(pose(2.0, 1.03, 0.0), 0.05);
    goal.within_rad = 0.01;
    for deg in [2.4, -2.4] {
        let legs = plan(&scene, Some(&seen), None, pose(2.0, 1.0, deg), &goal).unwrap();
        assert_eq!(legs.len(), 1, "{}", gears(&legs));
    }
}

/// A lane with 2 cm on both sides, too little for a turn or an arc, and 2.7 m deep: the most that it
/// goes back at once has to be as long.
#[test]
fn it_goes_back_no_farther_at_once_than_it_may() {
    let mut scene = Scene::new(6.0, 4.0);
    scene.put([2.0, 6.0, 0.0, 1.67]);
    scene.put([2.0, 6.0, 2.33, 4.0]);
    scene.put([5.0, 6.0, 0.0, 4.0]);
    let cost = scene.cost();
    let points = Points::new(&cost, scene.points());
    let mut floor = CurveFloor::new(&cost);
    (floor.points, floor.back) = (Some(&points), Some(&cost));
    let goal = CurveGoal::place((1.0, 1.0), 0.15);
    for (back_max_m, found) in [(1.5, false), (4.0, true)] {
        let mut planner = CurveAStar::new(CurveParams {
            back_max_m,
            ..params(BOX)
        });
        let end = planner.plan(&floor, pose(4.7, 2.0, 0.0), &goal);
        assert_eq!(end.is_ok(), found, "{back_max_m}: {end:?}");
        assert!(!end.is_err_and(|u| u.gave_up));
    }
}

/// A round base with something 2 cm inside its rim: a turn sweeps nothing new, so it turns away and
/// leaves, and turns by less than a step of the search's too. The guard admits both.
#[test]
fn a_round_base_turns_where_it_touches() {
    let mut cost = Grid::new(0.0, 0.0, RES, 80, 80, 0u8);
    cost.data[40 * 80 + 48] = LETHAL;
    let (x, y) = cost.center(40, 40);
    let round = CostParams::default().footprint;
    for (ix, iy) in (0..80 * 80).map(|i| (i % 80, i / 80)) {
        let (cx, cy) = cost.center(ix, iy);
        let far_m = (cx - x - 0.4).hypot(cy - y);
        if (0.01..=round.inscribed_m()).contains(&far_m) {
            cost.data[iy * 80 + ix] = INSCRIBED;
        }
    }
    let start = pose(x, y, 0.0);
    let mut planner = CurveAStar::new(CurveParams {
        limits: LIMITS,
        ..CurveParams::default()
    });
    let askew = |p: Pose2| p.x_m == x && (p.theta_rad - 0.14).abs() < 0.01;
    let guard = GuardParams::default();
    assert_eq!(guard.footprint, round);
    for goal in [
        CurveGoal::place((x - 1.0, y), 0.1),
        CurveGoal::first((x, y), Some(0.14), &askew),
    ] {
        let legs = planner.plan(&CurveFloor::new(&cost), start, &goal).unwrap();
        assert_eq!(legs[0].gear, Gear::Turn, "{}", gears(&legs));
        let aimed = Aimed {
            cmd: DiffTwist {
                v: 0.0,
                w: 0.3f64.copysign(legs[0].length),
            },
            turn_to: Some(legs[0].to().theta_rad),
        };
        let base = DiffDriveBase { limits: LIMITS };
        let areas = Areas::default();
        let (_, verdict) = guard_zoned(aimed, start, Some(&cost), 0, areas, &base, &guard);
        assert!(!matches!(verdict, Verdict::Stopped(_)), "{verdict:?}");
    }
}

/// Nose nearly at a wall the turn centre is in the ring round it, where the guard lets it drive off.
#[test]
fn a_base_parked_nose_to_a_wall_drives_off() {
    let mut scene = Scene::new(6.0, 4.0);
    scene.put([4.0, 4.1, 0.0, 4.0]);
    let cost = scene.cost();
    let start = pose(3.77, 2.0, 0.0);
    assert_eq!(cost.at_xy(start.x_m, start.y_m), Some(INSCRIBED));
    let goal = CurveGoal::place((2.0, 2.0), 0.1);
    assert!(plan(&scene, None, Some(&cost), start, &goal).is_ok());
}

/// The guard stops a base whose turn centre comes into that ring, so no way leads there though the
/// outline has room: not in steps, and not by the last legs onto the goal.
#[test]
fn no_way_leads_into_the_ring_round_a_wall() {
    let mut scene = Scene::new(4.0, 2.0);
    scene.put([2.2, 4.0, 0.0, 2.0]);
    let cost = scene.cost();
    let is_ring = |p: Pose2| cost.at_xy(p.x_m, p.y_m) >= Some(INSCRIBED);
    let (before, near) = (pose(1.86, 1.0, 0.0), pose(1.96, 1.0, 0.0));
    assert!(!is_ring(before) && is_ring(near));
    let start = pose(1.0, 1.0, 0.0);
    assert!(plan(&scene, None, None, start, &CurveGoal::pose(before, 0.02)).is_ok());
    let goal = CurveGoal::first((near.x_m, near.y_m), Some(0.0), &is_ring);
    let end = plan(&scene, None, None, start, &goal);
    assert!(end.is_err(), "{}", gears(&end.unwrap()));
}

#[test]
fn a_goal_in_a_wall_or_off_the_grid_is_told_apart() {
    let cost = two_rooms(0.8).cost();
    let mut planner = CurveAStar::new(CurveParams {
        max_states: 50,
        ..params(BOX)
    });
    for (at, error) in [
        ((3.05, 1.0), PlanError::GoalInLethal),
        ((7.0, 1.0), PlanError::GoalOffGrid),
        ((4.5, 0.2), PlanError::NoPath),
    ] {
        let goal = CurveGoal::place(at, 0.05);
        let end = planner.plan(&CurveFloor::new(&cost), pose(1.2, 1.0, 0.0), &goal);
        assert_eq!(end.unwrap_err().error, error, "{at:?}");
    }
}

#[test]
fn a_goal_pose_without_a_heading_is_a_place() {
    let at = Pose2::from([4.5, 2.5, f64::NAN]);
    let goal = CurveGoal::pose(at, 0.1);
    assert_eq!(goal.yaw, None);
    let end = plan(&two_rooms(0.8), None, None, pose(1.2, 1.0, 0.0), &goal);
    assert!(end.is_ok(), "{end:?}");
}
