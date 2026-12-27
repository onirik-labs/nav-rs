use super::*;
use crate::controller::{ControlInput, Controller};
use crate::costmap::{CostParams, costmap};
use crate::follow::{Base, FollowParams, Limits};
use crate::follow_legs::LegFollower;
use crate::guard::{Aimed, Areas, GuardParams, Verdict, guard_zoned};
use crate::planner::{first_blocked, path_length, plan_valid};
use crate::sim::{Noise, room as walled};
use crate::test_support::{OCC, base, pose};

/// A body 0.705 m by 0.584 m, most of it behind the axle, padded: 0.654 m wide.
const TAIL: Footprint = Footprint::Rect {
    x_min_m: -0.528,
    x_max_m: 0.247,
    y_min_m: -0.327,
    y_max_m: 0.327,
};
const TRACK_M: f64 = 0.01;

/// An 8 m room, and a frame in it, turned `deg` about a point off every cell's centre: walls are
/// given in that frame and seen every 5 mm on all their faces.
struct World {
    deg: f64,
    seen: Vec<(f64, f64)>,
}

impl World {
    const O: (f64, f64) = (0.01, 0.0);

    fn new(deg: f64) -> Self {
        Self {
            deg,
            seen: Vec::new(),
        }
    }

    /// A wall 0.2 m thick right across at `x`, with a gap `wide` in its middle.
    fn door(self, x: f64, wide: f64) -> Self {
        let half = wide / 2.0;
        self.block((x - 0.1, half), (x + 0.1, 6.0))
            .block((x - 0.1, -6.0), (x + 0.1, -half))
    }

    /// Three such walls one after the other, their gaps at `ys`.
    fn doors(ys: [f64; 3], wide: [f64; 3]) -> Self {
        let mut w = Self::new(13.0);
        for ((x, y), wide) in [-1.2, 0.8, 2.8].into_iter().zip(ys).zip(wide) {
            w = w
                .block((x - 0.1, y + wide / 2.0), (x + 0.1, 8.0))
                .block((x - 0.1, -8.0), (x + 0.1, y - wide / 2.0));
        }
        w
    }

    fn block(mut self, lo: (f64, f64), hi: (f64, f64)) -> Self {
        let steps = |a: f64, b: f64| {
            let n = ((b - a) / 0.005).round() as usize;
            (0..=n).map(move |k| a + (b - a) * k as f64 / n as f64)
        };
        let faces = steps(lo.0, hi.0)
            .flat_map(|x| [(x, lo.1), (x, hi.1)])
            .chain(steps(lo.1, hi.1).flat_map(|y| [(lo.0, y), (hi.0, y)]));
        let yaw = self.deg.to_radians();
        self.seen.extend(faces.map(|p| at(Self::O, yaw, p)));
        self
    }

    fn pose(&self, x: f64, y: f64, deg: f64) -> Pose2 {
        let (x, y) = at(Self::O, self.deg.to_radians(), (x, y));
        pose(x, y, deg + self.deg)
    }

    /// A path's points in the walls' frame.
    fn local(&self, path: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let yaw = self.deg.to_radians();
        path.iter().map(|&p| along(Self::O, yaw, p)).collect()
    }

    fn cost(&self) -> Grid<u8> {
        self.cost_in(8.0)
    }

    /// The map of a room `side` metres wide.
    fn cost_in(&self, side: f64) -> Grid<u8> {
        let mut g = walled(side, 0.05, &[]);
        for &(x, y) in &self.seen {
            if let Some((ix, iy)) = g.cell_of(x, y) {
                g.data[iy * g.width + ix] = OCC;
            }
        }
        costmap(
            &g,
            &CostParams {
                footprint: TAIL,
                ..CostParams::default()
            },
        )
    }

    /// A plan of [`Through`], which [`SpinAStar`] has none for, looked over: one leg goes through
    /// the wall at x 0, clear of what is seen and `TRACK_M` more; the other legs are clear on the
    /// map; and the base can make every turn, so it drives each leg forwards. That leg's ends, in
    /// the walls' frame.
    fn plan(&self, start: Pose2, goal: Pose2) -> Result<[(f64, f64); 2], Refused> {
        let cost = self.cost();
        let mut p = planner();
        assert_eq!(p.spin.plan(&cost, start, goal), Err(PlanError::NoPath));
        let path = p.plan_or_nearest(&cost, &self.seen, start, goal)?;
        assert_eq!(path[0], (start.x_m, start.y_m));
        let cells: Vec<Cell> = self.seen.iter().map(|&(x, y)| (0, x, y)).collect();
        let (mut yaw, mut leg) = (start.theta_rad, None);
        for (w, l) in path.windows(2).zip(self.local(&path).windows(2)) {
            let (a, to) = (w[0], bearing(w[0], w[1]));
            let clear = wrap(to - yaw).abs() <= LEG_YAW_TOL_RAD
                || both_ways(yaw, to)
                    .into_iter()
                    .any(|by| !arc_held(&TAIL, &cells, cost.res, a, yaw, by, by));
            assert!(clear, "the turn at {a:?} from {yaw} to {to}: {path:?}");
            yaw = to;
            if (l[0].0 < 0.0) == (l[1].0 < 0.0) {
                assert_eq!(first_blocked(w, &cost, &TAIL), None, "{path:?}");
                continue;
            }
            assert!(leg.is_none(), "one leg through: {path:?}");
            leg = Some([l[0], l[1]]);
            for k in 0..=400 {
                let t = f64::from(k) / 400.0;
                let q = (a.0 + t * (w[1].0 - a.0), a.1 + t * (w[1].1 - a.1));
                assert!(!TAIL.holds_any(&cells, q.0, q.1, to, TRACK_M), "at {q:?}");
            }
        }
        assert_eq!(path.last(), Some(&(goal.x_m, goal.y_m)));
        self.drive(&cost, &path, start);
        Ok(leg.expect("a leg through"))
    }

    /// [`LegFollower`] takes the base to the path's end, and the guard, which sees the walls too,
    /// stops it nowhere.
    fn drive(&self, cost: &Grid<u8>, path: &[(f64, f64)], mut at: Pose2) {
        let seen = Points::new(cost, self.seen.iter().copied());
        let guard = GuardParams {
            footprint: TAIL,
            ..GuardParams::default()
        };
        let areas = Areas {
            points: Some(&seen),
            ..Areas::default()
        };
        let mut legs = LegFollower::new(FollowParams::default());
        for _ in 0..4000 {
            let step = legs.step(
                &base(),
                &ControlInput {
                    pose: at,
                    path,
                    legs: &[],
                    goal_yaw: f64::NAN,
                    crop: Some(cost),
                    movers: &[],
                    dt: 0.05,
                    footprint: TAIL,
                },
            );
            if legs.done() {
                return;
            }
            let aimed = Aimed {
                cmd: step.cmd,
                turn_to: legs.turning_to(),
            };
            let (cmd, v) = guard_zoned(aimed, at, Some(cost), 0, areas, &base(), &guard);
            assert!(!matches!(v, Verdict::Stopped(_)), "{v:?} at {at:?}");
            at = base().step(at, cmd, 0.05);
        }
        panic!("not there yet: {at:?} along {path:?}");
    }
}

fn planner() -> Through {
    let opts = PlanOpts {
        footprint: TAIL,
        ..PlanOpts::default()
    };
    Through::new(SpinAStar::new(opts, Limits::default()), TRACK_M)
}

/// How far a leg's heading is off the way straight through, degrees.
fn off_deg([a, b]: [(f64, f64); 2]) -> f64 {
    bearing(a, b).to_degrees().abs()
}

/// A door of 0.73 m, 13 deg off the grid: one leg through it, square to the wall within a degree,
/// from a metre before the place where the base can no longer turn.
#[test]
fn a_door_at_any_angle_is_crossed_on_one_straight_leg() {
    for deg in [13.0, 8.0, 90.0 + 13.0] {
        let w = World::new(deg).door(0.0, 0.73);
        let leg = w
            .plan(w.pose(-1.7, 0.5, -20.0), w.pose(1.8, 0.3, f64::NAN))
            .expect("a way through");
        assert!(off_deg(leg) < 1.0, "{leg:?}");
        // The corner circle of 0.62 m leaves the jambs' near corners 0.60 m before its middle.
        assert!(leg[0].0 < -1.55 && leg[1].0 > 0.55, "{leg:?}");
    }
}

/// A door of 0.68 m is wider than the box, not than what the box needs once it is off its line
/// and the scan has gaps: refused, with the room there, the need and the place.
#[test]
fn a_door_too_narrow_is_refused_with_the_room_and_the_need() {
    let w = World::new(13.0).door(0.0, 0.68);
    let (start, goal) = (w.pose(-1.5, 0.3, -10.0), w.pose(1.5, 0.0, f64::NAN));
    let r = w.plan(start, goal).unwrap_err();
    assert_eq!(r.unreached.error, PlanError::NoPath);
    assert!(r.unreached.nearest.is_some());
    let t = r.tight.expect("the door");
    assert_eq!(t.why, TightWhy::Narrow);
    assert!((t.room_m - 0.68).abs() < 0.005, "{t:?}");
    // 0.654 m, the base off its line, and 1.5 m off at both sides a beam's step.
    let need = 0.654 + 2.0 * (TRACK_M + 1.5 * SCAN_STEP_RAD);
    assert!((t.need_m - need).abs() < 0.005, "{t:?}, {need}");
    // Between the jambs, which are as near at their one end as at the other.
    assert!(dist(t.at, World::O) < 0.12, "{t:?}");
    assert!(t.to_string().starts_with("too narrow: 0.68 m of room"));
    let mut p = planner();
    (p.track_m, p.scan_step_rad) = (0.0, 0.0);
    assert!(p.plan_or_nearest(&w.cost(), &w.seen, start, goal).is_ok());
}

/// From farther off the beams lie farther apart, and the same door may be narrower than it looks.
#[test]
fn what_a_scan_may_have_missed_grows_with_the_range() {
    let w = World::new(13.0).door(0.0, 0.73);
    let (start, goal) = (w.pose(-3.0, 0.3, -5.0), w.pose(1.5, 0.0, f64::NAN));
    let t = w.plan(start, goal).unwrap_err().tight.expect("the door");
    assert_eq!(t.why, TightWhy::Narrow);
    let mut p = planner();
    p.scan_step_rad = 0.0;
    assert!(p.plan_or_nearest(&w.cost(), &w.seen, start, goal).is_ok());
    p.scan_step_rad = f64::NAN;
    let r = p.plan_or_nearest(&w.cost(), &w.seen, start, goal);
    assert_eq!(r.unwrap_err().tight, None);
}

/// 0.75 m before the narrowest place, off its middle and its heading: nearer than the leg's usual
/// lead. In the open and with walls behind and beside that leave no whole turn, the base turns
/// where it stands or a little on, and never away from the door.
#[test]
fn a_start_close_to_the_door_needs_no_longer_lead() {
    let open = || World::new(13.0).door(0.0, 0.73);
    let closet = open()
        .block((-1.6, 0.55), (-0.1, 0.6))
        .block((-1.6, -0.6), (-0.1, -0.55))
        .block((-1.6, -0.6), (-1.5, 0.6));
    for (w, y, deg) in [
        (open(), 0.0, 10.0),
        (open(), 0.08, -15.0),
        (open(), 0.25, 20.0),
        (closet, 0.02, 8.0),
    ] {
        let start = w.pose(-0.75, y, deg);
        let leg = w
            .plan(start, w.pose(1.8, 0.0, f64::NAN))
            .unwrap_or_else(|r| panic!("{y} {deg}: {:?}", r.tight));
        assert!(leg[0].0 > -0.8 && off_deg(leg) < 10.0, "{leg:?}");
    }
}

/// The wrong way round in a closet 1.1 m wide, the door behind: the base would have to back up. Past the door a strip as narrow, or a second door, is no way on either.
#[test]
fn a_refusal_names_what_is_missing() {
    let sides = |w: World, x0: f64, x1: f64| {
        w.block((x0, 0.55), (x1, 0.6))
            .block((x0, -0.6), (x1, -0.55))
    };
    let door = || World::new(13.0).door(0.0, 0.73);
    let why = |w: World, deg: f64, to: f64| {
        let start = w.pose(-0.9, 0.0, deg);
        let r = w.plan(start, w.pose(to, 0.0, f64::NAN)).unwrap_err();
        let t = r.tight.expect("the door");
        assert!(t.room_m > t.need_m, "{t:?}");
        t.why
    };
    let before = sides(door(), -2.5, -0.1).block((-2.6, -0.6), (-2.5, 0.6));
    assert_eq!(why(before, 180.0, 1.8), TightWhy::NoEntry);
    let after = sides(door(), 0.1, 3.0);
    assert_eq!(why(after, 10.0, 1.8), TightWhy::NoExit);
    // Not in line with the first, or the base drives straight on through it.
    let two = door()
        .block((1.9, 0.88), (2.1, 6.0))
        .block((1.9, -6.0), (2.1, 0.146));
    let mut p = planner();
    p.scan_step_rad = 0.0;
    let (start, goal) = (two.pose(-0.9, 0.0, 10.0), two.pose(3.0, 0.0, f64::NAN));
    let r = p.plan_or_nearest(&two.cost(), &two.seen, start, goal);
    let t = r.unwrap_err().tight.expect("the first door");
    assert_eq!(t.why, TightWhy::NoWayOn);
    assert!(dist(t.at, World::O) < 0.12, "{t:?}");
}

/// A leg is driven the way the base faces on it, past nothing as near as the outline and what it is
/// grown by for it, with the centre where a base may stand.
#[test]
fn a_leg_is_looked_at_all_the_way() {
    let (p, mut cost) = (planner(), World::new(0.0).cost());
    let (a, b) = ((-1.0, 0.0), (1.0, 0.0));
    let beside = |grow| Post {
        x: 0.0,
        y: 0.33,
        grow,
    };
    assert!(p.leg_clear(&cost, &[beside(0.0)], a, b, 0.0));
    assert!(!p.leg_clear(&cost, &[beside(0.01)], a, b, 0.0));
    assert!(!p.leg_clear(&cost, &[], b, a, 0.0), "backwards");
    let (ix, iy) = cost.cell_of(0.0, 0.0).unwrap();
    cost.data[iy * cost.width + ix] = crate::costmap::NO_INFORMATION;
    assert!(!p.leg_clear(&cost, &[], a, b, 0.0));
}

/// The way to a leg ends on its line. A start less than half a cell beside that is as good as there
/// for [`SpinAStar`], but no start for the leg.
#[test]
fn the_way_to_a_leg_ends_on_its_line() {
    let (cost, mut p) = (World::new(0.0).cost(), planner());
    let entry = (0.0, 0.0);
    let way = p.way_onto(&cost, pose(-1.0, 0.4, 0.0), entry, 0.2);
    assert_eq!(way.expect("open floor").last(), Some(&entry));
    assert_eq!(p.way_onto(&cost, pose(0.0, 0.02, 0.0), entry, 0.2), None);
}

/// Wherever [`SpinAStar`] has a plan it is the plan, and any refusal but no path is its own.
#[test]
fn a_plan_that_needs_no_leg_is_left_alone() {
    let mut rnd = Noise::new(17);
    let mut draw = |r: f64| r * (2.0 * rnd.uniform() - 1.0);
    let mut p = planner();
    let mut spin = p.spin.clone();
    let mut planned = 0;
    for _ in 0..5 {
        let mut w = World::new(0.0);
        for _ in 0..5 {
            let (x, y) = (draw(3.0), draw(3.0));
            w = w.block((x, y), (x + 0.3, y + 0.2));
        }
        let cost = w.cost();
        for _ in 0..10 {
            let start = pose(draw(3.3), draw(3.3), draw(180.0));
            let goal = pose(draw(3.3), draw(3.3), draw(180.0));
            match spin.plan_or_nearest(&cost, start, goal) {
                Ok(path) => {
                    planned += 1;
                    let got = p.plan_or_nearest(&cost, &w.seen, start, goal);
                    assert_eq!(got, Ok(path));
                }
                Err(unreached) if unreached.error != PlanError::NoPath => {
                    let got = p.plan_or_nearest(&cost, &w.seen, start, goal);
                    let tight = None;
                    assert_eq!(got, Err(Refused { unreached, tight }));
                }
                Err(_) => {}
            }
        }
    }
    assert!(planned > 20, "{planned}");
}

/// With no points the leg is fitted to the cells' centres, and is clear by the map's own check.
#[test]
fn without_points_the_cells_are_what_a_leg_stays_off() {
    let w = World::new(13.0).door(0.0, 0.73);
    let (start, goal) = (w.pose(-1.5, 0.3, -10.0), w.pose(1.5, 0.0, f64::NAN));
    let (cost, mut p) = (w.cost(), planner());
    (p.track_m, p.scan_step_rad) = (0.0, 0.0);
    assert_eq!(p.spin.plan(&cost, start, goal), Err(PlanError::NoPath));
    let path = Planner::plan(&mut p, &cost, start, goal).expect("a way through");
    assert!(plan_valid(&path, &cost, &TAIL), "{path:?}");
    assert!(path_length(&path) < 5.0, "{path:?}");
}

/// The first search tells which spots the base gets to: no other is made for the rest, nor for the
/// way on from where it got to by itself.
#[test]
fn a_refusal_costs_few_searches() {
    for (wide, why, searches) in [
        ([0.72; 3], TightWhy::NoWayOn, 3),
        ([0.8, 0.8, 0.6], TightWhy::Narrow, 1),
    ] {
        let w = World::doors([0.0; 3], wide);
        let mut p = planner();
        p.scan_step_rad = 0.0;
        let (start, goal) = (w.pose(-3.0, 0.3, 30.0), w.pose(4.0, 0.0, f64::NAN));
        let refused = p.plan_or_nearest(&w.cost_in(10.0), &w.seen, start, goal);
        let tight = refused.unwrap_err().tight;
        assert_eq!(tight.map(|t| t.why), Some(why));
        assert_eq!(p.spin.searches(), searches, "{wide:?}");
    }
}

/// What the first search got to is what a search of its own gets to.
#[test]
fn a_spot_is_reached_as_a_plan_reaches_it() {
    let w = World::doors([0.0; 3], [0.72; 3]);
    let (cost, mut spin) = (w.cost_in(10.0), planner().spin);
    spin.opts.goal_tolerance_m = 0.0;
    let start = w.pose(-1.9, 0.3, 30.0);
    let refused = spin.plan(&cost, start, w.pose(4.0, 0.0, f64::NAN));
    assert_eq!(refused, Err(PlanError::NoPath));
    let reached = spin.take_reached();
    let mut rnd = Noise::new(5);
    let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
    let mut gets = [0, 0];
    for k in 0..400 {
        // Half of them about the start.
        let r = if k % 2 == 0 { 0.12 } else { 1.2 };
        let to = w.pose(-1.9 + draw(-r, r), 0.3 + draw(-r, r), draw(-180.0, 180.0));
        let there = spin.gets_to(&reached, to);
        assert_eq!(there, spin.plan(&cost, start, to).is_ok(), "{to:?}");
        gets[usize::from(there)] += 1;
    }
    assert!(gets[0] > 20 && gets[1] > 20, "{gets:?}");

    // Between two walls it holds none of the sixteen headings, but it drives on ahead.
    let w = World::new(13.0)
        .block((-1.0, 0.365), (3.0, 0.5))
        .block((-1.0, -0.5), (3.0, -0.365));
    let (cost, start) = (w.cost(), w.pose(0.0, 0.0, 0.0));
    let refused = spin.plan(&cost, start, w.pose(-2.0, 0.0, f64::NAN));
    assert_eq!(refused, Err(PlanError::NoPath));
    let reached = spin.take_reached();
    let to = w.pose(0.3, 0.0, 0.0);
    assert!(spin.gets_to(&reached, to) && spin.plan(&cost, start, to).is_ok());
}

/// What a leg and a refusal cost beside a plain search on the same 200 x 200 map, with no map kept
/// from a plan before. Run with `cargo test --release -p nav-rs time_a_leg -- --ignored --nocapture`.
#[test]
#[ignore = "timing: run it in release"]
fn time_a_leg_and_a_refusal() {
    let door = |wide| World::new(13.0).door(0.0, wide);
    let closet = door(0.73)
        .block((-2.5, 0.55), (-0.1, 0.6))
        .block((-2.5, -0.6), (-0.1, -0.55))
        .block((-2.6, -0.6), (-2.5, 0.6));
    for (what, w, from, to, scan) in [
        ("a door", door(0.73), (-1.5, 0.3, -10.0), 1.7, SCAN_STEP_RAD),
        (
            "a door 0.75 m off",
            door(0.73),
            (-0.75, 0.08, -15.0),
            1.7,
            SCAN_STEP_RAD,
        ),
        (
            "too narrow",
            door(0.68),
            (-1.5, 0.3, -10.0),
            1.7,
            SCAN_STEP_RAD,
        ),
        (
            "no turn onto a leg",
            closet,
            (-0.9, 0.0, 180.0),
            1.8,
            SCAN_STEP_RAD,
        ),
        (
            "three doors",
            World::doors([0.0; 3], [0.72; 3]),
            (-3.0, 0.3, 30.0),
            4.0,
            0.0,
        ),
        (
            "the first of three",
            World::doors([0.2, 0.0, 0.2], [0.72; 3]),
            (-3.0, 0.3, 30.0),
            4.0,
            0.0,
        ),
    ] {
        let cost = w.cost_in(10.0);
        let seen: Vec<_> = w.seen.iter().copied().step_by(5).collect();
        let start = w.pose(from.0, from.1, from.2);
        let goal = w.pose(to, 0.0, f64::NAN);
        let (mut plain, mut whole) = (Vec::new(), Vec::new());
        let mut out = String::new();
        for _ in 0..21 {
            let mut p = planner();
            p.scan_step_rad = scan;
            let mut spin = p.spin.clone();
            let t = std::time::Instant::now();
            assert!(spin.plan(&cost, start, goal).is_err());
            plain.push(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            let r = p.plan_or_nearest(&cost, &seen, start, goal);
            whole.push(t.elapsed().as_secs_f64() * 1e3);
            out = match r {
                Ok(path) => format!("{} points", path.len()),
                Err(r) => r.tight.map_or("nothing".into(), |t| t.to_string()),
            };
        }
        plain.sort_by(f64::total_cmp);
        whole.sort_by(f64::total_cmp);
        println!(
            "{what}: plain {:.1} ms, all {:.1} ms, at most {:.1} ms: {out}",
            plain[10], whole[10], whole[20]
        );
    }
}
