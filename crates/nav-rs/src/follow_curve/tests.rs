use std::f64::consts::FRAC_PI_2;

use super::*;
use crate::Grid;
use crate::costmap::{CostParams, UnknownPolicy, costmap};
use crate::follow::DiffDriveBase;
use crate::footprint::Footprint;
use crate::guard::{Aimed, GuardParams, Verdict, guard_aimed};
use crate::planner::{first_blocked, legs_blocked, legs_of, path_length, round_corners};
use crate::sim::room;

/// Longer than it is wide, most of it behind the turn centre.
const TAIL: Footprint = Footprint::Rect {
    x_min_m: -0.53,
    x_max_m: 0.25,
    y_min_m: -0.31,
    y_max_m: 0.31,
};
const LIMITS: Limits = Limits {
    v_max: 0.3,
    w_max: 0.8,
    a_lin: 0.5,
    a_ang: 2.0,
};
const DT: f64 = 0.05;

fn cost_of(g: &Grid<i8>) -> Grid<u8> {
    let cost = CostParams {
        footprint: TAIL,
        unknown_policy: UnknownPolicy::Forbid,
        ..CostParams::default()
    };
    costmap(g, &cost)
}

fn floor(walls: &[(f64, f64, f64, f64)]) -> Grid<u8> {
    cost_of(&room(8.0, 0.05, walls))
}

fn at(x_m: f64, y_m: f64, theta_rad: f64) -> Pose2 {
    Pose2 {
        x_m,
        y_m,
        theta_rad,
    }
}

fn input<'a>(pose: Pose2, legs: &'a [Leg], crop: &'a Grid<u8>) -> ControlInput<'a> {
    ControlInput {
        pose,
        path: &[],
        legs,
        goal_yaw: f64::NAN,
        crop: Some(crop),
        movers: &[],
        dt: DT,
        footprint: TAIL,
    }
}

/// One tick of a run: where the base was and what the guard let through.
#[derive(Clone, Copy, Debug)]
struct Tick {
    pose: Pose2,
    cmd: DiffTwist,
    room: f64,
}

/// `legs` driven from `pose` through the guard, `each` changing the base and its limits before a
/// tick. The ticks, how often the guard stopped it and where it ended.
fn drive(
    follower: &mut CurveFollower,
    legs: &[Leg],
    cost: &Grid<u8>,
    mut pose: Pose2,
    mut each: impl FnMut(usize, &mut Pose2, &mut Limits),
) -> (Vec<Tick>, usize, Pose2) {
    let guard = GuardParams {
        footprint: TAIL,
        unknown_policy: UnknownPolicy::Forbid,
        ..GuardParams::default()
    };
    let mut base = DiffDriveBase { limits: LIMITS };
    let (mut ticks, mut stops) = (Vec::new(), 0);
    for i in 0..4000 {
        each(i, &mut pose, &mut base.limits);
        let input = input(pose, legs, cost);
        let cmd = follower.step(&base, &input).cmd;
        if follower.done() && cmd.is_zero() {
            return (ticks, stops, pose);
        }
        let turn_to = follower.turning_to();
        let aimed = Aimed { cmd, turn_to };
        let (cmd, verdict) = guard_aimed(aimed, pose, Some(cost), 0, &[], &base, &guard);
        if matches!(verdict, Verdict::Stopped(_)) {
            follower.note_stopped();
            stops += 1;
        }
        ticks.push(Tick {
            pose,
            cmd,
            room: TAIL.room(cost, pose, 1.0),
        });
        pose = base.step(pose, cmd, DT);
    }
    panic!("it never got there: {pose:?} after {stops} stops");
}

fn follower(curve: CurveFollowParams) -> CurveFollower {
    CurveFollower::new(FollowParams::default(), curve)
}

fn off(a: Pose2, b: Pose2) -> f64 {
    (a.x_m - b.x_m).hypot(a.y_m - b.y_m)
}

/// The farthest the base was off the nearest of the driven legs `way`.
fn farthest_off(ticks: &[Tick], way: &[Leg]) -> f64 {
    let far = ticks.iter().map(|t| {
        let near = way.iter().map(|l| {
            let (gone, off) = l.foot((t.pose.x_m, t.pose.y_m), l.length / 2.0);
            let within = (-0.05..=l.length + 0.05).contains(&gone);
            if within { off.abs() } else { f64::INFINITY }
        });
        near.fold(f64::INFINITY, f64::min)
    });
    far.fold(0.0, f64::max)
}

/// How often a base that was under way came to rest before its last tick.
fn halts(ticks: &[Tick]) -> usize {
    let moves = |t: &Tick| t.cmd.v.abs() > 0.03;
    let last = ticks.iter().rposition(moves).unwrap_or(0);
    let first = ticks.iter().position(moves).unwrap_or(0);
    ticks[first..last]
        .windows(2)
        .filter(|w| moves(&w[0]) && !moves(&w[1]))
        .count()
}

/// Every change of speed from tick to tick is one the base can make.
fn no_jumps(ticks: &[Tick]) {
    for w in ticks.windows(2) {
        let by = w[1].cmd.v - w[0].cmd.v;
        assert!(by.abs() <= LIMITS.a_lin * DT + 1e-9, "{w:?}");
    }
}

#[test]
fn an_open_corner_is_driven_without_a_stop() {
    let c = floor(&[]);
    let path = [(-2.0, -1.0), (0.0, -1.0), (0.0, 1.0), (1.5, 1.0)];
    let legs = legs_of(&path, 0.0, f64::NAN);
    let way = round_corners(&legs, &c, None, &TAIL);
    let start = at(-2.0, -1.0, 0.0);
    let (ticks, stops, end) = drive(
        &mut follower(CurveFollowParams::default()),
        &way,
        &c,
        start,
        |_, _, _| {},
    );
    assert_eq!((halts(&ticks), stops), (0, 0));
    assert!(off(end, way.last().unwrap().to()) < 0.02, "{end:?}");
    no_jumps(&ticks);
    // On its line all the way, bends included.
    let far = farthest_off(&ticks, &way);
    assert!(far < 0.03, "{far} m off");
    // The same corners as turns: a halt at each.
    let mut turns = follower(CurveFollowParams::default());
    let (ticks, stops, _) = drive(&mut turns, &legs, &c, start, |_, _, _| {});
    assert_eq!((halts(&ticks), stops), (2, 0));
}

#[test]
fn with_room_all_round_it_drives_at_the_top_speed() {
    let c = floor(&[]);
    let legs = [Leg::ahead(at(-2.0, 0.0, 0.0), 4.0, 0.0)];
    let (ticks, _, end) = drive(
        &mut follower(CurveFollowParams::default()),
        &legs,
        &c,
        at(-2.0, 0.0, 0.0),
        |_, _, _| {},
    );
    // 0.09 m to get there and as much to stop.
    let slow = ticks
        .iter()
        .filter(|t| (-1.88..1.86).contains(&t.pose.x_m) && t.cmd.v < LIMITS.v_max - 1e-9);
    assert_eq!(slow.count(), 0);
    assert!(off(end, legs[0].to()) < 0.01);
}

/// Two posts leave 5 cm on either side: the base is at the slow speed when it comes to them, no
/// harder on the brakes than it may be, and at the top speed again once it is past. Its speed goes
/// down once and up once, also where a cell beside the way comes and goes.
#[test]
fn it_slows_before_a_narrow_part_and_is_fast_again_behind_it() {
    let posts = [(0.0, 0.35, 0.3, 0.45), (0.0, -0.45, 0.3, -0.35)];
    let c = floor(&posts);
    let legs = [Leg::ahead(at(-3.0, 0.0, 0.0), 6.0, 0.0)];
    let p = RoomSpeed::default();
    let (ticks, stops, _) = drive(
        &mut follower(CurveFollowParams::default()),
        &legs,
        &c,
        at(-3.0, 0.0, 0.0),
        |_, _, _| {},
    );
    assert_eq!(stops, 0);
    no_jumps(&ticks);
    let tight = |t: &&Tick| t.room <= 0.08;
    let slow = p.speed(0.08, LIMITS.v_max) + 1e-6;
    assert!(ticks.iter().filter(tight).count() > 50);
    for t in ticks.iter().filter(tight) {
        assert!(t.cmd.v <= slow, "{t:?}");
    }
    let fast = |x: f64| {
        let t = ticks.iter().find(|t| t.pose.x_m > x).unwrap();
        t.cmd.v > LIMITS.v_max - 1e-9
    };
    assert!(fast(-1.0) && fast(1.5));
    let ways = |ticks: &[Tick]| {
        let steps = ticks.windows(2).map(|w| w[1].cmd.v - w[0].cmd.v);
        let mut signs: Vec<bool> = steps.filter(|d| d.abs() > 1e-6).map(|d| d > 0.0).collect();
        signs.dedup();
        signs
    };
    assert_eq!(ways(&ticks), [true, false, true, false]);

    // A cell 0.15 m beside the way that every second crop has.
    let (with, without) = (floor(&[(-1.0, 0.45, 1.0, 0.5)]), floor(&[]));
    let mut f = follower(CurveFollowParams::default());
    let base = DiffDriveBase { limits: LIMITS };
    let mut pose = at(-2.0, 0.0, 0.0);
    let legs = [Leg::ahead(pose, 5.0, 0.0)];
    let mut speeds = Vec::new();
    for i in 0..400 {
        let input = input(pose, &legs, if i / 2 % 2 == 0 { &with } else { &without });
        let cmd = f.step(&base, &input).cmd;
        if (-0.3..0.7).contains(&pose.x_m) {
            speeds.push(cmd.v);
        }
        pose = base.step(pose, cmd, DT);
    }
    let (lo, hi) = speeds
        .iter()
        .fold((1.0f64, 0.0f64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    assert!(speeds.len() > 60 && hi - lo < 1e-6, "{lo} to {hi}");
}

/// Ahead, back on an arc, ahead again: the base stops at each change of gear, goes back no
/// faster than it may, and is where the legs end.
#[test]
fn a_back_leg_is_driven_in_reverse_and_no_faster_than_it_may() {
    let c = floor(&[]);
    let first = Leg::ahead(at(-1.0, 0.0, 0.0), 1.0, 0.0);
    let back = Leg::back(first.to(), 0.6 * FRAC_PI_2, 1.0 / 0.6);
    let straight = Leg::back(back.to(), 0.3, 0.0);
    let last = Leg::ahead(straight.to(), 1.0, 0.0);
    let legs = [first, back, straight, last];
    let curve = CurveFollowParams {
        back_mps: 0.12,
        ..CurveFollowParams::default()
    };
    let (ticks, stops, end) = drive(
        &mut follower(curve),
        &legs,
        &c,
        at(-1.03, 0.02, 0.05),
        |_, _, _| {},
    );
    assert_eq!((stops, halts(&ticks)), (0, 2));
    no_jumps(&ticks);
    let slowest = ticks.iter().map(|t| t.cmd.v).fold(0.0, f64::min);
    assert!((slowest + 0.12).abs() < 1e-9, "{slowest}");
    assert!(ticks.windows(2).all(|w| w[0].cmd.v * w[1].cmd.v >= 0.0));
    assert!(off(end, last.to()) < 0.02, "{end:?} {:?}", last.to());
    assert!(wrap(end.theta_rad - last.to().theta_rad).abs() < 0.03);
}

/// Pushed 0.3 m off its leg, on the way ahead or back, the base ends where the leg does.
#[test]
fn a_base_pushed_off_its_leg_goes_back_to_its_end() {
    let c = floor(&[]);
    let from = at(-1.0, 0.0, 0.0);
    for leg in [
        Leg::ahead(from, 1.6, 0.0),
        Leg::back(from, 1.6, 0.0),
        Leg::ahead(from, 1.2, 1.5),
    ] {
        let push = |i: usize, pose: &mut Pose2, _: &mut Limits| {
            if i == 60 {
                pose.y_m += 0.3;
            }
        };
        let mut f = follower(CurveFollowParams::default());
        let (ticks, _, end) = drive(&mut f, &[leg], &c, from, push);
        assert!(ticks.len() > 60);
        // The way round it was driven: one that went back shall not turn to face the point.
        assert!(ticks.iter().all(|t| t.cmd.v * leg.way() >= 0.0), "{leg:?}");
        assert!(off(end, leg.to()) < 0.08, "{end:?} for {leg:?}");
    }
}

/// The limit is lowered under way, as a person may do, and on a bend: the base comes down to it at
/// its own deceleration and stays on the bend.
#[test]
fn a_lower_limit_is_come_down_to_and_not_jumped_to() {
    let c = floor(&[]);
    let leg = Leg::ahead(at(0.0, -1.0, 0.0), 3.0, 1.0 / 0.8);
    let mut f = follower(CurveFollowParams::default());
    let lower = |i: usize, _: &mut Pose2, limits: &mut Limits| {
        if i == 60 {
            (limits.v_max, limits.w_max) = (0.1, 0.15);
        }
    };
    let (ticks, _, end) = drive(&mut f, &[leg], &c, leg.from, lower);
    no_jumps(&ticks);
    assert!(ticks[59].cmd.v > 0.29 && ticks[61].cmd.v > 0.2);
    assert!(ticks[80..].iter().all(|t| t.cmd.v <= 0.1 + 1e-9));
    assert!(off(end, leg.to()) < 0.03, "{end:?}");
}

/// With the wheels' distance given, neither wheel goes faster than the top speed, on the way back
/// onto a line, into a bend, on it or in a turn on the spot, and the outer one goes as fast on the
/// bend.
#[test]
fn no_wheel_goes_faster_than_the_top_speed() {
    let c = floor(&[]);
    let lead = Leg::ahead(at(-3.0, -1.0, 0.0), 3.0, 0.0);
    let bend = Leg::ahead(lead.to(), 1.2, 2.5);
    let legs = [lead, bend, Leg::turn(bend.to(), -2.0)];
    let track_m = 0.6;
    let curve = CurveFollowParams {
        track_m: Some(track_m),
        ..CurveFollowParams::default()
    };
    let wheel = |t: &Tick| t.cmd.v.abs() + t.cmd.w.abs() * track_m / 2.0;
    for v_max in [0.15, 0.3] {
        let limits = Limits {
            v_max,
            w_max: 2.0,
            a_lin: 0.5,
            a_ang: 4.0,
        };
        // At the top speed, and turned off its line there.
        let set = |i: usize, pose: &mut Pose2, l: &mut Limits| {
            *l = limits;
            if i == 40 {
                pose.theta_rad += 0.12;
            }
        };
        let start = at(-3.0, -0.95, 0.05);
        let (ticks, ..) = drive(&mut follower(curve), &legs, &c, start, set);
        let most = ticks.iter().map(wheel).fold(0.0, f64::max);
        assert!(most <= v_max + 1e-9, "{most}");
        // Off its line it still has the turn rate to come back.
        let at_bend = ticks.iter().find(|t| t.pose.x_m > -0.1).unwrap();
        assert!((at_bend.pose.y_m + 1.0).abs() < 0.01, "{at_bend:?}");
        let on_bend = |t: &&Tick| t.cmd.v > 0.0 && t.pose.theta_rad > 0.5;
        let most = ticks.iter().filter(on_bend).map(wheel).fold(0.0, f64::max);
        assert!(most > 0.98 * v_max, "{most}");
        let turning = ticks.iter().filter(|t| t.cmd.v == 0.0);
        let most = turning.map(wheel).fold(0.0, f64::max);
        assert!((most - v_max).abs() < 1e-9, "{most}");
    }
}

/// A bend much slower than the straight leg before it: the base is slow enough where it begins to
/// turn, so it stays on the bend, inside its turn rate, and never has to stop and turn on the spot.
#[test]
fn a_bend_is_come_to_as_slow_as_it_is_driven() {
    let c = floor(&[]);
    let lead = Leg::ahead(at(-2.5, -1.0, 0.0), 2.0, 0.0);
    let bend = Leg::ahead(lead.to(), 0.25 * FRAC_PI_2, 4.0);
    let legs = [lead, bend, Leg::ahead(bend.to(), 1.0, 0.0)];
    for (v_max, w_max, a_lin) in [(0.5, 0.8, 0.8), (1.0, 1.0, 1.0)] {
        let set = |_: usize, _: &mut Pose2, l: &mut Limits| {
            *l = Limits {
                v_max,
                w_max,
                a_lin,
                a_ang: 3.0,
            };
        };
        let mut f = follower(CurveFollowParams::default());
        let (ticks, stops, _) = drive(&mut f, &legs, &c, lead.from, set);
        assert_eq!((halts(&ticks), stops), (0, 0));
        assert!(ticks.iter().any(|t| t.cmd.v > 0.95 * v_max));
        let most = ticks.iter().map(|t| t.cmd.w.abs()).fold(0.0, f64::max);
        assert!(most <= w_max + 1e-9, "{most}");
        let far = farthest_off(&ticks, &legs);
        assert!(far < 0.01, "{far} m off");
    }
}

/// The least turn rate is one the base stalls below; a limit under it holds all the same.
#[test]
fn a_turn_on_the_spot_keeps_to_a_limit_below_the_least_rate() {
    let c = floor(&[]);
    let least = FollowParams::default().w_min_rot;
    let turn = [Leg::turn(at(0.0, 0.0, 0.0), 1.0)];
    for (v_max, w_max, track_m, most) in [(0.3, 0.1, None, 0.1), (0.03, 0.8, Some(0.6), 0.1)] {
        assert!(most < least);
        let set = |_: usize, _: &mut Pose2, l: &mut Limits| {
            *l = Limits {
                v_max,
                w_max,
                ..LIMITS
            };
        };
        let mut f = follower(CurveFollowParams {
            track_m,
            ..CurveFollowParams::default()
        });
        let (ticks, ..) = drive(&mut f, &turn, &c, turn[0].from, set);
        let got = ticks.iter().map(|t| t.cmd.w.abs()).fold(0.0, f64::max);
        assert!((got - most).abs() < 1e-9, "{got}");
    }
}

/// A leg may end as near to a wall as the guard's sweep of a base at rest allows: the base has
/// slowed down for what is past the leg's end before the guard has to stop it.
#[test]
fn a_leg_that_ends_at_a_wall_is_driven_without_a_guard_stop() {
    let c = floor(&[(1.27, -3.0, 1.5, 3.0)]);
    for (v_max, a_lin) in [(0.3, 0.8), (0.3, 0.5), (0.6, 0.5), (1.0, 1.0)] {
        for (room, short_m) in [(None, 0.0), (None, 0.03), (Some(RoomSpeed::default()), 0.0)] {
            let leg = Leg::ahead(at(-2.0, 0.0, 0.0), 2.98 - short_m, 0.0);
            let mut f = follower(CurveFollowParams {
                room,
                ..CurveFollowParams::default()
            });
            let set = |_: usize, _: &mut Pose2, l: &mut Limits| {
                (l.v_max, l.a_lin) = (v_max, a_lin);
            };
            let (ticks, stops, end) = drive(&mut f, &[leg], &c, leg.from, set);
            assert_eq!(stops, 0, "{v_max} m/s, {a_lin} m/s2, {room:?}");
            assert!(off(end, leg.to()) < 0.01, "{end:?}");
            assert!(ticks.iter().any(|t| t.cmd.v > 0.99 * v_max));
        }
    }
}

/// A pose that is not finite says nothing of the way driven: the base rests for that tick, no leg
/// ends, and the next pose finds it where it was.
#[test]
fn a_pose_that_is_not_finite_ends_no_leg() {
    let c = floor(&[]);
    let first = Leg::ahead(at(-1.0, 0.0, 0.0), 1.0, 0.0);
    let legs = [first, Leg::ahead(first.to(), 1.0, 0.0)];
    let base = DiffDriveBase { limits: LIMITS };
    let mut f = follower(CurveFollowParams::default());
    let mut pose = first.from;
    let mut ticks = 0;
    while !f.done() {
        let lost = [
            (20, at(f64::NAN, 0.0, 0.0)),
            (30, at(0.0, 0.0, f64::INFINITY)),
        ];
        let lost = lost.into_iter().find(|(i, _)| *i == ticks).map(|(_, p)| p);
        let input = input(lost.unwrap_or(pose), &legs, &c);
        let cmd = f.step(&base, &input).cmd;
        if lost.is_some() {
            assert!(cmd.is_zero() && !f.done(), "{cmd:?}");
        }
        pose = base.step(pose, cmd, DT);
        ticks += 1;
        assert!(ticks < 1000);
    }
    assert!(off(pose, legs[1].to()) < 0.01, "{pose:?}");
}

/// Stopped by someone else at speed, the base may still roll ahead: it sets out in reverse only
/// after the time that takes to end, and ahead at once.
#[test]
fn the_other_gear_waits_until_the_base_has_stopped_rolling() {
    let c = floor(&[]);
    let base = DiffDriveBase { limits: LIMITS };
    let from = at(-1.0, 0.0, 0.0);
    for (next, waits) in [
        (Leg::back(from, 1.0, 0.0), LIMITS.v_max / LIMITS.a_lin),
        (Leg::ahead(from, 1.0, 0.0), 0.0),
    ] {
        let mut f = follower(CurveFollowParams::default());
        let step = |f: &mut CurveFollower, leg: Leg| f.step(&base, &input(from, &[leg], &c)).cmd;
        for _ in 0..30 {
            step(&mut f, Leg::ahead(from, 2.0, 0.0));
        }
        f.note_stopped();
        f.new_path();
        let stood = (0..100).take_while(|_| step(&mut f, next).v == 0.0).count();
        assert!((stood as f64 * DT - waits).abs() < 1.5 * DT, "{stood}");
    }
}

/// On the last of three legs only what is left of that one is ahead, as legs and as points: an
/// obstacle where the base came from is no block.
#[test]
fn legs_already_driven_are_not_ahead() {
    let path = [(-2.0, -1.0), (0.0, -1.0), (0.0, 1.0)];
    let legs = legs_of(&path, 0.0, f64::NAN);
    let (c, behind) = (floor(&[]), floor(&[(-2.0, -1.1, -1.9, -0.9)]));
    let base = DiffDriveBase { limits: LIMITS };
    let mut f = follower(CurveFollowParams::default());
    let mut pose = legs[0].from;
    while pose.y_m < 0.0 {
        let input = ControlInput {
            path: &path,
            ..input(pose, &legs, &c)
        };
        let cmd = f.step(&base, &input).cmd;
        pose = base.step(pose, cmd, DT);
    }
    let left = 1.0 - pose.y_m;
    let ahead = f.legs_ahead(pose, &legs);
    assert!(ahead.len() == 1 && (ahead[0].length - left).abs() < 0.01);
    assert!(legs_blocked(&legs, &behind, None, &TAIL).is_some());
    assert_eq!(legs_blocked(&ahead, &behind, None, &TAIL), None);
    let points = f.remaining(pose, &path);
    assert!((path_length(&points) - left).abs() < 0.02, "{points:?}");
    assert_eq!(first_blocked(&points, &behind, &TAIL), None);
}

/// Where the floor ends that was seen, or the crop does, the base has slowed down before its centre
/// gets there.
#[test]
fn it_slows_for_floor_never_seen() {
    let mut g = room(8.0, 0.05, &[]);
    for iy in 0..g.height {
        for ix in 0..g.width {
            if g.center(ix, iy).0 > 1.0 {
                g.data[iy * g.width + ix] = crate::cells::GRID_UNKNOWN;
            }
        }
    }
    slows_before_x_1(&cost_of(&g));
    let seen = Grid::new(g.origin_x, g.origin_y, g.res, 100, g.height, g.data[0]);
    let c = cost_of(&seen);
    assert!(c.at_xy(0.99, 0.0).is_some() && c.at_xy(1.01, 0.0).is_none());
    slows_before_x_1(&c);
}

fn slows_before_x_1(c: &Grid<u8>) {
    let curve = CurveFollowParams {
        room: None,
        ..CurveFollowParams::default()
    };
    let (mut f, base) = (follower(curve), DiffDriveBase { limits: LIMITS });
    let legs = [Leg::ahead(at(-1.0, 0.0, 0.0), 3.0, 0.0)];
    let mut pose = legs[0].from;
    let mut fast = 0.0f64;
    while pose.x_m < 1.0 {
        let input = input(pose, &legs, c);
        let cmd = f.step(&base, &input).cmd;
        let stop_m = cmd.v * cmd.v / (2.0 * LIMITS.a_lin);
        assert!(cmd.v <= 0.04 + 1e-9 || pose.x_m + stop_m < 1.0, "{pose:?}");
        fast = fast.max(cmd.v);
        pose = base.step(pose, cmd, DT);
    }
    assert!(fast > 0.29);
}

/// A bend of 4 degrees in a lane with 9 cm on each side: kept up it would end in the wall, and the
/// guard still lets it be driven at over a third of the top speed.
#[test]
fn a_short_bend_between_walls_is_no_reason_to_crawl() {
    let c = floor(&[(-2.0, 0.4, 2.0, 0.5), (-2.0, -0.5, 2.0, -0.4)]);
    let first = Leg::ahead(at(-1.5, 0.03, 0.0), 1.0, 0.0);
    let bend = Leg::ahead(first.to(), 0.05, -1.45);
    let legs = [first, bend, Leg::ahead(bend.to(), 0.6, 0.0)];
    let curve = CurveFollowParams {
        room: None,
        ..CurveFollowParams::default()
    };
    let (ticks, stops, _) = drive(&mut follower(curve), &legs, &c, first.from, |_, _, _| {});
    assert_eq!(stops, 0);
    let near = |t: &&Tick| (t.pose.x_m - bend.from.x_m).abs() < 0.1;
    let least = ticks.iter().filter(near).map(|t| t.cmd.v);
    let least = least.fold(f64::INFINITY, f64::min);
    assert!(least > LIMITS.v_max / 3.0, "{least} m/s");
}

/// The room round the body is the same with more padding and with less, and so is the speed.
#[test]
fn a_place_has_one_speed_whatever_the_padding() {
    let c = floor(&[(-2.0, 0.45, 2.0, 0.5)]);
    let legs = [Leg::ahead(at(-1.5, 0.0, 0.0), 3.0, 0.0)];
    let speed = |room_of: Option<Footprint>, footprint: Footprint| {
        let mut f = follower(CurveFollowParams {
            room_of,
            ..CurveFollowParams::default()
        });
        let base = DiffDriveBase { limits: LIMITS };
        let mut pose = legs[0].from;
        let mut v = 0.0;
        for _ in 0..60 {
            let input = ControlInput {
                footprint,
                ..input(pose, &legs, &c)
            };
            let cmd = f.step(&base, &input).cmd;
            (pose, v) = (base.step(pose, cmd, DT), cmd.v);
        }
        v
    };
    let thin = Footprint::Rect {
        x_min_m: -0.50,
        x_max_m: 0.22,
        y_min_m: -0.28,
        y_max_m: 0.28,
    };
    assert!(speed(None, thin) > speed(None, TAIL) + 0.01);
    assert_eq!(speed(Some(thin), thin), speed(Some(thin), TAIL));
}

#[test]
fn a_set_that_makes_no_sense_is_refused() {
    assert!(CurveFollowParams::default().validate().is_ok());
    let room = |tight_m, tight_mps, open_m| CurveFollowParams {
        room: Some(RoomSpeed {
            tight_m,
            tight_mps,
            open_m,
        }),
        ..CurveFollowParams::default()
    };
    for bad in [
        room(0.3, 0.1, 0.3),
        room(-0.1, 0.1, 0.3),
        room(0.05, 0.0, 0.3),
        room(0.05, 0.1, f64::INFINITY),
        CurveFollowParams {
            back_mps: 0.0,
            ..CurveFollowParams::default()
        },
        CurveFollowParams {
            track_m: Some(f64::NAN),
            ..CurveFollowParams::default()
        },
        CurveFollowParams {
            room_of: Some(Footprint::Circle { radius_m: f64::NAN }),
            ..CurveFollowParams::default()
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}
