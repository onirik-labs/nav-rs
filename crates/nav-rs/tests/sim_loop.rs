//! The whole loop through [`nav_rs::sim`]: a plan round a block, each controller following it,
//! the guard on every command, the base model integrating what the mux lets through, to the goal.
//! Then the guard alone between the base and a wall dropped across its path, for every
//! controller, and a twist that is not finite, which never moves the base.

use std::time::Duration;

use nav_rs::controller::{ControlInput, Controller, ControllerSpec};
use nav_rs::costmap::{CostParams, UnknownPolicy, costmap};
use nav_rs::follow::{Base, DiffDriveBase, DiffTwist, FollowParams, Limits};
use nav_rs::follow_curve::{CurveFollowParams, CurveFollower};
use nav_rs::follow_legs::LegFollower;
use nav_rs::footprint::{Footprint, REFERENCE_BOX, REFERENCE_BOX_M};
use nav_rs::guard::{Aimed, GuardParams, StopReason, Verdict, guard_aimed};
use nav_rs::mppi::MppiParams;
use nav_rs::planner::{
    Gear, Leg, PlanOpts, Planner, SpinAStar, TurningAStar, legs_clear, legs_of, path_length,
    path_of, plan_valid, round_corners,
};
use nav_rs::sim::{Noise, Sim, SimParams, room};
use nav_rs::state::NavState;
use nav_rs::{Grid, Pose2, wrap};

mod common;
use common::{LIMITS, pose};

/// An 8 m room with a block east of the start: the way to the goal is up its west side and
/// round its north-west corner.
fn world() -> Grid<i8> {
    room(8.0, 0.05, &[(0.6, -1.5, 3.0, 0.8)])
}

fn follow() -> FollowParams {
    FollowParams {
        xy_tol_m: 0.05,
        ..FollowParams::default()
    }
}

/// A box base at 0.2 m/s that never enters unseen space, driven by `controller`.
fn params(controller: ControllerSpec) -> SimParams {
    SimParams {
        footprint: REFERENCE_BOX,
        limits: LIMITS,
        cost: CostParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..CostParams::default()
        },
        plan: PlanOpts::default(),
        guard: GuardParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..GuardParams::default()
        },
        controller,
        ..SimParams::default()
    }
}

fn drives_to_the_goal(controller: ControllerSpec, who: &str) {
    let (start, goal) = (pose(0.0, 0.0, 90.0), pose(2.0, 1.6, 0.0));
    let mut sim = Sim::new(world(), start, params(controller)).expect("a valid parameter set");
    sim.set_goal(goal).expect("a plan round the block");

    // The sim's plan is the planner's own, on the world's costmap, and clear for the box.
    let p = *sim.params();
    let cost = costmap(sim.world(), &p.cost);
    let mut planner = TurningAStar {
        opts: p.plan,
        follow: p.follow(),
        v_max: p.limits.v_max,
    };
    let plan = planner.plan(&cost, start, goal).expect("a plan");
    if matches!(controller, ControllerSpec::Curves { .. }) {
        // Its corners rounded.
        assert!(sim.path().len() > plan.len(), "{who}");
        assert!(path_length(sim.path()) < path_length(&plan), "{who}");
    } else {
        assert_eq!(sim.path(), plan.as_slice(), "{who}");
    }
    assert!(plan_valid(&plan, &cost, &REFERENCE_BOX), "{who}");
    let end = *plan.last().expect("a plan has an end");
    assert!((end.0 - goal.x_m).hypot(end.1 - goal.y_m) <= p.plan.goal_tolerance_m + 1e-9);

    let (mut contacts, mut stops, mut solves, mut cut, mut farthest) = (0, 0, 0, 0, 0.0f64);
    let state = sim.run(60.0, |t| {
        contacts += usize::from(t.contact);
        stops += usize::from(matches!(t.verdict, Verdict::Stopped(_)));
        solves += usize::from(t.control.samples > 0);
        cut += usize::from(t.control.evaluated < t.control.samples);
        farthest = farthest.max(t.cmd.v.abs());
    });
    let q = sim.pose();
    assert_eq!(
        state,
        NavState::Succeeded,
        "{who}: at {q:?} after {} s",
        sim.time_s()
    );
    assert_eq!(contacts, 0, "{who}: the box on an occupied cell");
    assert_eq!(stops, 0, "{who}: the guard had to stop it");
    assert!(farthest <= p.limits.v_max + 1e-9, "{who}: {farthest} m/s");
    let f = p.follow();
    assert!(
        (q.x_m - end.0).hypot(q.y_m - end.1) <= f.xy_tol_m + 0.01,
        "{who}: {q:?} is not at {end:?}"
    );
    assert!(
        wrap(q.theta_rad - goal.theta_rad).abs() <= f.yaw_tol_rad + 1e-6,
        "{who}: {q:?}"
    );
    match controller {
        ControllerSpec::Rpp(_) | ControllerSpec::Legs(_) | ControllerSpec::Curves { .. } => {
            assert_eq!(solves, 0);
        }
        ControllerSpec::Mppi { .. } => {
            assert!(solves > 0, "MPPI never solved");
            assert_eq!(cut, 0, "an unbudgeted solve scores every rollout");
        }
        other => panic!("{who}: say what {other:?} solves"),
    }
}

#[test]
fn rpp_follows_a_plan_round_a_block_to_the_goal_under_the_guard() {
    drives_to_the_goal(ControllerSpec::Rpp(follow()), "rpp");
}

/// MPPI with no budget, so a run is the same on any machine.
fn unbudgeted_mppi() -> ControllerSpec {
    let mppi = MppiParams {
        budget: Duration::MAX,
        ..MppiParams::default()
    };
    ControllerSpec::Mppi {
        follow: follow(),
        mppi,
    }
}

/// Unbudgeted, so the run is the same on any machine.
#[test]
fn mppi_follows_a_plan_round_a_block_to_the_goal_under_the_guard() {
    drives_to_the_goal(unbudgeted_mppi(), "mppi");
}

/// A box twice as long as it is wide, most of it ahead of the turn centre.
const LONG: Footprint = Footprint::Rect {
    x_min_m: -0.21,
    x_max_m: 0.52,
    y_min_m: -0.18,
    y_max_m: 0.18,
};

/// What a run of [`drive_legs`] saw.
#[derive(Debug, Default)]
struct Drive {
    end: Pose2,
    done: bool,
    stops: usize,
    contacts: usize,
    /// Ticks it moved, and those of them on a leg.
    moved: usize,
    on_legs: usize,
    /// The farthest off its leg's heading while it moved, radians: infinite once off its path.
    off: f64,
    spins: usize,
}

/// A base, how far ahead its guard looks past the stopping time, and its tick.
#[derive(Clone, Copy)]
struct Body {
    footprint: Footprint,
    limits: Limits,
    extra_horizon_s: f64,
    dt: f64,
}

const LONG_BODY: Body = Body {
    footprint: LONG,
    limits: LIMITS,
    extra_horizon_s: 0.3,
    dt: 0.05,
};

/// Slow, with most of it behind the turn centre, and a guard that allows for late sensors.
const SLOW_BODY: Body = Body {
    footprint: Footprint::Rect {
        x_min_m: -0.528,
        x_max_m: 0.247,
        y_min_m: -0.327,
        y_max_m: 0.327,
    },
    limits: Limits {
        v_max: 0.1,
        w_max: 0.1 / 0.53,
        a_lin: 0.28,
        a_ang: 1.0,
    },
    extra_horizon_s: 0.6,
    dt: 0.1,
};

impl Body {
    fn guard(&self) -> GuardParams {
        GuardParams {
            footprint: self.footprint,
            extra_horizon_s: self.extra_horizon_s,
            ..GuardParams::default()
        }
    }

    fn cost(&self, walls: &[(f64, f64, f64, f64)]) -> Grid<u8> {
        let cost = CostParams {
            footprint: self.footprint,
            ..CostParams::default()
        };
        costmap(&room(6.0, 0.05, walls), &cost)
    }

    fn planner(&self) -> SpinAStar {
        let opts = PlanOpts {
            footprint: self.footprint,
            ..PlanOpts::default()
        };
        SpinAStar::new(opts, self.limits).guarded_by(&self.guard(), &follow())
    }
}

/// `path` driven by [`LegFollower`] through the box guard on `c` from `start`.
fn drive_legs(
    body: &Body,
    c: &Grid<u8>,
    path: &[(f64, f64)],
    start: Pose2,
    goal_yaw: f64,
) -> Drive {
    drive_by(
        LegFollower::new(follow()),
        body,
        c,
        path,
        &[],
        start,
        goal_yaw,
    )
}

/// `path`, or the `way` it is as legs, driven by `legs` through the box guard on `c` from `start`.
fn drive_by(
    mut legs: impl Controller,
    body: &Body,
    c: &Grid<u8>,
    path: &[(f64, f64)],
    way: &[Leg],
    start: Pose2,
    goal_yaw: f64,
) -> Drive {
    let base = DiffDriveBase {
        limits: body.limits,
    };
    let (gp, fp, dt) = (body.guard(), body.footprint, body.dt);
    legs.new_path();
    let mut d = Drive {
        end: start,
        ..Drive::default()
    };
    // A corner that it may drive round is no leg: a metre about each.
    let round_corner = |q: Pose2| {
        let near = |v: &(f64, f64)| (v.0 - q.x_m).hypot(v.1 - q.y_m) < 1.0;
        path.len() > 2 && path[1..path.len() - 1].iter().any(near)
    };
    let mut spinning = false;
    for _ in 0..8000 {
        let input = ControlInput {
            pose: d.end,
            path,
            legs: way,
            goal_yaw,
            crop: Some(c),
            movers: &[],
            dt,
            footprint: fp,
        };
        let cmd = legs.step(&base, &input).cmd;
        if legs.done() {
            d.done = true;
            break;
        }
        let aimed = Aimed {
            cmd,
            turn_to: legs.turning_to(),
        };
        let (out, v) = guard_aimed(aimed, d.end, Some(c), 0, &[], &base, &gp);
        if let Verdict::Stopped(_) = v {
            legs.note_stopped();
            d.stops += 1;
        }
        d.moved += usize::from(out.v > 0.0);
        if out.v > 0.0 && !round_corner(d.end) {
            d.on_legs += 1;
            // Off the best of the legs it is on: near a corner that may be either.
            let on = path.windows(2).filter_map(|leg| {
                let (a, b) = (leg[0], leg[1]);
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                let (px, py) = (d.end.x_m - a.0, d.end.y_m - a.1);
                let t = ((px * dx + py * dy) / dx.hypot(dy).powi(2)).clamp(0.0, 1.0);
                ((px - t * dx).hypot(py - t * dy) <= follow().xy_tol_m)
                    .then(|| wrap(dy.atan2(dx) - d.end.theta_rad).abs())
            });
            d.off = d.off.max(on.fold(f64::INFINITY, f64::min));
        }
        let spin = out.v == 0.0 && out.w != 0.0;
        d.spins += usize::from(spin && !spinning);
        spinning = spin;
        d.end = base.step(d.end, out, dt);
        let q = d.end;
        d.contacts += usize::from(fp.first_hit(c, q.x_m, q.y_m, q.theta_rad).is_some());
    }
    d
}

/// Plans of [`SpinAStar`] in tight rooms, driven to their ends: the guard stops none of them, and
/// while it moves the base faces along its leg.
#[test]
fn the_guard_never_stops_a_spin_plan_driven_by_its_legs() {
    std::thread::scope(|s| {
        for seed in 17..21 {
            for body in [LONG_BODY, SLOW_BODY] {
                s.spawn(move || drives_spin_plans(&body, seed));
            }
        }
    });
}

fn drives_spin_plans(body: &Body, seed: u64) {
    let mut rnd = Noise::new(seed);
    let mut p = body.planner();
    let (mut driven, mut spins, mut moved, mut on_legs) = (0, 0, 0, 0);
    for _ in 0..6 {
        let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
        // A wall with a door in it, and boxes strewn about.
        let mut walls = vec![(-3.0, 0.0, -0.5, 0.05), (0.4, 0.0, 3.0, 0.05)];
        for _ in 0..7 {
            let (x, y) = (draw(-3.0, 3.0), draw(-3.0, 3.0));
            walls.push((x, y, x + draw(0.05, 0.5), y + draw(0.05, 0.5)));
        }
        let c = body.cost(&walls);
        for _ in 0..8 {
            let start = pose(draw(-2.8, 2.8), draw(-2.8, 2.8), draw(-180.0, 180.0));
            let goal = pose(draw(-2.8, 2.8), draw(-2.8, 2.8), draw(-180.0, 180.0));
            if body
                .footprint
                .first_hit(&c, start.x_m, start.y_m, start.theta_rad)
                .is_some()
            {
                continue;
            }
            let Ok(path) = p.plan(&c, start, goal) else {
                continue;
            };
            let d = drive_legs(body, &c, &path, start, goal.theta_rad);
            let end = *path.last().expect("a path has an end");
            let who = format!("{d:?} from {start:?} along {path:?}");
            assert!(d.done, "never arrived: {who}");
            assert_eq!((d.stops, d.contacts), (0, 0), "{who}");
            assert!(d.off <= 3.0f64.to_radians() + 1e-9, "{who}");
            assert!(
                (d.end.x_m - end.0).hypot(d.end.y_m - end.1) <= follow().xy_tol_m + 1e-9,
                "{who}"
            );
            assert!(
                wrap(d.end.theta_rad - goal.theta_rad).abs() <= follow().yaw_tol_rad + 1e-9,
                "{who}"
            );
            driven += 1;
            spins += d.spins;
            (moved, on_legs) = (moved + d.moved, on_legs + d.on_legs);
        }
    }
    assert!(driven > 15 && spins > driven, "{driven} with {spins} turns");
    assert!(4 * on_legs > moved, "{on_legs} of {moved} ticks on a leg");
}

fn curves() -> ControllerSpec {
    ControllerSpec::Curves {
        follow: follow(),
        curve: CurveFollowParams::default(),
    }
}

/// The same rooms with the corners rounded where there is room: the guard stops none of it either,
/// nothing is touched, and most corners are driven round.
#[test]
fn the_guard_never_stops_a_spin_plan_driven_on_curves() {
    std::thread::scope(|s| {
        for seed in 17..21 {
            for body in [LONG_BODY, SLOW_BODY] {
                s.spawn(move || drives_spin_plans_on_curves(&body, seed));
            }
        }
    });
}

fn drives_spin_plans_on_curves(body: &Body, seed: u64) {
    let mut rnd = Noise::new(seed);
    let mut p = body.planner();
    let (mut driven, mut arcs, mut spins, mut turns) = (0, 0, 0, 0);
    for _ in 0..6 {
        let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
        let mut walls = vec![(-3.0, 0.0, -0.5, 0.05), (0.4, 0.0, 3.0, 0.05)];
        for _ in 0..7 {
            let (x, y) = (draw(-3.0, 3.0), draw(-3.0, 3.0));
            walls.push((x, y, x + draw(0.05, 0.5), y + draw(0.05, 0.5)));
        }
        let c = body.cost(&walls);
        for _ in 0..8 {
            let start = pose(draw(-2.8, 2.8), draw(-2.8, 2.8), draw(-180.0, 180.0));
            let goal = pose(draw(-2.8, 2.8), draw(-2.8, 2.8), draw(-180.0, 180.0));
            let fp = body.footprint;
            if fp
                .first_hit(&c, start.x_m, start.y_m, start.theta_rad)
                .is_some()
            {
                continue;
            }
            let Ok(path) = p.plan(&c, start, goal) else {
                continue;
            };
            let yaw = goal.theta_rad;
            let legs = legs_of(&path, start.theta_rad, yaw);
            assert!(legs_clear(&legs, &c, None, &fp), "{legs:?}");
            let way = round_corners(&legs, &c, None, &fp);
            let end = way.last().map_or(start, Leg::to);
            let by = CurveFollower::new(follow(), CurveFollowParams::default());
            let d = drive_by(by, body, &c, &path, &way, start, yaw);
            let who = format!("{d:?} from {start:?} along {way:?}");
            assert!(d.done, "never arrived: {who}");
            assert_eq!((d.stops, d.contacts), (0, 0), "{who}");
            let off = (d.end.x_m - end.x_m).hypot(d.end.y_m - end.y_m);
            assert!(off <= follow().xy_tol_m + 1e-9, "{who}");
            assert!(
                wrap(d.end.theta_rad - yaw).abs() <= follow().yaw_tol_rad + 1e-9,
                "{who}"
            );
            driven += 1;
            arcs += way.iter().filter(|l| l.curvature != 0.0).count();
            spins += d.spins;
            turns += legs.iter().filter(|l| l.gear == Gear::Turn).count();
        }
    }
    eprintln!("{driven} driven: {arcs} of {turns} turns as bends, {spins} on the spot");
    assert!(driven > 15 && arcs > driven / 2 && spins < turns);
}

#[test]
fn curves_follow_a_plan_round_a_block_to_the_goal_under_the_guard() {
    drives_to_the_goal(curves(), "curves");
}

/// A wall dropped across a bend, or behind a base that goes back: nothing but the guard knows, and
/// it stops the base short of it.
#[test]
fn the_guard_stops_curves_when_the_path_is_blocked() {
    let body = LONG_BODY;
    let bend = Leg::ahead(pose(-0.9, 0.0, 0.0), 1.2, 1.0 / 0.6);
    let back = Leg::back(pose(1.0, 0.0, 0.0), 2.0, 0.0);
    for (legs, wall) in [
        (
            [bend, Leg::ahead(bend.to(), 1.0, 0.0)],
            (-2.0, 1.0, 2.0, 1.05),
        ),
        (
            [back, Leg::back(back.to(), 1.0, 0.0)],
            (-0.6, -2.0, -0.55, 2.0),
        ),
    ] {
        let c = body.cost(&[wall]);
        assert!(!legs_clear(&legs, &c, None, &body.footprint));
        // It hears of the wall by the guard's stops alone.
        let curve = CurveFollowParams {
            room: None,
            ..CurveFollowParams::default()
        };
        let by = CurveFollower::new(follow(), curve);
        let path = path_of(&legs, 0.005);
        let d = drive_by(by, &body, &c, &path, &legs, legs[0].from, f64::NAN);
        assert!(!d.done && d.stops > 100 && d.contacts == 0, "{d:?}");
        let q = d.end;
        let away = (q.x_m - legs[0].from.x_m).hypot(q.y_m - legs[0].from.y_m);
        assert!(away > 0.3, "{q:?}");
    }
}

/// Up to a wall, as near as the planner lets a goal be: it leaves the guard its room at the end
/// too, however far ahead that one looks.
#[test]
fn the_guard_lets_a_leg_end_as_near_to_a_wall_as_it_is_planned() {
    for body in [LONG_BODY, SLOW_BODY] {
        let Footprint::Rect { x_max_m, .. } = body.footprint else {
            unreachable!()
        };
        let c = body.cost(&[(1.0, -3.0, 3.0, 3.0)]);
        let mut p = body.planner();
        let start = pose(-0.5, 0.025, 0.0);
        let mut driven = 0;
        for mm in 0..90 {
            let goal = pose(1.0 - x_max_m - f64::from(mm) * 1e-3, 0.025, f64::NAN);
            let Ok(path) = p.plan(&c, start, goal) else {
                continue;
            };
            let d = drive_legs(&body, &c, &path, start, f64::NAN);
            assert!(d.done && d.stops == 0, "{mm} mm: {d:?} along {path:?}");
            // By what is past the end alone, not by the room about the base.
            let curve = CurveFollowParams {
                room: None,
                ..CurveFollowParams::default()
            };
            let (by, way) = (
                CurveFollower::new(follow(), curve),
                legs_of(&path, start.theta_rad, f64::NAN),
            );
            let d = drive_by(by, &body, &c, &path, &way, start, f64::NAN);
            assert!(d.done && d.stops == 0, "{mm} mm on curves: {d:?}");
            driven += 1;
        }
        assert!(driven > 60, "{driven}");
    }
}

/// On open floor the corner is driven round without a stop, and past a wall outside the bend; with a
/// box inside it the base turns there on the spot.
#[test]
fn a_corner_with_room_is_driven_round_and_a_tight_one_turned_at() {
    let start = pose(-1.5, -1.0, 0.0);
    let drive = |to, walls: &[_]| {
        let path = [(-1.5, -1.0), (0.0, -1.0), to];
        let d = drive_legs(&LONG_BODY, &LONG_BODY.cost(walls), &path, start, f64::NAN);
        assert!(d.done && (d.stops, d.contacts) == (0, 0), "{d:?}");
        assert!(d.off <= 3.0f64.to_radians(), "{d:?}");
        d.spins
    };
    assert_eq!(drive((1.5, 0.5), &[]), 0);
    assert_eq!(drive((1.5, 0.5), &[(-1.0, -1.7, 1.0, -1.6)]), 0);
    assert_eq!(drive((0.0, 0.5), &[(-0.4, -0.7, -0.35, -0.65)]), 1);
}

#[test]
fn legs_follow_a_plan_round_a_block_to_the_goal_under_the_guard() {
    drives_to_the_goal(ControllerSpec::Legs(follow()), "legs");
}

/// A wall dropped across the whole room once the base is on its way: no plan goes round it, so
/// only the guard stands between the base and the wall. It stops the base short of it, for
/// either controller, and the goal is never reached.
#[test]
fn the_guard_stops_every_controller_at_a_wall_across_the_path() {
    const WALL_X: f64 = 0.6;
    for (controller, who) in [
        (ControllerSpec::Rpp(follow()), "rpp"),
        (unbudgeted_mppi(), "mppi"),
        (ControllerSpec::Legs(follow()), "legs"),
        (curves(), "curves"),
    ] {
        let start = pose(-1.8, 0.0, 0.0);
        let mut sim =
            Sim::new(room(8.0, 0.05, &[]), start, params(controller)).expect("valid parameters");
        sim.set_goal(pose(1.8, 0.0, 0.0))
            .expect("a plan across the room");
        for _ in 0..60 {
            sim.step();
        }
        sim.set_world(room(8.0, 0.05, &[(WALL_X, -4.0, WALL_X + 0.1, 4.0)]));
        let (mut stops, mut contacts, mut reasons) = (0, 0, Vec::new());
        let (mut last, mut settled) = (None, sim.pose());
        for i in 0..540 {
            if i == 440 {
                settled = sim.pose();
            }
            let t = sim.step();
            contacts += usize::from(t.contact);
            if let Verdict::Stopped(r) = t.verdict {
                stops += 1;
                if !reasons.contains(&r) {
                    reasons.push(r);
                }
            }
            last = Some(t);
        }
        eprintln!(
            "{who}: {stops} stops, reasons {reasons:?}, end {:?}",
            sim.pose()
        );
        let q = sim.pose();
        assert_eq!(sim.state(), NavState::Following, "{who}: at {q:?}");
        assert!(stops > 0, "{who}: the guard never stopped it");
        assert!(
            reasons
                .iter()
                .all(|r| matches!(r, StopReason::Collision | StopReason::TurnBlocked)),
            "{who}: {reasons:?}"
        );
        assert_eq!(contacts, 0, "{who}: the box on an occupied cell");
        assert!(
            q.x_m + REFERENCE_BOX_M[1] < WALL_X,
            "{who}: the nose at {} is past the wall",
            q.x_m + REFERENCE_BOX_M[1]
        );
        // Held: the base barely moves over the last 100 ticks. (MPPI may creep between stops, so
        // its last command need not be zero; RPP's is.)
        let crept = (q.x_m - settled.x_m).hypot(q.y_m - settled.y_m);
        assert!(
            crept < 0.02,
            "{who}: moved {crept} m over the last 100 ticks"
        );
        if who == "rpp" {
            assert_eq!(
                last.expect("ticks ran").cmd,
                DiffTwist::ZERO,
                "{who}: still moving"
            );
        }
    }
}

/// A twist that is not finite is stopped by the guard and leaves the pose as it was: nothing
/// non-finite reaches the base model, and the next finite command drives as usual.
#[test]
fn a_twist_that_is_not_finite_never_moves_the_base() {
    let start = pose(0.0, 0.0, 0.0);
    let mut sim = Sim::new(room(6.0, 0.05, &[]), start, SimParams::default()).expect("valid");
    for cmd in [
        DiffTwist {
            v: f64::NAN,
            w: 0.0,
        },
        DiffTwist {
            v: f64::INFINITY,
            w: 0.0,
        },
    ] {
        let t = sim.step_with(cmd);
        assert_eq!(
            t.verdict,
            Verdict::Stopped(StopReason::Unsweepable),
            "{cmd:?}"
        );
        assert_eq!(t.cmd, DiffTwist::ZERO, "{cmd:?}");
        assert_eq!(sim.pose(), start, "{cmd:?}");
    }
    for _ in 0..20 {
        sim.step_with(DiffTwist { v: 0.2, w: 0.0 });
    }
    assert!(sim.pose().x_m > 0.05, "nothing poisoned: {:?}", sim.pose());

    // An operator's twist, in a sim of its own: it holds the base for `teleop_hold_ms`.
    let mut sim = Sim::new(room(6.0, 0.05, &[]), start, SimParams::default()).expect("valid");
    sim.teleop(DiffTwist {
        v: 0.2,
        w: f64::NAN,
    });
    let t = sim.step();
    assert_eq!(t.cmd, DiffTwist::ZERO);
    assert_eq!(sim.pose(), start);
}

/// The README's Rust quick start, as written there: the default parameters reach the goal.
#[test]
fn the_readme_quick_start_reaches_its_goal() {
    let world = room(8.0, 0.05, &[(0.6, -1.5, 3.0, 0.8)]);
    let start = nav_rs::Pose2 {
        x_m: 0.0,
        y_m: 0.0,
        theta_rad: 1.57,
    };
    let mut sim = Sim::new(world, start, SimParams::default()).expect("valid parameters");
    sim.set_goal(nav_rs::Pose2 {
        x_m: 2.0,
        y_m: 1.6,
        theta_rad: 0.0,
    })
    .expect("a plan exists");
    let end = sim.run(120.0, |_tick| {});
    assert_eq!(end, NavState::Succeeded, "at {:?}", sim.pose());
}
