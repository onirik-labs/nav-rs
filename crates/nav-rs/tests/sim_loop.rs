//! The whole loop through [`nav_rs::sim`]: a plan round a block, each controller following it,
//! the guard on every command, the base model integrating what the mux lets through, to the goal.
//! Then the guard alone between the base and a wall dropped across its path, for every
//! controller, and a twist that is not finite, which never moves the base.

use std::time::Duration;

use nav_rs::controller::{ControlInput, Controller, ControllerSpec};
use nav_rs::costmap::{CostParams, UnknownPolicy, costmap};
use nav_rs::follow::{Base, DiffDriveBase, DiffTwist, FollowParams};
use nav_rs::follow_legs::LegFollower;
use nav_rs::footprint::{Footprint, REFERENCE_BOX, REFERENCE_BOX_M, lethal_within};
use nav_rs::guard::{Aimed, GuardParams, StopReason, Verdict, guard_aimed};
use nav_rs::mppi::MppiParams;
use nav_rs::planner::{PlanOpts, Planner, SpinAStar, TurningAStar, plan_valid};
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
    assert_eq!(sim.path(), plan.as_slice(), "{who}");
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
        ControllerSpec::Rpp(_) | ControllerSpec::Legs(_) => assert_eq!(solves, 0),
        ControllerSpec::Mppi { .. } => {
            assert!(solves > 0, "MPPI never solved");
            assert_eq!(cut, 0, "an unbudgeted solve scores every rollout");
        }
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

/// `path` driven by [`LegFollower`] through the box guard on `c`, 0.05 s ticks, from `start`.
fn drive_legs(c: &Grid<u8>, path: &[(f64, f64)], start: Pose2, goal_yaw: f64) -> Drive {
    let base = DiffDriveBase { limits: LIMITS };
    let gp = GuardParams {
        footprint: LONG,
        ..GuardParams::default()
    };
    let mut legs = LegFollower::new(follow());
    legs.new_path();
    let mut d = Drive {
        end: start,
        ..Drive::default()
    };
    // The corners it may drive round, by the follower's own rule, are not legs: a metre about each.
    let reach = LONG.circumscribed_m() + follow().lookahead_min_m;
    let corners = path.iter().skip(1).take(path.len().saturating_sub(2));
    let open: Vec<_> = corners
        .filter(|v| lethal_within(c, v.0, v.1, reach).is_none())
        .collect();
    let round_corner = |q: Pose2| {
        let near = |v: &&&(f64, f64)| (v.0 - q.x_m).hypot(v.1 - q.y_m) < 1.0;
        open.iter().any(|v| near(&v))
    };
    let mut spinning = false;
    for _ in 0..8000 {
        let input = ControlInput {
            pose: d.end,
            path,
            goal_yaw,
            crop: Some(c),
            movers: &[],
            dt: 0.05,
            footprint: LONG,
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
        d.end = base.step(d.end, out, 0.05);
        let q = d.end;
        d.contacts += usize::from(LONG.first_hit(c, q.x_m, q.y_m, q.theta_rad).is_some());
    }
    d
}

fn long_cost(walls: &[(f64, f64, f64, f64)]) -> Grid<u8> {
    let cost = CostParams {
        footprint: LONG,
        ..CostParams::default()
    };
    costmap(&room(6.0, 0.05, walls), &cost)
}

fn spin_planner() -> SpinAStar {
    let opts = PlanOpts {
        footprint: LONG,
        ..PlanOpts::default()
    };
    SpinAStar::new(opts, LIMITS)
}

/// Plans of [`SpinAStar`] in tight rooms, driven to their ends: the guard stops none of them, and
/// while it moves the base faces along its leg.
#[test]
fn the_guard_never_stops_a_spin_plan_driven_by_its_legs() {
    let mut rnd = Noise::new(17);
    let mut p = spin_planner();
    let (mut driven, mut spins, mut moved, mut on_legs) = (0, 0, 0, 0);
    for _ in 0..5 {
        let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
        // A wall with a door in it, and boxes strewn about.
        let mut walls = vec![(-3.0, 0.0, -0.5, 0.05), (0.4, 0.0, 3.0, 0.05)];
        for _ in 0..7 {
            let (x, y) = (draw(-3.0, 3.0), draw(-3.0, 3.0));
            walls.push((x, y, x + draw(0.05, 0.5), y + draw(0.05, 0.5)));
        }
        let c = long_cost(&walls);
        for _ in 0..8 {
            let start = pose(draw(-2.8, 2.8), draw(-2.8, 2.8), draw(-180.0, 180.0));
            let goal = pose(draw(-2.8, 2.8), draw(-2.8, 2.8), draw(-180.0, 180.0));
            if LONG
                .first_hit(&c, start.x_m, start.y_m, start.theta_rad)
                .is_some()
            {
                continue;
            }
            let Ok(path) = p.plan(&c, start, goal) else {
                continue;
            };
            let d = drive_legs(&c, &path, start, goal.theta_rad);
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
    assert!(2 * on_legs > moved, "{on_legs} of {moved} ticks on a leg");
}

/// On open floor the corner is driven round without a stop; with a wall by it the base turns
/// there on the spot.
#[test]
fn a_corner_with_room_is_driven_round_and_a_tight_one_turned_at() {
    let path = [(-1.5, -1.0), (0.0, -1.0), (1.5, 0.5)];
    let start = pose(-1.5, -1.0, 0.0);
    let open = drive_legs(&long_cost(&[]), &path, start, f64::NAN);
    assert!(open.done && open.spins == 0 && open.stops == 0, "{open:?}");
    let by_a_wall = long_cost(&[(-1.0, -1.7, 1.0, -1.6)]);
    let tight = drive_legs(&by_a_wall, &path, start, f64::NAN);
    assert!(
        tight.done && tight.spins == 1 && tight.stops == 0,
        "{tight:?}"
    );
    assert!(tight.off <= 3.0f64.to_radians(), "{tight:?}");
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
