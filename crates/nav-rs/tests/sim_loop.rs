//! The whole loop through [`nav_rs::sim`]: a plan round a block, each controller following it,
//! the guard on every command, the base model integrating what the mux lets through, to the goal.

use std::time::Duration;

use nav_rs::controller::ControllerSpec;
use nav_rs::costmap::{CostParams, UnknownPolicy, costmap};
use nav_rs::follow::FollowParams;
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::guard::{GuardParams, Verdict};
use nav_rs::mppi::MppiParams;
use nav_rs::planner::{PlanOpts, Planner, TurningAStar, plan_valid};
use nav_rs::sim::{Sim, SimParams, room};
use nav_rs::state::NavState;
use nav_rs::{Grid, wrap};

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
        ControllerSpec::Rpp(_) => assert_eq!(solves, 0),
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

/// Unbudgeted, so the run is the same on any machine.
#[test]
fn mppi_follows_a_plan_round_a_block_to_the_goal_under_the_guard() {
    let mppi = MppiParams {
        budget: Duration::MAX,
        ..MppiParams::default()
    };
    let follow = follow();
    drives_to_the_goal(ControllerSpec::Mppi { follow, mppi }, "mppi");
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
