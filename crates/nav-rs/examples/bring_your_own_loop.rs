//! The loop a robot process writes, with no `Sim`: the pieces called by hand on every 20 Hz tick.
//! A costmap of the whole map for the planner, a crop round the base for the controller and the
//! guard, a turning-aware plan, a controller, the guard on every twist, and the mux that decides
//! who owns the wheels. Here the "robot" is the kinematic `DiffDriveBase`; the three lines a real
//! robot replaces are marked `REAL ROBOT`.
//!
//! ```sh
//! cargo run --release -p nav-rs --example bring_your_own_loop
//! ```

use nav_rs::controller::{ControlInput, Controller, ControllerSpec, LocalController};
use nav_rs::costmap::{CostParams, UnknownPolicy, costmap, crop_costmap};
use nav_rs::follow::{Base, DiffDriveBase, DiffTwist, FollowParams, Limits};
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::guard::{Aimed, GuardParams, Verdict, guard_aimed};
use nav_rs::mux::{Holds, Mux};
use nav_rs::planner::{PlanOpts, Turns, first_blocked, plan_turning};
use nav_rs::sim::room;
use nav_rs::{Grid, Pose2};

/// Control period, s.
const DT_S: f64 = 0.05;
/// A fresh crop every this many ticks, the kept path checked every this many.
const CROP_EVERY: u64 = 2;
const CHECK_EVERY: u64 = 20;
/// The crop's side, cells.
const CROP_CELLS: usize = 80;

struct Report {
    ticks: u64,
    arrived: bool,
    pose: Pose2,
    plan_end: (f64, f64),
    /// How far the end pose is from the plan's end, m, and what counts as there.
    miss_m: f64,
    tol_m: f64,
    stops: usize,
    replans: usize,
    contacts: usize,
    start: Pose2,
}

fn pose(x_m: f64, y_m: f64, deg: f64) -> Pose2 {
    Pose2 {
        x_m,
        y_m,
        theta_rad: deg.to_radians(),
    }
}

/// Up to `max_ticks` control ticks towards the goal.
fn run(max_ticks: u64) -> Report {
    // REAL ROBOT: the grid comes from your mapper (int8 log-odds, nav_msgs/OccupancyGrid layout).
    let world: Grid<i8> = room(8.0, 0.05, &[(0.6, -1.5, 3.0, 0.8)]);
    let (start, goal) = (pose(0.0, 0.0, 90.0), pose(2.0, 1.6, 0.0));

    // One outline everywhere: the costmap, the planner, the guard and the controller.
    let fp = REFERENCE_BOX;
    let limits = Limits::default();
    let follow = FollowParams {
        xy_tol_m: 0.05,
        ..FollowParams::default()
    };
    let cost_params = CostParams {
        footprint: fp,
        unknown_policy: UnknownPolicy::Forbid,
        ..CostParams::default()
    };
    let opts = PlanOpts {
        footprint: fp,
        ..PlanOpts::default()
    };
    let guard_params = GuardParams {
        footprint: fp,
        unknown_policy: UnknownPolicy::Forbid,
        ..GuardParams::default()
    };
    let base = DiffDriveBase { limits };
    let mut controller = LocalController::new(ControllerSpec::Rpp(follow));
    let mut mux = Mux::new(Holds::default());

    let plan = |cost: &Grid<u8>, from: Pose2| {
        let turns = Turns::rpp(&follow, limits.v_max, from.theta_rad, goal.theta_rad);
        plan_turning(
            cost,
            (from.x_m, from.y_m),
            (goal.x_m, goal.y_m),
            &opts,
            &turns,
        )
    };
    let cost = costmap(&world, &cost_params);
    let mut path = plan(&cost, start).expect("a plan round the block");
    controller.new_path();
    let plan_end = *path.last().expect("a plan has an end");

    let mut q = start;
    let mut wheels = DiffTwist::ZERO;
    let mut crop = crop_costmap(&world, q.x_m, q.y_m, CROP_CELLS, &cost_params);
    let mut crop_tick = 0;
    let (mut stops, mut replans, mut contacts, mut ticks) = (0, 0, 0, 0);
    while ticks < max_ticks && !controller.done() {
        let i = ticks;
        // REAL ROBOT: the pose comes from your localisation, in the grid's frame.
        if i.is_multiple_of(CROP_EVERY) {
            crop = crop_costmap(&world, q.x_m, q.y_m, CROP_CELLS, &cost_params);
            crop_tick = i;
        }
        let age_ms = (i - crop_tick) * (DT_S * 1000.0) as u64;
        if i.is_multiple_of(CHECK_EVERY)
            && first_blocked(&path, &crop, &fp).is_some()
            && let Ok(fresh) = plan(&cost, q)
        {
            path = fresh;
            controller.new_path();
            replans += 1;
        }

        let input = ControlInput {
            pose: q,
            path: &path,
            legs: &[],
            goal_yaw: goal.theta_rad,
            crop: Some(&crop),
            movers: &[],
            dt: DT_S,
            footprint: fp,
        };
        controller.prepare(&base, &input);
        let step = controller.step(&base, &input);
        let aimed = Aimed {
            cmd: step.cmd,
            turn_to: controller.turning_to(),
        };
        let guard = |aimed| guard_aimed(aimed, q, Some(&crop), age_ms, &[], &base, &guard_params);
        let (cmd, verdict) = guard(aimed);
        if matches!(verdict, Verdict::Stopped(_)) {
            stops += 1;
            controller.note_stopped();
        }
        // The mux: no operator, no estop. `None` means the owner did not speak: the wheels hold
        // their last twist, guarded again from where the base stands.
        let now_ns = i * (DT_S * 1e9) as u64;
        wheels = mux
            .tick(now_ns, None, Some(cmd), false, true)
            .unwrap_or_else(|| {
                guard(Aimed {
                    cmd: wheels,
                    turn_to: None,
                })
                .0
            });

        // REAL ROBOT: send `wheels` to the base driver instead of integrating it here.
        q = base.step(q, wheels, DT_S);
        contacts += usize::from(fp.first_hit(&cost, q.x_m, q.y_m, q.theta_rad).is_some());
        ticks += 1;
    }
    let miss_m = (q.x_m - plan_end.0).hypot(q.y_m - plan_end.1);
    Report {
        ticks,
        arrived: controller.done(),
        pose: q,
        plan_end,
        miss_m,
        tol_m: follow.xy_tol_m + 0.01,
        stops,
        replans,
        contacts,
        start,
    }
}

fn main() {
    let r = run(2400);
    println!(
        "start: x {:.3} m, y {:.3} m, yaw {:.1} deg",
        r.start.x_m,
        r.start.y_m,
        r.start.theta_rad.to_degrees()
    );
    println!("arrived: {}", r.arrived);
    println!("ticks: {}, time_s: {:.2}", r.ticks, r.ticks as f64 * DT_S);
    println!(
        "pose: x {:.3} m, y {:.3} m, yaw {:.1} deg",
        r.pose.x_m,
        r.pose.y_m,
        r.pose.theta_rad.to_degrees()
    );
    println!(
        "plan end: ({:.3}, {:.3}), off by {:.3} m",
        r.plan_end.0, r.plan_end.1, r.miss_m
    );
    println!(
        "guard stops: {}, replans: {}, contacts: {}",
        r.stops, r.replans, r.contacts
    );
    assert!(r.arrived, "the controller never finished");
    assert!(r.miss_m <= r.tol_m, "{} m from the plan's end", r.miss_m);
    assert_eq!(r.contacts, 0);
}

#[cfg(test)]
mod tests {
    #[test]
    fn smoke() {
        let r = super::run(60);
        assert_eq!(r.contacts, 0);
        assert_ne!(r.pose, r.start, "the base never moved");
    }
}
