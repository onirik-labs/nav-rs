//! A controller of your own behind the `Controller` trait, driven by hand through the simulator
//! with the guard on every twist it proposes. The controller is deliberately simple: turn toward
//! the next waypoint, then drive at it. The path is the stack's turning-aware A*.
//!
//! ```sh
//! cargo run --release -p nav-rs --example custom_controller
//! ```

use nav_rs::controller::{ControlInput, ControlStep, Controller};
use nav_rs::costmap::costmap;
use nav_rs::follow::{Base, DiffDriveBase, DiffTwist};
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::guard::Verdict;
use nav_rs::planner::{Planner, TurningAStar};
use nav_rs::sim::{Sim, SimParams, room};
use nav_rs::{Pose2, wrap};

/// Turn toward the next waypoint, then drive at it.
#[derive(Default)]
struct WaypointController {
    /// The waypoint being driven at.
    i: usize,
    /// The last forward speed asked for: the ramp's memory.
    v: f64,
    done: bool,
}

impl WaypointController {
    /// A waypoint closer than this is passed.
    const REACH_M: f64 = 0.25;
    /// Within this of the path's end the controller is done.
    const DONE_M: f64 = 0.15;
    /// Further off the nose than this, turn in place.
    const TURN_RAD: f64 = 0.6;
    /// Turn rate per radian of heading error, 1/s.
    const K_TURN: f64 = 2.0;
}

impl Controller for WaypointController {
    fn new_path(&mut self) {
        self.i = 1;
        self.done = false;
    }

    fn note_stopped(&mut self) {
        self.v = 0.0;
    }

    fn done(&self) -> bool {
        self.done
    }

    fn remaining(&self, _pose: Pose2, path: &[(f64, f64)]) -> Vec<(f64, f64)> {
        path.get(self.i..).map(<[_]>::to_vec).unwrap_or_default()
    }

    fn step<B: Base>(&mut self, base: &B, input: &ControlInput) -> ControlStep {
        let (q, path) = (input.pose, input.path);
        let Some(&end) = path.last() else {
            return ControlStep::default();
        };
        if (q.x_m - end.0).hypot(q.y_m - end.1) < Self::DONE_M {
            self.done = true;
        }
        if self.done {
            self.v = 0.0;
            return ControlStep::default();
        }
        let near = |p: (f64, f64)| (p.0 - q.x_m).hypot(p.1 - q.y_m) < Self::REACH_M;
        while self.i < path.len() - 1 && near(path[self.i]) {
            self.i += 1;
        }
        let target = path[self.i.min(path.len() - 1)];
        let err = wrap((target.1 - q.y_m).atan2(target.0 - q.x_m) - q.theta_rad);
        let lim = base.limits();
        let w = (Self::K_TURN * err).clamp(-lim.w_max, lim.w_max);
        let v_want = if err.abs() < Self::TURN_RAD {
            lim.v_max * err.cos().max(0.0)
        } else {
            0.0
        };
        // Speed up no faster than the base can; slow down at once.
        self.v = v_want.min(self.v + lim.a_lin * input.dt);
        ControlStep {
            cmd: DiffTwist { v: self.v, w },
            ..ControlStep::default()
        }
    }
}

struct Report {
    ticks: usize,
    pose: Pose2,
    goal: Pose2,
    stops: usize,
    contacts: usize,
}

/// Up to `max_ticks` ticks of the controller, guarded by the sim.
fn run(max_ticks: usize) -> Report {
    let world = room(6.0, 0.05, &[(-0.1, -3.0, 0.1, 1.5)]);
    let start = Pose2 {
        x_m: -2.0,
        y_m: 0.0,
        theta_rad: 0.0,
    };
    let goal = Pose2 { x_m: 2.0, ..start };
    let params = SimParams {
        footprint: REFERENCE_BOX,
        ..SimParams::default()
    };
    let mut sim = Sim::new(world, start, params).expect("valid parameters");
    let p = *sim.params();
    let path = TurningAStar {
        opts: p.plan,
        follow: p.follow(),
        v_max: p.limits.v_max,
    }
    .plan(&costmap(sim.world(), &p.cost), start, goal)
    .expect("a plan through the gap");

    let base = DiffDriveBase { limits: p.limits };
    let mut ctl = WaypointController::default();
    ctl.new_path();
    let (mut stops, mut contacts, mut ticks) = (0, 0, 0);
    while ticks < max_ticks && !ctl.done() {
        let input = ControlInput {
            pose: sim.pose(),
            path: &path,
            legs: &[],
            goal_yaw: goal.theta_rad,
            crop: Some(sim.crop()),
            movers: &[],
            dt: p.dt_s,
            footprint: p.footprint,
        };
        let step = ctl.step(&base, &input);
        // Guarded, muxed and integrated as the stack's own controllers are.
        let tick = sim.step_with(step.cmd);
        if matches!(tick.verdict, Verdict::Stopped(_)) {
            stops += 1;
            ctl.note_stopped();
        }
        contacts += usize::from(tick.contact);
        ticks += 1;
    }
    Report {
        ticks,
        pose: sim.pose(),
        goal,
        stops,
        contacts,
    }
}

fn main() {
    let r = run(2400);
    let miss = (r.pose.x_m - r.goal.x_m).hypot(r.pose.y_m - r.goal.y_m);
    println!("ticks: {}, time_s: {:.2}", r.ticks, r.ticks as f64 * 0.05);
    println!(
        "pose: x {:.3} m, y {:.3} m, {:.3} m from the goal",
        r.pose.x_m, r.pose.y_m, miss
    );
    println!("guard stops: {}, contacts: {}", r.stops, r.contacts);
    assert!(miss <= 0.15, "{miss} m from the goal");
    assert_eq!(r.contacts, 0);
}

#[cfg(test)]
mod tests {
    #[test]
    fn smoke() {
        let r = super::run(100);
        assert_eq!(r.contacts, 0);
    }
}
