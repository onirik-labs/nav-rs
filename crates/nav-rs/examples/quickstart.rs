//! The README's Rust quick start as a program: an 8 m room with a block in it, the whole loop
//! (costmap, plan, controller, guard, mux, base model) run by the simulator to a goal round the
//! block. Prints the state the goal ended in, the simulated time and the final pose.
//!
//! ```sh
//! cargo run --release -p nav-rs --example quickstart
//! ```

use nav_rs::Pose2;
use nav_rs::guard::Verdict;
use nav_rs::sim::{Sim, SimParams, room};
use nav_rs::state::NavState;

/// What a run did.
struct Report {
    state: NavState,
    time_s: f64,
    pose: Pose2,
    stops: usize,
    contacts: usize,
}

/// The README's snippet, run for at most `max_s` simulated seconds.
fn run(max_s: f64) -> Report {
    // An 8 m room at 5 cm cells with a block in it: (x0, y0, x1, y1) in metres.
    let world = room(8.0, 0.05, &[(0.6, -1.5, 3.0, 0.8)]);
    let start = Pose2 {
        x_m: 0.0,
        y_m: 0.0,
        theta_rad: 1.57,
    };
    let mut sim = Sim::new(world, start, SimParams::default()).expect("valid parameters");
    sim.set_goal(Pose2 {
        x_m: 2.0,
        y_m: 1.6,
        theta_rad: 0.0,
    })
    .expect("a plan exists");
    let (mut stops, mut contacts) = (0, 0);
    let state = sim.run(max_s, |tick| {
        stops += usize::from(matches!(tick.verdict, Verdict::Stopped(_)));
        contacts += usize::from(tick.contact);
    });
    Report {
        state,
        time_s: sim.time_s(),
        pose: sim.pose(),
        stops,
        contacts,
    }
}

fn main() {
    let r = run(120.0);
    println!("state: {:?}", r.state);
    println!("time_s: {:.2}", r.time_s);
    println!(
        "pose: x {:.3} m, y {:.3} m, yaw {:.1} deg",
        r.pose.x_m,
        r.pose.y_m,
        r.pose.theta_rad.to_degrees()
    );
    println!("guard stops: {}, contacts: {}", r.stops, r.contacts);
    assert_eq!(r.state, NavState::Succeeded);
    assert_eq!(r.contacts, 0);
}

#[cfg(test)]
mod tests {
    use nav_rs::state::NavState;

    #[test]
    fn smoke() {
        let r = super::run(120.0);
        assert_eq!(r.state, NavState::Succeeded, "at {:?}", r.pose);
        assert_eq!(r.contacts, 0);
    }
}
