//! What wheel slip costs, and a scan matcher paying it back.
//!
//! The odometry misreads the wheels: turns by 12 % too much, distance by 3 %. The stack drives on
//! the pose it believes, `correction.compose(odom)` (`Sim::set_correction`), while the base moves
//! as it truly does. Two runs over the same known map, to the same goal:
//!
//! - A, no localizer: the correction stays the identity, the believed pose drifts, and the base
//!   ends far from the goal it believes it reached.
//! - B, a [`Localizer`] on the known map: every fourth tick a range scan is matched from the
//!   correction in force, in a wider window while no match has confirmed it; matches that agree
//!   across motion are adopted and fed back. The base ends on the goal.
//!
//! ```sh
//! cargo run --release -p nav-rs --example localize_slip
//! ```

use std::f64::consts::{FRAC_PI_2, PI};

use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::localize::{LocalizeParams, Localizer, Reference, SearchWindow};
use nav_rs::sim::{Rect, Sim, SimParams, Slip, room};
use nav_rs::state::NavState;
use nav_rs::{Grid, Pose2};

/// An 8 m room with its walls, a few boxes and a partition.
const WALLS: [Rect; 9] = [
    (-4.0, -4.0, 4.0, -3.9),
    (-4.0, 3.9, 4.0, 4.0),
    (-4.0, -4.0, -3.9, 4.0),
    (3.9, -4.0, 4.0, 4.0),
    (-1.6, -1.2, -1.0, -0.6),
    (0.8, 1.0, 1.6, 1.4),
    (1.8, -2.6, 2.2, -1.6),
    (-0.1, 1.6, 0.1, 3.9),
    (-3.0, 1.0, -2.2, 1.2),
];
const START: Pose2 = Pose2 {
    x_m: -3.0,
    y_m: -3.0,
    theta_rad: 0.0,
};
const GOALS: [Pose2; 3] = [
    Pose2 {
        x_m: 2.8,
        y_m: -3.0,
        theta_rad: FRAC_PI_2,
    },
    Pose2 {
        x_m: 2.8,
        y_m: 2.8,
        theta_rad: PI,
    },
    Pose2 {
        x_m: 1.0,
        y_m: 0.0,
        theta_rad: -FRAC_PI_2,
    },
];
const SLIP: Slip = Slip {
    v_gain: 0.03,
    w_gain: 0.12,
    v_noise: 0.0,
    w_noise: 0.0,
    seed: 2,
};
/// Scans are matched every this many ticks.
const SCAN_EVERY: u64 = 4;
/// While no match has confirmed the correction in force, the search widens to this: a 12 % turn
/// slip carries the dead reckoning past the default window's 8 deg within one turn in place, and
/// from outside the window the pose is never found again.
const RECOVER_WINDOW: SearchWindow = SearchWindow {
    xy_m: 1.0,
    yaw_rad: PI / 4.0,
};

#[derive(Debug)]
struct Run {
    state: NavState,
    /// From the true end pose to the last goal, m.
    miss_m: f64,
    /// From the believed end pose to the true one, m.
    belief_error_m: f64,
    contacts: usize,
    adopted: u64,
    updates: u64,
    ticks: u64,
}

fn run(localize: bool) -> Run {
    let world: Grid<i8> = room(8.0, 0.05, &WALLS);
    let params = SimParams {
        footprint: REFERENCE_BOX,
        slip: SLIP,
        ..SimParams::default()
    };
    let mut sim = Sim::new(world.clone(), START, params).expect("params");
    sim.set_correction(Some(Pose2::IDENTITY));
    let lp = LocalizeParams::default();
    let reference = Reference::new(&world, &lp).expect("the room is a map");
    let mut loc = Localizer::new(reference, lp, Pose2::IDENTITY).expect("params");
    let (mut contacts, mut ticks) = (0, 0u64);
    let mut state = NavState::Idle;
    for goal in GOALS {
        if sim.set_goal(goal).is_err() {
            state = sim.state();
            break;
        }
        while sim.state().is_active() && ticks < 20_000 {
            contacts += usize::from(sim.step().contact);
            ticks += 1;
            if localize && ticks.is_multiple_of(SCAN_EVERY) {
                let points = sim.scan().points();
                let window = if loc.status().since_confirmed > 0 {
                    RECOVER_WINDOW
                } else {
                    SearchWindow::default()
                };
                loc.update(&points, sim.odom(), window);
                sim.set_correction(Some(loc.correction()));
            }
        }
        state = sim.state();
        if state != NavState::Succeeded {
            break;
        }
    }
    let (p, b) = (sim.pose(), sim.believed());
    let last = GOALS[GOALS.len() - 1];
    let status = loc.status();
    Run {
        state,
        miss_m: (p.x_m - last.x_m).hypot(p.y_m - last.y_m),
        belief_error_m: (p.x_m - b.x_m).hypot(p.y_m - b.y_m),
        contacts,
        adopted: status.adopted,
        updates: status.updates,
        ticks,
    }
}

fn main() {
    let a = run(false);
    let b = run(true);
    for (name, r) in [("A, odometry only", &a), ("B, localized", &b)] {
        println!(
            "{name}: {:?} after {} ticks, {:.3} m from the goal, belief off by {:.3} m, \
             {} contacts, {} of {} matches adopted",
            r.state, r.ticks, r.miss_m, r.belief_error_m, r.contacts, r.adopted, r.updates
        );
    }
    check(&a, &b);
}

fn check(a: &Run, b: &Run) {
    assert!(a.state != NavState::Succeeded || a.miss_m > 0.3, "{a:?}");
    assert_eq!(b.state, NavState::Succeeded, "{b:?}");
    assert!(b.miss_m <= 0.15, "{b:?}");
    assert!(b.adopted >= 1, "{b:?}");
    assert_eq!(b.contacts, 0, "{b:?}");
}

#[cfg(test)]
mod tests {
    #[test]
    fn smoke() {
        super::check(&super::run(false), &super::run(true));
    }
}
