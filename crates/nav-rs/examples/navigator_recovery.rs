//! What the navigator does when the way is shut, in three acts on one open room with the
//! navigator on (`SimParams::navigator`):
//!
//! 1. a box appears on the path: one replan round it, and the goal is reached;
//! 2. a wall closes the way under [`OnBlock::Recover`]: the base parks and the goal ends
//!    `Aborted(Blocked)`, without touching anything;
//! 3. the same wall under [`OnBlock::Ask`]: the navigator parks and reports why, with the
//!    options it has. The caller answers `Wait`; the wall is taken away, and the goal carries on
//!    by itself to the end.
//!
//! ```sh
//! cargo run --release -p nav-rs --example navigator_recovery
//! ```

use nav_rs::controller::ControllerSpec;
use nav_rs::costmap::{CostParams, UnknownPolicy};
use nav_rs::follow::{FollowParams, Limits};
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::guard::{GuardParams, Verdict};
use nav_rs::navigator::{NavigatorParams, OnBlock, choice_name};
use nav_rs::sim::{Sim, SimParams, room};
use nav_rs::state::{AbortReason, Choice, NavState};
use nav_rs::{Grid, Pose2};

const START: Pose2 = Pose2 {
    x_m: -1.8,
    y_m: 0.0,
    theta_rad: 0.0,
};
const GOAL: Pose2 = Pose2 {
    x_m: 1.8,
    y_m: 0.0,
    theta_rad: 0.0,
};

fn params(on_block: OnBlock) -> SimParams {
    SimParams {
        footprint: REFERENCE_BOX,
        limits: Limits {
            v_max: 0.2,
            w_max: 0.5,
            a_lin: 0.4,
            a_ang: 1.5,
        },
        cost: CostParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..CostParams::default()
        },
        guard: GuardParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..GuardParams::default()
        },
        controller: ControllerSpec::Rpp(FollowParams {
            xy_tol_m: 0.05,
            ..FollowParams::default()
        }),
        navigator: Some(NavigatorParams {
            on_block,
            ..NavigatorParams::default()
        }),
        ..SimParams::default()
    }
}

/// What one act did.
#[derive(Debug, Default)]
struct Act {
    state: Option<NavState>,
    ticks: u64,
    replans: usize,
    stops: usize,
    contacts: usize,
}

/// Step until the goal ends, or `until` says stop, or `max` ticks; `world_at` swaps the world
/// in at a tick.
fn act(
    sim: &mut Sim,
    max: u64,
    world_at: Option<(u64, &Grid<i8>)>,
    until: impl Fn(&Sim) -> bool,
) -> Act {
    let mut a = Act::default();
    for n in 0..max {
        if let Some((at, w)) = world_at
            && n == at
        {
            sim.set_world(w.clone());
        }
        if !sim.state().is_active() || until(sim) {
            break;
        }
        let t = sim.step();
        a.ticks += 1;
        a.replans += usize::from(t.replanned);
        a.stops += usize::from(matches!(t.verdict, Verdict::Stopped(_)));
        a.contacts += usize::from(t.contact);
    }
    a.state = Some(sim.state());
    a
}

struct Acts {
    boxed: Act,
    recovered: Act,
    asked: Act,
    /// The report act 3 printed: its cause and the options, `name: feasible`.
    report: String,
    answered: Act,
}

fn run() -> Acts {
    let open = room(8.0, 0.05, &[]);
    let boxed = room(8.0, 0.05, &[(0.4, -0.3, 0.8, 0.3)]);
    let wall = room(8.0, 0.05, &[(0.6, -4.0, 0.7, 4.0)]);

    // 1. A box on the path at tick 80.
    let mut sim = Sim::new(open.clone(), START, params(OnBlock::Recover)).expect("params");
    sim.set_goal(GOAL).expect("a plan");
    let boxed_act = act(&mut sim, 2000, Some((80, &boxed)), |_| false);

    // 2. A wall across the way at tick 60, recovery on its own.
    let mut sim = Sim::new(open.clone(), START, params(OnBlock::Recover)).expect("params");
    sim.set_goal(GOAL).expect("a plan");
    let recovered = act(&mut sim, 600, Some((60, &wall)), |_| false);

    // 3. The same wall, and a caller to ask.
    let mut sim = Sim::new(open.clone(), START, params(OnBlock::Ask)).expect("params");
    sim.set_goal(GOAL).expect("a plan");
    let asked = act(&mut sim, 600, Some((60, &wall)), |s| {
        s.state() == NavState::Blocked
    });
    let r = sim.report().expect("parked with a report").clone();
    let options: Vec<String> = r
        .options
        .iter()
        .map(|o| format!("{}: {}", choice_name(o.choice).unwrap_or("?"), o.feasible))
        .collect();
    let report = format!(
        "{} at ({:.2}, {:.2}); {}",
        r.cause.name(),
        r.at.x_m,
        r.at.y_m,
        options.join(", ")
    );
    sim.resolve(r.seq, Choice::Wait)
        .expect("wait is always open");
    // Somebody moves the wall away.
    sim.set_world(open);
    let answered = act(&mut sim, 2000, None, |_| false);
    Acts {
        boxed: boxed_act,
        recovered,
        asked,
        report,
        answered,
    }
}

fn main() {
    let a = run();
    println!(
        "1. box on the path: {:?} in {} ticks, {} replan(s), {} contacts",
        a.boxed.state.unwrap(),
        a.boxed.ticks,
        a.boxed.replans,
        a.boxed.contacts
    );
    println!(
        "2. wall, recover: {:?} in {} ticks, {} guard stops, {} contacts",
        a.recovered.state.unwrap(),
        a.recovered.ticks,
        a.recovered.stops,
        a.recovered.contacts
    );
    println!(
        "3. wall, ask: {:?} after {} ticks: {}",
        a.asked.state.unwrap(),
        a.asked.ticks,
        a.report
    );
    println!(
        "   answered wait, wall taken away: {:?} in {} more ticks, {} contacts",
        a.answered.state.unwrap(),
        a.answered.ticks,
        a.answered.contacts
    );
    check(&a);
}

fn check(a: &Acts) {
    assert_eq!(a.boxed.state, Some(NavState::Succeeded));
    assert!(a.boxed.replans >= 1);
    assert_eq!(a.boxed.contacts, 0);
    assert_eq!(
        a.recovered.state,
        Some(NavState::Aborted(AbortReason::Blocked))
    );
    assert_eq!(a.recovered.contacts, 0);
    assert_eq!(a.asked.state, Some(NavState::Blocked));
    assert!(a.report.starts_with("path_blocked"), "{}", a.report);
    assert_eq!(a.answered.state, Some(NavState::Succeeded));
    assert_eq!(a.answered.contacts + a.asked.contacts, 0);
}

#[cfg(test)]
mod tests {
    #[test]
    fn smoke() {
        super::check(&super::run());
    }
}
