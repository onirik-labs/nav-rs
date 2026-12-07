//! One function per asset. Each runs the simulator with fixed seeds, asserts the run it shows
//! (a scene that does not hold panics, so a picture never shows a run the stack did not make),
//! and draws it.

pub mod frontiers;
pub mod guard;
pub mod hero;
pub mod keepout;
pub mod versus;

use std::time::Duration;

use nav_rs::Pose2;
use nav_rs::controller::ControllerSpec;
use nav_rs::costmap::{CostParams, UnknownPolicy};
use nav_rs::follow::FollowParams;
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::guard::GuardParams;
use nav_rs::guard::Verdict;
use nav_rs::mppi::MppiParams;
use nav_rs::sim::{Sim, SimParams};

use crate::canvas::Canvas;
use crate::layers;
use crate::palette::INK;

/// A rendered file.
pub struct Asset {
    /// The file name in the output directory.
    pub file: &'static str,
    pub bytes: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    /// What the run did, for the console.
    pub note: String,
}

/// A scene: renders its asset.
pub type Scene = fn() -> Asset;

/// The asset names, in render order, and their scenes.
pub const SCENES: [(&str, Scene); 5] = [
    ("hero", hero::render),
    ("rpp-vs-mppi", versus::render),
    ("guard", guard::render),
    ("keepout", keepout::render),
    ("frontiers", frontiers::render),
];

/// MPPI, seeded, unbudgeted and on one thread: the same decisions on every run.
pub fn mppi() -> ControllerSpec {
    ControllerSpec::Mppi {
        follow: FollowParams::default(),
        mppi: MppiParams {
            budget: Duration::MAX,
            seed: 0x5eed,
            threads: 1,
            ..MppiParams::default()
        },
    }
}

pub fn rpp() -> ControllerSpec {
    ControllerSpec::Rpp(FollowParams::default())
}

/// The reference box, unknown cells forbidden to the planner and the guard.
pub fn params(controller: ControllerSpec) -> SimParams {
    SimParams {
        footprint: REFERENCE_BOX,
        cost: CostParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..CostParams::default()
        },
        guard: GuardParams {
            unknown_policy: UnknownPolicy::Forbid,
            ..GuardParams::default()
        },
        controller,
        ..SimParams::default()
    }
}

/// One moment of a goal run: the plan, MPPI's solve when this tick ran one, the trail, the goal,
/// and the outline at `at` (the pose the tick started from) in the colour of its verdict.
pub fn draw_run(
    c: &mut Canvas,
    sim: &Sim,
    at: Pose2,
    trail: &[(f64, f64)],
    verdict: Verdict,
    solved: bool,
) {
    layers::plan(c, sim.path());
    if solved {
        layers::rollouts(c, sim.controller(), at, sim.params().limits);
    }
    layers::trail(c, trail);
    if let Some(goal) = sim.goal() {
        layers::goal(c, goal);
    }
    layers::outline(c, at, 2, layers::verdict_colour(verdict));
}

/// A panel's label, top left.
pub fn label(c: &mut Canvas, text: &str) {
    c.text(6, 6, text, 2, INK);
}
