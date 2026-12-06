//! The public paths consumers write, as `use` lines: it compiles, or a change broke a path.
//! Removing or moving any of them is a breaking change (see `docs/removed-api.md`).

#![allow(unused_imports)]

use nav_core::cells::{CLEARED_LOGIT, GRID_LOGIT_CLAMP, GRID_UNKNOWN, is_occupied};
use nav_core::{Twist2, wrap_pi};
use nav_rs::behaviors::{
    ACT_MAX_S, ALLOW_UNKNOWN_MAX_M, ActParams, CONTACT_V_MAX, Contact, ContactMask, MASK_MARGIN_M,
    MASK_STEP_M, MOVED_MIN_M, MoveRun, Outcome, STALL_AFTER_M,
};
use nav_rs::blocked::blocker::{
    Affordance, Blocker, LABELS, Obj, affordance, blocker_at, find_blocker,
};
use nav_rs::blocked::options::{
    APPROACH_GAP_M, Infeasible, PickParams, PushParams, direction_near, pick_place, push, reroute,
    through_unmapped, to_path, unknown_length_m,
};
use nav_rs::blocked::person::{MOVING_MPS, motion, velocity};
use nav_rs::controller::{
    ControlInput, ControlStep, Controller, ControllerSpec, LocalController, Mover,
};
use nav_rs::costmap::{
    Circle, CostParams, FREE, FREE_LOGIT, FREE_LOGIT_MAX, INSCRIBED, LETHAL, UnknownPolicy,
    centre_blocked, costmap, crop_costmap, mask_box, paint_keepouts,
};
use nav_rs::denoise::{SPECK_WINDOW_MAX, SpeckFilter, with_raw_near};
use nav_rs::follow::{Base, DiffDriveBase, DiffTwist, FollowParams, Follower, Limits};
use nav_rs::footprint::Footprint;
use nav_rs::guard::{Aimed, GuardParams, StopReason, Verdict, guard, guard_aimed};
use nav_rs::mppi::{MppiFollower, MppiParams, MppiWeights};
use nav_rs::mux::{Holds, Mux, Owner};
use nav_rs::planner::{
    PlanError, PlanOpts, Turns, first_blocked, path_length, plan, plan_turning, plan_valid,
    plan_with_zones,
};
use nav_rs::state::{AbortReason, Choice, Event, NavState, next};
use nav_rs::zones::{DEFAULT_MARGIN_M, MAX_ZONES, ZoneLayer, footprint_touches, repaint};
use nav_rs::{Grid, Pose2, denoise, wrap};

/// The root items are the ones the modules use: one `Grid`, one `Pose2`, one wrap.
#[test]
fn the_public_paths_resolve_to_one_set_of_types() {
    let g: nav_rs::Grid<i8> = Grid::new(0.0, 0.0, 0.05, 4, 4, GRID_UNKNOWN);
    let cost: nav_core::Grid<u8> = costmap(&g, &CostParams::default());
    assert_eq!(cost.data.len(), 16);
    let p: nav_core::Pose2 = nav_rs::Pose2::default();
    assert_eq!(p.stepped(Twist2::new(1.0, 0.0, 0.0), 1.0).x_m, 1.0);
    assert_eq!(wrap(7.0), wrap_pi(7.0));
    assert_eq!(nav_rs::denoise(&g, 1), nav_rs::denoise::denoise(&g, 1));
    assert_eq!(NavState::Following.code(), (2, 0));
    assert_eq!(PlanError::NoPath as u8, 5);
}
