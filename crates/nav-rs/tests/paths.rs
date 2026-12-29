//! The public paths consumers write, as `use` lines: it compiles, or a change broke a path.
//! Removing or moving any of them is a breaking change (see `CHANGELOG.md`).

#![allow(unused_imports)]

use nav_rs::behaviors::{
    ACT_MAX_S, ALLOW_UNKNOWN_MAX_M, ActParams, CONTACT_V_MAX, Contact, ContactMask, MASK_MARGIN_M,
    MASK_STEP_M, MOVED_MIN_M, MoveRun, Outcome, STALL_AFTER_M,
};
use nav_rs::blocked::blocker::{
    Affordance, Blocker, GRASP_MAX_M, LABELS, MOVABLE_MAX_M, Obj, affordance, blocker_at,
    find_blocker,
};
use nav_rs::blocked::options::{
    APPROACH_GAP_M, Infeasible, PickOpt, PickParams, PushOpt, PushParams, RerouteOpt,
    UNMAPPED_SHARE, direction_near, pick_place, push, reroute, through_unmapped, to_path,
};
use nav_rs::blocked::person::{
    HORIZON_S, MIN_SPAN_NS, MOVING_MPS, Motion, MotionKind, WINDOW_NS, clear_after, motion,
    velocity,
};
use nav_rs::cells::{CLEARED_LOGIT, GRID_LOGIT_CLAMP, GRID_UNKNOWN, is_occupied};
use nav_rs::controller::{
    ControlInput, ControlStep, Controller, ControllerSpec, LocalController, Mover,
};
use nav_rs::costmap::{
    Circle, CostParams, FREE, FREE_LOGIT, FREE_LOGIT_MAX, Footprint as CostmapFootprint, INSCRIBED,
    LETHAL, MAX_NON_INSCRIBED, NO_INFORMATION, UnknownPolicy, centre_blocked, costmap,
    crop_costmap, mask_box, nearest_lethal_m, paint_keepouts,
};
use nav_rs::denoise::{SPECK_WINDOW_MAX, SpeckFilter, denoise_keeping, with_raw_near};
use nav_rs::explore::{
    Ahead, Cone, End, Explorer, ExplorerParams, FREE_CELL, FRONTIER_REACH_M, FloorCell, Frontier,
    Frontiers, Known, MAX_FRONTIERS, OCCUPIED_CELL, Offer, Sight, Step, Strategy, Toward, Views,
    Ways, approach_goal, decode, frontiers, is_free, known_free, nearest_free, next_goals,
    occupied_within as explore_occupied_within, unknown_m,
};
use nav_rs::follow::{Base, DiffDriveBase, DiffTwist, FollowParams, Follower, Limits, Phase};
use nav_rs::follow_curve::{CurveFollowParams, CurveFollower, RoomSpeed};
use nav_rs::follow_legs::LegFollower;
use nav_rs::footprint::{
    Footprint, Hit, Hull, Points, Pressed, REFERENCE_BOX, REFERENCE_BOX_M, REFERENCE_PADDING_M,
    lethal_within,
};
use nav_rs::gap::{Drift, GapParams, Steered, steer};
use nav_rs::goals::mission::{
    Leg, LegEnd, LegRecord, Mission, MissionCmd, MissionParams, MissionPhase, OnFailure,
};
use nav_rs::goals::places::{Place, PlaceError, Places};
use nav_rs::goals::{Evidence, GoalCheck, GoalRefusal, RefusalReason, check_goal, refuse_plan};
use nav_rs::guard::{
    Aimed, Areas, GuardParams, StopReason, Verdict, guard, guard_aimed, guard_zoned,
};
use nav_rs::localize::{
    Agreement, Consensus, LocalizeParams, LocalizeStatus, Localizer, MapRefused, Match,
    MatchRefused, Quality, Reference, SearchWindow,
};
use nav_rs::mapping::{Mapper, MapperParams, RangeScan};
#[cfg(feature = "mcp")]
use nav_rs::mcp::{
    backend::{Localization, NavBackend, SimBackend, Status, StepReport},
    maps::{Placement, SYNTHETIC, from_file, synthetic},
    serve_stdio,
    server::Server,
    view::{BLOCK_M, Overlay, summary},
};
use nav_rs::mppi::{
    BoxRules, Mppi, MppiFollower, MppiParams, MppiWeights, Solution, Target, WindowPoint,
    path_window,
};
use nav_rs::mux::{Holds, Mux, Owner, select};
use nav_rs::navigator::{
    BlockCause, BlockedOption, BlockedReport, Navigator, NavigatorParams, OnBlock, PlanRequest,
    Planned, Proposal, ResolveError, View, choice_from_name, choice_name, clear_around,
};
use nav_rs::planner::{
    AStar, CurveAStar, CurveFloor, CurveGoal, CurveHold, CurveNearest, CurveParams, CurveProgress,
    CurveUnreached, Gear, Leg as PlannedLeg, Nearest, PlanError, PlanOpts, Planner, Refused,
    SCAN_STEP_RAD, SpinAStar, SpinTable, Through, Tight, TightWhy, TurningAStar, Turns, Unreached,
    ZonedAStar, first_blocked, legs_blocked, legs_clear, legs_of, path_length, path_of, plan,
    plan_turning, plan_valid, plan_with_zones, round_corners, simplify,
};
use nav_rs::sim::{
    FLOOR_LOGIT, Noise, RangeSensor, Rect, Sim, SimParams, Slip, Tick, WALL_LOGIT, room, room_where,
};
use nav_rs::state::{AbortReason, Choice, Event, NavState, next};
use nav_rs::zones::{
    DEFAULT_MARGIN_M, MAX_COORD_M, MAX_MARGIN_CELLS, MAX_MARGIN_M, MAX_VERTICES, MAX_ZONES,
    MIN_RES_M, MIN_SPEED_LIMIT_MPS, MIN_VERTICES, SpeedZone, SpeedZones, ZoneError, ZoneLayer,
    footprint_touches, repaint,
};
use nav_rs::{Grid, Pose2, Twist2, denoise, wrap, wrap_pi};

/// The root items are the ones the modules use: one `Grid`, one `Pose2`, one wrap.
#[test]
fn the_public_paths_resolve_to_one_set_of_types() {
    let g: nav_rs::Grid<i8> = Grid::new(0.0, 0.0, 0.05, 4, 4, GRID_UNKNOWN);
    let cost: nav_rs::Grid<u8> = costmap(&g, &CostParams::default());
    assert_eq!(cost.data.len(), 16);
    let p: nav_rs::Pose2 = Pose2::default();
    assert_eq!(p.stepped(Twist2::new(1.0, 0.0, 0.0), 1.0).x_m, 1.0);
    assert_eq!(wrap(7.0), wrap_pi(7.0));
    assert_eq!(
        (GRID_UNKNOWN, GRID_LOGIT_CLAMP, CLEARED_LOGIT),
        (-128, 126, -1)
    );
    assert!(is_occupied(1) && !is_occupied(0) && !is_occupied(GRID_UNKNOWN));
    assert_eq!(nav_rs::denoise(&g, 1), nav_rs::denoise::denoise(&g, 1));
    assert_eq!(NavState::Following.code(), (2, 0));
    assert_eq!(PlanError::NoPath as u8, 5);

    // The planner seam and its wrappers: `AStar: Planner` must type-check at these paths.
    let mut astar = nav_rs::planner::AStar::default();
    let path =
        nav_rs::planner::Planner::plan(&mut astar, &cost, p, nav_rs::Pose2 { x_m: 0.1, ..p });
    assert!(path.is_ok() || path.is_err());
    // The inspection accessors: the rollouts an MPPI solve scored, and a sim's controller.
    let mppi = Mppi::new(MppiParams::default());
    assert_eq!(mppi.rollouts().count(), 0);
    let sim = Sim::new(room(2.0, 0.05, &[]), p, SimParams::default()).unwrap();
    assert!(matches!(
        sim.controller(),
        LocalController::Rpp(_) | LocalController::Mppi(_)
    ));
}
