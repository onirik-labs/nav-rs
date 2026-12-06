//! The `serde` feature: every parameter type goes out and comes back unchanged, a partial
//! config fills in from the defaults, and a key nobody reads is refused.

#![cfg(feature = "serde")]

use nav_rs::controller::ControllerSpec;
use nav_rs::costmap::CostParams;
use nav_rs::explore::Frontier;
use nav_rs::follow::FollowParams;
use nav_rs::footprint::{Footprint, REFERENCE_BOX};
use nav_rs::guard::GuardParams;
use nav_rs::mppi::MppiParams;
use nav_rs::planner::PlanOpts;
use nav_rs::sim::SimParams;
use nav_rs::{Grid, Pose2};

#[test]
fn the_parameter_types_round_trip() {
    let params = SimParams {
        footprint: REFERENCE_BOX,
        controller: ControllerSpec::Mppi {
            follow: FollowParams::default(),
            mppi: MppiParams::default(),
        },
        ..SimParams::default()
    };
    let json = serde_json::to_string(&params).unwrap();
    assert_eq!(serde_json::from_str::<SimParams>(&json).unwrap(), params);
    let grid = Grid::new(-1.0, 2.0, 0.05, 3, 2, -10i8);
    let json = serde_json::to_string(&grid).unwrap();
    assert_eq!(serde_json::from_str::<Grid<i8>>(&json).unwrap(), grid);
}

#[test]
fn a_partial_config_fills_in_from_the_defaults() {
    let cost: CostParams = serde_json::from_str(
        r#"{"inflation_radius_m": 0.5, "unknown_policy": "Forbid",
            "footprint": {"Circle": {"radius_m": 0.3}}}"#,
    )
    .unwrap();
    let want = CostParams {
        inflation_radius_m: 0.5,
        unknown_policy: nav_rs::costmap::UnknownPolicy::Forbid,
        footprint: Footprint::Circle { radius_m: 0.3 },
        ..CostParams::default()
    };
    assert_eq!(cost, want);
    assert_eq!(
        serde_json::from_str::<GuardParams>("{}").unwrap(),
        GuardParams::default()
    );
    assert_eq!(
        serde_json::from_str::<PlanOpts>("{}").unwrap(),
        PlanOpts::default()
    );
}

#[test]
fn a_key_nobody_reads_is_refused() {
    let err = serde_json::from_str::<CostParams>(r#"{"inflation_radius": 0.5}"#).unwrap_err();
    assert!(err.to_string().contains("inflation_radius"), "{err}");
}

#[test]
fn a_frontier_serialises_with_its_goal_pose() {
    let f = Frontier {
        x: 1.0,
        y: 2.0,
        cells: 7,
        goal: Pose2 {
            x_m: 0.5,
            y_m: 2.0,
            theta_rad: 0.0,
        },
        distance_m: 0.5,
    };
    let v: serde_json::Value = serde_json::to_value(f).unwrap();
    assert_eq!(v["cells"], 7);
    assert_eq!(v["goal"]["x_m"], 0.5);
}
