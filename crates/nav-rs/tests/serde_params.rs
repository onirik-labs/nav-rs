//! The `serde` feature: every parameter type goes out and comes back unchanged, a partial
//! config fills in from the defaults, and a key nobody reads is refused.

#![cfg(feature = "serde")]

use nav_rs::controller::ControllerSpec;
use nav_rs::costmap::CostParams;
use nav_rs::explore::{Cone, ExplorerParams, Frontier, Frontiers};
use nav_rs::follow::FollowParams;
use nav_rs::follow_curve::{CurveFollowParams, RoomSpeed};
use nav_rs::footprint::{Footprint, Hull, REFERENCE_BOX};
use nav_rs::goals::{GoalCheck, MissionParams, OnFailure, Place, Places};
use nav_rs::guard::GuardParams;
use nav_rs::localize::{LocalizeParams, SearchWindow};
use nav_rs::mapping::MapperParams;
use nav_rs::mppi::MppiParams;
use nav_rs::navigator::{NavigatorParams, OnBlock};
use nav_rs::planner::{CurveParams, PlanOpts};
use nav_rs::sim::{RangeSensor, SimParams, Slip};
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
    assert_eq!(
        serde_json::from_str::<CurveParams>("{}").unwrap(),
        CurveParams::default()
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
        nearest: (1.0, 2.0),
    };
    let v: serde_json::Value = serde_json::to_value(f).unwrap();
    assert_eq!(v["cells"], 7);
    assert_eq!(v["goal"]["x_m"], 0.5);
}

fn round_trip<T>(v: T)
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let json = serde_json::to_string(&v).unwrap();
    assert_eq!(serde_json::from_str::<T>(&json).unwrap(), v, "{json}");
}

fn refuses_unknown<T: serde::de::DeserializeOwned + std::fmt::Debug>() {
    let err = serde_json::from_str::<T>(r#"{"no_such_key": 1}"#).unwrap_err();
    assert!(err.to_string().contains("no_such_key"), "{err}");
}

#[test]
fn the_agentic_parameter_types_round_trip_and_refuse_unknown_keys() {
    round_trip(NavigatorParams {
        on_block: OnBlock::Ask,
        block_timeout_s: 7.5,
        ..NavigatorParams::default()
    });
    round_trip(GoalCheck {
        max_goal_m: Some(12.0),
        ..GoalCheck::default()
    });
    round_trip(MissionParams {
        on_failure: OnFailure::Skip,
        retries: 2,
        ..MissionParams::default()
    });
    round_trip(MapperParams {
        rolling: true,
        ..MapperParams::default()
    });
    round_trip(LocalizeParams {
        agree_n: 4,
        ..LocalizeParams::default()
    });
    round_trip(RangeSensor {
        rays: 360,
        ..RangeSensor::default()
    });
    round_trip(Slip {
        w_gain: 0.1,
        ..Slip::default()
    });
    round_trip(SearchWindow::default());
    round_trip(ExplorerParams {
        max_m: 12.0,
        ..ExplorerParams::default()
    });
    round_trip(Frontiers {
        min_cells: 3,
        ..Frontiers::default()
    });
    round_trip(Cone {
        ahead_m: 0.2,
        near_m: 0.4,
        far_m: 1.8,
        half_angle_rad: 0.7,
    });
    round_trip(ControllerSpec::Curves {
        follow: FollowParams::default(),
        curve: CurveFollowParams {
            track_m: Some(0.5),
            room: None,
            ..CurveFollowParams::default()
        },
    });
    refuses_unknown::<CurveFollowParams>();
    refuses_unknown::<RoomSpeed>();
    refuses_unknown::<NavigatorParams>();
    refuses_unknown::<GoalCheck>();
    refuses_unknown::<MissionParams>();
    refuses_unknown::<MapperParams>();
    refuses_unknown::<LocalizeParams>();
    refuses_unknown::<RangeSensor>();
    refuses_unknown::<Slip>();
    refuses_unknown::<SearchWindow>();
    refuses_unknown::<ExplorerParams>();
    refuses_unknown::<Frontiers>();
    refuses_unknown::<Cone>();
    assert_eq!(serde_json::to_string(&OnBlock::Ask).unwrap(), r#""ask""#);
}

/// A hull is written as the corners it is made of, and one that is none is refused.
#[test]
fn a_hull_goes_out_as_its_corners() {
    for left in [
        &[(0.22, 0.12), (0.06, 0.28), (-0.3, 0.28), (-0.5, 0.13)][..],
        &[(0.2, 0.2), (0.0, 0.31), (-0.41, 0.17)],
        &[(0.2, 0.2), (-0.4, 0.2)],
    ] {
        let params = GuardParams {
            footprint: Footprint::Hull(Hull::new(left).unwrap()),
            ..GuardParams::default()
        };
        let json = serde_json::to_value(params).unwrap();
        let want = serde_json::json!({"Hull": {"left_m": left}});
        assert_eq!(json["footprint"], want);
        round_trip(params);
    }
    for bad in [
        r#"{"Hull": {"left_m": [[-0.4, 0.2], [0.2, 0.2]]}}"#,
        r#"{"Hull": {"left_m": [[0.2, 0.2], [-0.4, 0.2]], "y_max_m": 0.2}}"#,
    ] {
        assert!(serde_json::from_str::<Footprint>(bad).is_err(), "{bad}");
    }
}

#[test]
fn places_go_out_as_a_list_and_are_checked_coming_back() {
    let places = Places::new(vec![
        Place {
            name: "dock".into(),
            x_m: 0.0,
            y_m: 0.0,
            yaw_deg: 0.0,
        },
        Place {
            name: "desk".into(),
            x_m: 1.5,
            y_m: -2.0,
            yaw_deg: 90.0,
        },
    ])
    .unwrap();
    round_trip(places.clone());
    let json = serde_json::to_value(&places).unwrap();
    assert_eq!(json[1]["name"], "desk");
    let twice = r#"[{"name": "dock", "x_m": 0, "y_m": 0, "yaw_deg": 0},
                    {"name": "Dock", "x_m": 1, "y_m": 0, "yaw_deg": 0}]"#;
    assert!(serde_json::from_str::<Places>(twice).is_err());
    let extra = r#"[{"name": "dock", "x_m": 0, "y_m": 0, "yaw_deg": 0, "floor": 2}]"#;
    assert!(serde_json::from_str::<Places>(extra).is_err());
}

#[test]
fn sim_params_without_the_new_fields_still_load() {
    let mut v = serde_json::to_value(SimParams::default()).unwrap();
    let o = v.as_object_mut().unwrap();
    for key in ["navigator", "sensor", "slip"] {
        assert!(o.remove(key).is_some(), "{key}");
    }
    let back: SimParams = serde_json::from_value(v).unwrap();
    assert_eq!(back, SimParams::default());
}
