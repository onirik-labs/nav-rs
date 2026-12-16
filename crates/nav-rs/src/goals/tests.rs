use super::*;
use crate::cells::GRID_UNKNOWN;
use crate::costmap::Circle;
use crate::sim::room;
use crate::state::{AbortReason, NavState};

const FP: Footprint = Footprint::Circle { radius_m: 0.3 };

fn at(x: f64, y: f64) -> Pose2 {
    Pose2 {
        x_m: x,
        y_m: y,
        theta_rad: 0.0,
    }
}

/// An 8 m room with a box at x 1..1.4, y -0.2..0.2, and a strip nobody has seen at y > 3.
fn world() -> Grid<i8> {
    let mut g = room(8.0, 0.05, &[(1.0, -0.2, 1.4, 0.2)]);
    for iy in 0..g.height {
        for ix in 0..g.width {
            if g.center(ix, iy).1 > 3.0 {
                g.data[iy * g.width + ix] = GRID_UNKNOWN;
            }
        }
    }
    g
}

fn evidence<'a>(
    map: &'a Grid<i8>,
    keepouts: &'a [Circle],
    zones: Option<&'a ZoneLayer>,
) -> Evidence<'a> {
    Evidence {
        pose: Some(at(-2.0, 0.0)),
        pose_age_s: 0.0,
        map: Some(map),
        map_age_s: 0.0,
        keepouts,
        zones,
        footprint: &FP,
    }
}

fn reason(r: Result<(), GoalRefusal>) -> RefusalReason {
    r.expect_err("refused").reason
}

#[test]
fn each_reason_is_reached_in_the_order_of_the_checks() {
    let map = world();
    let disc = [Circle {
        x: -1.0,
        y: 2.0,
        r: 0.4,
    }];
    let zone = ZoneLayer::new(
        vec![vec![[2.0, -2.5], [3.0, -2.5], [3.0, -1.5], [2.0, -1.5]]],
        0.1,
        1,
    )
    .unwrap();
    let ev = evidence(&map, &disc, Some(&zone));
    let p = GoalCheck::default();
    let check = |goal: Pose2, ev: &Evidence, p: &GoalCheck| reason(check_goal(goal, ev, p));
    assert_eq!(check(at(f64::NAN, 0.0), &ev, &p), RefusalReason::NotFinite);
    let no_pose = Evidence { pose: None, ..ev };
    assert_eq!(check(at(0.0, 0.0), &no_pose, &p), RefusalReason::NoPose);
    let old_pose = Evidence {
        pose_age_s: 3.0,
        ..ev
    };
    assert_eq!(check(at(0.0, 0.0), &old_pose, &p), RefusalReason::StalePose);
    let no_map = Evidence { map: None, ..ev };
    assert_eq!(check(at(0.0, 0.0), &no_map, &p), RefusalReason::NoMap);
    let old_map = Evidence {
        map_age_s: 2.5,
        ..ev
    };
    assert_eq!(check(at(0.0, 0.0), &old_map, &p), RefusalReason::StaleMap);
    // Off the map and too far: the earlier check speaks.
    let near = GoalCheck {
        max_goal_m: Some(2.0),
        ..p
    };
    assert_eq!(check(at(9.0, 0.0), &ev, &near), RefusalReason::OffMap);
    assert_eq!(
        check(at(1.0, 2.0), &ev, &near),
        RefusalReason::TooFar {
            distance_m: 3.0f64.hypot(2.0)
        }
    );
    assert_eq!(check(at(-1.0, 2.1), &ev, &p), RefusalReason::InKeepout);
    assert_eq!(
        check(at(2.5, -2.0), &ev, &p),
        RefusalReason::InZone { zone: 0 }
    );
    assert!(matches!(
        check(at(0.8, 0.0), &ev, &p),
        RefusalReason::Occupied { at } if (at.0 - 1.025).abs() < 1e-9
    ));
    assert_eq!(check(at(0.0, 2.9), &ev, &p), RefusalReason::Unknown);
    assert_eq!(check_goal(at(0.0, 1.0), &ev, &p), Ok(()));
}

#[test]
fn a_refusal_points_at_the_nearest_free_spot_within_reach() {
    let map = world();
    let ev = evidence(&map, &[], None);
    let p = GoalCheck::default();
    let r = check_goal(at(1.2, 0.0), &ev, &p).unwrap_err();
    assert!(matches!(r.reason, RefusalReason::Occupied { .. }));
    let (x, y) = r.nearest_free.expect("a spot beside the box");
    assert!(known_free(&map, x, y, FP.circumscribed_m()));
    assert!((x - 1.2).hypot(y) <= 1.5);
    let r = check_goal(at(0.0, 2.9), &ev, &p).unwrap_err();
    assert_eq!(r.reason, RefusalReason::Unknown);
    assert!(r.nearest_free.is_some());
    // Out of reach: no hint.
    let short = GoalCheck {
        hint_reach_m: 0.1,
        ..p
    };
    let r = check_goal(at(1.2, 0.0), &ev, &short).unwrap_err();
    assert_eq!(r.nearest_free, None);
    // The hint is off a keep-out disc too.
    let disc = [Circle {
        x: 0.0,
        y: 0.0,
        r: 0.5,
    }];
    let ev = evidence(&map, &disc, None);
    let r = check_goal(at(0.0, 0.0), &ev, &p).unwrap_err();
    assert_eq!(r.reason, RefusalReason::InKeepout);
    let (x, y) = r.nearest_free.unwrap();
    assert!(!disc[0].contains(x, y));
    // A reach far past the grid looks at the grid's cells only: the same hint, found at once
    // (unbounded, this reach looped over some 1e25 cells).
    let ev = evidence(&map, &[], None);
    let wide = GoalCheck {
        hint_reach_m: 1e12,
        ..p
    };
    let near = check_goal(at(1.2, 0.0), &ev, &p).unwrap_err().nearest_free;
    let far = check_goal(at(1.2, 0.0), &ev, &wide)
        .unwrap_err()
        .nearest_free;
    assert_eq!(far, near);
}

#[test]
fn a_bound_or_an_age_that_is_not_a_number_refuses() {
    // `check_goal` does not validate its parameters: each comparison still fails closed.
    let map = world();
    let ev = evidence(&map, &[], None);
    let goal = at(0.0, 1.0);
    assert_eq!(check_goal(goal, &ev, &GoalCheck::default()), Ok(()));
    let nan_age = GoalCheck {
        max_age_s: f64::NAN,
        ..GoalCheck::default()
    };
    assert_eq!(
        reason(check_goal(goal, &ev, &nan_age)),
        RefusalReason::StalePose
    );
    let nan_map_age = Evidence {
        map_age_s: f64::NAN,
        ..ev
    };
    let p = GoalCheck::default();
    assert_eq!(
        reason(check_goal(goal, &nan_map_age, &p)),
        RefusalReason::StaleMap
    );
    let nan_reach = GoalCheck {
        max_goal_m: Some(f64::NAN),
        ..GoalCheck::default()
    };
    assert!(matches!(
        reason(check_goal(goal, &ev, &nan_reach)),
        RefusalReason::TooFar { .. }
    ));
}

#[test]
fn a_refusal_says_why_and_where_to_go_instead() {
    let r = GoalRefusal {
        reason: RefusalReason::Unknown,
        nearest_free: Some((1.0, -2.5)),
    };
    let s = r.to_string();
    assert!(s.contains("seen"), "{s}");
    assert!(s.contains("nearest free spot (1.00, -2.50)"), "{s}");
    let r = GoalRefusal {
        reason: RefusalReason::TooFar { distance_m: 4.0 },
        nearest_free: None,
    };
    assert!(r.to_string().contains("too far"));
    assert!(!r.to_string().contains("nearest"));
    assert_eq!(RefusalReason::InZone { zone: 1 }.name(), "in_zone");
}

#[test]
fn every_planner_refusal_is_wrapped() {
    let map = world();
    let ev = evidence(&map, &[], None);
    let p = GoalCheck::default();
    let mut names = Vec::new();
    for e in (0..=255).filter_map(PlanError::from_code) {
        let r = refuse_plan(e, at(1.2, 0.0), &ev, &p);
        assert_eq!(r.reason, RefusalReason::Plan(e));
        assert!(r.reason.name().starts_with("plan_"));
        assert_eq!(
            r.nearest_free.is_some(),
            e == PlanError::GoalInLethal,
            "{e:?}"
        );
        names.push(r.reason.name());
    }
    assert_eq!(names.len(), 9);
    assert!(names.contains(&"plan_no_path".to_string()));
    names.sort();
    names.dedup();
    assert_eq!(names.len(), 9, "one name each");
    let no_map = Evidence { map: None, ..ev };
    let r = refuse_plan(PlanError::GoalInLethal, at(1.2, 0.0), &no_map, &p);
    assert_eq!(r.nearest_free, None);
}

fn place(name: &str, x: f64) -> Place {
    Place {
        name: name.into(),
        x_m: x,
        y_m: 0.0,
        yaw_deg: 90.0,
    }
}

#[test]
fn places_refuse_blank_duplicate_and_not_finite_names() {
    assert_eq!(
        Places::new(vec![place("dock", 0.0), place("  ", 1.0)]),
        Err(PlaceError::BlankName { index: 1 })
    );
    assert_eq!(
        Places::new(vec![place("dock", 0.0), place(" DOCK ", 1.0)]),
        Err(PlaceError::Duplicate {
            name: "DOCK".into()
        })
    );
    assert_eq!(
        Places::new(vec![place("desk", f64::NAN)]),
        Err(PlaceError::NotFinite {
            name: "desk".into()
        })
    );
    assert!(PlaceError::BlankName { index: 2 }.to_string().contains('2'));
}

#[test]
fn places_are_found_ignoring_case_and_spaces_and_set_replaces() {
    let mut ps = Places::new(vec![place(" dock ", 0.0), place("desk", 1.0)]).unwrap();
    assert_eq!(ps.names(), ["dock", "desk"]);
    assert_eq!(ps.find("  Dock").unwrap().x_m, 0.0);
    assert!(ps.find("shelf").is_none());
    ps.set(place("DESK", 5.0)).unwrap();
    assert_eq!(ps.len(), 2);
    assert_eq!(ps.find("desk").unwrap().x_m, 5.0);
    ps.set(place("shelf", 2.0)).unwrap();
    assert_eq!(ps.names(), ["dock", "DESK", "shelf"]);
    assert!(ps.set(place(" ", 1.0)).is_err());
    assert!(ps.remove("Shelf "));
    assert!(!ps.remove("shelf"));
    assert_eq!(ps.len(), 2);
    let p = ps.find("dock").unwrap().pose();
    assert!((p.theta_rad - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    let back = Place::at("sofa", p);
    assert!((back.yaw_deg - 90.0).abs() < 1e-9);
    assert!(Places::default().is_empty());
}

fn legs(n: usize, dwell_s: f64) -> Vec<Leg> {
    (0..n)
        .map(|i| Leg {
            label: format!("leg {i}"),
            goal: at(i as f64, 0.0),
            dwell_s,
        })
        .collect()
}

const S: u64 = 1_000_000_000;

#[test]
fn two_legs_with_a_dwell_end_done() {
    let mut m = Mission::new(legs(2, 1.0), MissionParams::default()).unwrap();
    let t0 = 5 * S;
    assert_eq!(m.start(t0), MissionCmd::Goto(at(0.0, 0.0)));
    assert_eq!(m.tick(NavState::Following, t0 + S), MissionCmd::None);
    assert_eq!(m.tick(NavState::Succeeded, t0 + 2 * S), MissionCmd::None);
    assert_eq!(m.phase(), MissionPhase::Dwelling { leg: 0 });
    assert_eq!(
        m.tick(NavState::Succeeded, t0 + 2 * S + S / 2),
        MissionCmd::None
    );
    assert_eq!(
        m.tick(NavState::Succeeded, t0 + 3 * S),
        MissionCmd::Goto(at(1.0, 0.0))
    );
    assert_eq!(m.tick(NavState::Planning, t0 + 4 * S), MissionCmd::None);
    assert_eq!(m.tick(NavState::Succeeded, t0 + 5 * S), MissionCmd::None);
    assert_eq!(m.tick(NavState::Succeeded, t0 + 6 * S), MissionCmd::None);
    assert_eq!(m.phase(), MissionPhase::Done);
    let ends: Vec<_> = m.records().iter().map(|r| r.end).collect();
    assert_eq!(ends, [LegEnd::Reached, LegEnd::Reached]);
    assert_eq!(m.tick(NavState::Succeeded, t0 + 9 * S), MissionCmd::None);
}

#[test]
fn an_abort_is_tried_again_then_stops_or_skips() {
    let aborted = NavState::Aborted(AbortReason::NoPath);
    for on_failure in [OnFailure::Stop, OnFailure::Skip] {
        let p = MissionParams {
            on_failure,
            ..MissionParams::default()
        };
        let mut m = Mission::new(legs(2, 0.0), p).unwrap();
        m.start(0);
        assert_eq!(m.tick(NavState::Following, S), MissionCmd::None);
        assert_eq!(
            m.tick(aborted, 2 * S),
            MissionCmd::Goto(at(0.0, 0.0)),
            "retry"
        );
        assert_eq!(m.tick(NavState::Planning, 3 * S), MissionCmd::None);
        let cmd = m.tick(aborted, 4 * S);
        assert_eq!(
            m.records(),
            [LegRecord {
                leg: 0,
                tries: 2,
                end: LegEnd::Aborted(AbortReason::NoPath)
            }]
        );
        match on_failure {
            OnFailure::Stop => {
                assert_eq!(cmd, MissionCmd::None);
                assert_eq!(m.phase(), MissionPhase::Failed { leg: 0 });
            }
            _ => {
                assert_eq!(cmd, MissionCmd::Goto(at(1.0, 0.0)));
                assert_eq!(m.phase(), MissionPhase::Driving { leg: 1 });
            }
        }
    }
}

#[test]
fn a_leg_given_up_is_not_tried_again() {
    // An operator or an agent answered a blocked report with GiveUp: driving back to the goal
    // just judged unreachable would undo that decision.
    let given_up = NavState::Aborted(AbortReason::GivenUp);
    for on_failure in [OnFailure::Stop, OnFailure::Skip] {
        let p = MissionParams {
            on_failure,
            ..MissionParams::default()
        };
        let mut m = Mission::new(legs(2, 0.0), p).unwrap();
        m.start(0);
        assert_eq!(m.tick(NavState::Following, S), MissionCmd::None);
        let cmd = m.tick(given_up, 2 * S);
        assert_eq!(
            m.records(),
            [LegRecord {
                leg: 0,
                tries: 1,
                end: LegEnd::Aborted(AbortReason::GivenUp)
            }]
        );
        match on_failure {
            OnFailure::Stop => {
                assert_eq!(cmd, MissionCmd::None);
                assert_eq!(m.phase(), MissionPhase::Failed { leg: 0 });
            }
            _ => {
                assert_eq!(cmd, MissionCmd::Goto(at(1.0, 0.0)));
                assert_eq!(m.phase(), MissionPhase::Driving { leg: 1 });
            }
        }
    }
}

#[test]
fn a_retry_refused_at_once_ends_the_leg_on_the_next_tick() {
    // The host's set_goal fails at once: the state it reports does not change after the Goto.
    let aborted = NavState::Aborted(AbortReason::NoPath);
    let mut m = Mission::new(legs(1, 0.0), MissionParams::default()).unwrap();
    m.start(0);
    assert_eq!(
        m.tick(aborted, S),
        MissionCmd::Goto(at(0.0, 0.0)),
        "the retry"
    );
    assert_eq!(
        m.tick(aborted, 2 * S),
        MissionCmd::None,
        "the retry not applied yet"
    );
    assert_eq!(m.tick(aborted, 3 * S), MissionCmd::None);
    assert_eq!(m.phase(), MissionPhase::Failed { leg: 0 });
    assert_eq!(
        m.records(),
        [LegRecord {
            leg: 0,
            tries: 2,
            end: LegEnd::Aborted(AbortReason::NoPath)
        }]
    );
}

#[test]
fn a_leg_past_its_timeout_is_canceled_then_counted_timed_out() {
    let p = MissionParams {
        leg_timeout_s: 10.0,
        retries: 0,
        ..MissionParams::default()
    };
    let mut m = Mission::new(legs(1, 0.0), p).unwrap();
    m.start(0);
    // Paused time does not count.
    assert_eq!(m.tick(NavState::Following, 5 * S), MissionCmd::None);
    assert_eq!(m.tick(NavState::PausedTeleop, 6 * S), MissionCmd::None);
    assert_eq!(m.tick(NavState::PausedTeleop, 30 * S), MissionCmd::None);
    assert_eq!(m.tick(NavState::Following, 31 * S), MissionCmd::None);
    assert_eq!(
        m.tick(NavState::Blocked, 34 * S),
        MissionCmd::None,
        "9 s driven"
    );
    assert_eq!(m.tick(NavState::Following, 35 * S), MissionCmd::Cancel);
    assert_eq!(m.tick(NavState::Following, 35 * S + 1), MissionCmd::None);
    assert_eq!(m.tick(NavState::Canceled, 36 * S), MissionCmd::None);
    assert_eq!(m.phase(), MissionPhase::Failed { leg: 0 });
    assert_eq!(m.records()[0].end, LegEnd::TimedOut);
}

#[test]
fn an_outside_cancel_ends_the_mission() {
    let mut m = Mission::new(legs(2, 0.0), MissionParams::default()).unwrap();
    m.start(0);
    assert_eq!(m.tick(NavState::Following, S), MissionCmd::None);
    assert_eq!(m.tick(NavState::Canceled, 2 * S), MissionCmd::None);
    assert_eq!(m.phase(), MissionPhase::Canceled);
    assert_eq!(m.records()[0].end, LegEnd::Canceled);
    assert_eq!(m.tick(NavState::Following, 3 * S), MissionCmd::None);
    // Canceled by the caller while driving: the host is told to cancel the goal.
    let mut m = Mission::new(legs(2, 0.0), MissionParams::default()).unwrap();
    m.start(0);
    assert_eq!(m.cancel(), MissionCmd::Cancel);
    assert_eq!(m.phase(), MissionPhase::Canceled);
    assert_eq!(m.cancel(), MissionCmd::None);
}

#[test]
fn a_mission_refuses_what_it_cannot_run() {
    assert!(Mission::new(vec![], MissionParams::default()).is_err());
    let mut bad = legs(1, 0.0);
    bad[0].goal.x_m = f64::INFINITY;
    assert!(Mission::new(bad, MissionParams::default()).is_err());
    assert!(Mission::new(legs(1, -1.0), MissionParams::default()).is_err());
    let p = MissionParams {
        leg_timeout_s: 0.0,
        ..MissionParams::default()
    };
    assert!(Mission::new(legs(1, 0.0), p).is_err());
}

#[test]
fn seeded_state_sequences_keep_the_mission_sane() {
    let states = [
        NavState::Idle,
        NavState::Planning,
        NavState::Following,
        NavState::Succeeded,
        NavState::Aborted(AbortReason::NoPath),
        NavState::Aborted(AbortReason::Blocked),
        NavState::Canceled,
        NavState::PausedTeleop,
        NavState::Blocked,
    ];
    let mut x = 0x005e_ed0f_0300_u64;
    let mut draw = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    for case in 0..300 {
        let n = 1 + draw(4) as usize;
        let p = MissionParams {
            leg_timeout_s: 5.0,
            retries: draw(3) as u32,
            on_failure: if draw(2) == 0 {
                OnFailure::Stop
            } else {
                OnFailure::Skip
            },
        };
        let mut m = Mission::new(legs(n, draw(2) as f64), p).unwrap();
        let mut now = 0;
        let mut last = (m.start(now), None::<NavState>);
        let mut terminal_seen = false;
        for step in 0..200 {
            now += draw(2 * S);
            // Mostly the state stays; sometimes it moves.
            let state = match last.1 {
                Some(s) if draw(3) != 0 => s,
                _ => states[draw(states.len() as u64) as usize],
            };
            let cmd = m.tick(state, now);
            if matches!(last.0, MissionCmd::Goto(_)) && last.1 == Some(state) {
                assert!(
                    !matches!(cmd, MissionCmd::Goto(_)),
                    "case {case} step {step}: Goto twice on {state:?}"
                );
            }
            assert!(m.records().len() <= n * (p.retries as usize + 1));
            let terminal = matches!(
                m.phase(),
                MissionPhase::Done | MissionPhase::Failed { .. } | MissionPhase::Canceled
            );
            if terminal_seen {
                assert!(terminal, "case {case}: left a terminal phase");
                assert_eq!(cmd, MissionCmd::None);
            }
            terminal_seen |= terminal;
            last = (cmd, Some(state));
        }
    }
}
