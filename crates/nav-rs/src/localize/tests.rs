use super::*;
use crate::sim::{Noise, RangeSensor, Rect, room};

fn deg(d: f64) -> f64 {
    d.to_radians()
}

fn pose(x: f64, y: f64, th_deg: f64) -> Pose2 {
    Pose2 {
        x_m: x,
        y_m: y,
        theta_rad: deg(th_deg),
    }
}

/// A `side` m room with its outer walls, 0.1 m thick, and `inner` rects.
fn walled(side: f64, inner: &[Rect]) -> Grid<i8> {
    let h = side / 2.0;
    let mut rects = vec![
        (-h, -h, h, -h + 0.1),
        (-h, h - 0.1, h, h),
        (-h, -h, -h + 0.1, h),
        (h - 0.1, -h, h, h),
    ];
    rects.extend_from_slice(inner);
    room(side, 0.05, &rects)
}

/// An L-shaped room: an 8 m room with a block filling one quarter.
fn l_room() -> Grid<i8> {
    walled(8.0, &[(0.5, 0.5, 4.0, 4.0)])
}

/// The base's true map pose, the odometry's origin in the map, and a scan from it in the base
/// frame.
fn seen(world: &Grid<i8>, truth: Pose2, seed: u64) -> Vec<[f64; 2]> {
    RangeSensor::default()
        .scan(world, truth, &mut Noise::new(seed))
        .points()
}

/// `map <- odom` for an odometry whose origin sits at (1, -0.5, 10 deg) in the map.
fn true_correction() -> Pose2 {
    pose(1.0, -0.5, 10.0)
}

/// Locate from a prior that places the base at `truth` moved by `off`.
fn locate_off(
    reference: &Reference,
    world: &Grid<i8>,
    truth: Pose2,
    off: Pose2,
    window: SearchWindow,
) -> (Result<Match, MatchRefused>, Pose2) {
    let p = LocalizeParams::default();
    let c = true_correction();
    let base_odom = c.inverse().compose(truth);
    let points: Vec<[f64; 2]> = seen(world, truth, 7)
        .iter()
        .map(|q| {
            let (x, y) = base_odom.apply(q[0], q[1]);
            [x, y]
        })
        .collect();
    let r0 = Pose2 {
        x_m: truth.x_m + off.x_m,
        y_m: truth.y_m + off.y_m,
        theta_rad: truth.theta_rad + off.theta_rad,
    };
    let prior = r0.compose(base_odom.inverse());
    (reference.locate(&points, prior, base_odom, window, &p), r0)
}

#[test]
fn a_prior_off_in_an_l_shaped_room_is_recovered() {
    let world = l_room();
    let reference = Reference::new(&world, &LocalizeParams::default()).unwrap();
    for truth in [
        pose(-1.5, -1.0, 30.0),
        pose(1.5, -2.0, -100.0),
        pose(-2.0, 2.0, 170.0),
    ] {
        let (m, _) = locate_off(
            &reference,
            &world,
            truth,
            pose(0.3, 0.2, 4.0),
            SearchWindow::default(),
        );
        let m = m.unwrap_or_else(|e| panic!("{truth:?}: {e}"));
        let d = (m.pose.x_m - truth.x_m).hypot(m.pose.y_m - truth.y_m);
        let a = wrap(m.pose.theta_rad - truth.theta_rad).abs();
        assert!(d <= 0.07 && a <= deg(1.0), "{truth:?}: {m:?}");
        let c = true_correction();
        let dc = (m.correction.x_m - c.x_m).hypot(m.correction.y_m - c.y_m);
        assert!(dc < 0.2, "the correction {:?}", m.correction);
        assert!(m.score > 0.5 && m.ratio >= 1.03 && m.points <= 300);
    }
}

#[test]
fn a_corridor_is_one_direction() {
    let world = room(
        16.0,
        0.05,
        &[(-7.0, -0.7, 7.0, -0.6), (-7.0, 0.6, 7.0, 0.7)],
    );
    let reference = Reference::new(&world, &LocalizeParams::default()).unwrap();
    let (m, _) = locate_off(
        &reference,
        &world,
        pose(0.0, 0.0, 0.0),
        pose(0.1, 0.0, 0.0),
        SearchWindow::default(),
    );
    assert_eq!(m, Err(MatchRefused::OneDirection));
}

#[test]
fn too_few_points_and_no_overlap() {
    let p = LocalizeParams::default();
    let world = l_room();
    let reference = Reference::new(&world, &p).unwrap();
    let few = RangeSensor {
        rays: 40,
        ..RangeSensor::default()
    }
    .scan(&world, pose(-1.0, -1.0, 0.0), &mut Noise::new(1))
    .points();
    assert_eq!(
        reference.locate(
            &few,
            Pose2::IDENTITY,
            Pose2::IDENTITY,
            SearchWindow::default(),
            &p
        ),
        Err(MatchRefused::TooFewPoints)
    );
    // A scan of a 4 m room placed in the middle of a 16 m one: no wall within reach.
    let small = walled(4.0, &[(0.5, 0.5, 2.0, 2.0)]);
    let points = seen(&small, pose(-0.5, -0.5, 0.0), 3);
    let big = walled(16.0, &[]);
    let reference = Reference::new(&big, &p).unwrap();
    assert_eq!(
        reference.locate(
            &points,
            Pose2::IDENTITY,
            Pose2::IDENTITY,
            SearchWindow::default(),
            &p
        ),
        Err(MatchRefused::NoOverlap)
    );
    // A window with no extent.
    let points = seen(&world, pose(-1.0, -1.0, 0.0), 3);
    let reference = Reference::new(&world, &p).unwrap();
    let flat = SearchWindow {
        xy_m: 0.0,
        yaw_rad: 0.1,
    };
    assert_eq!(
        reference.locate(&points, Pose2::IDENTITY, pose(-1.0, -1.0, 0.0), flat, &p),
        Err(MatchRefused::NoOverlap)
    );
}

#[test]
fn a_prior_off_by_more_than_the_window_never_matches_beyond_it() {
    let world = l_room();
    let reference = Reference::new(&world, &LocalizeParams::default()).unwrap();
    let window = SearchWindow::default();
    let truth = pose(-1.5, -1.0, 30.0);
    let mut edge = 0;
    for off in [
        pose(1.0, 0.0, 0.0),
        pose(0.0, -1.2, 0.0),
        pose(0.9, 0.9, 0.0),
        pose(0.0, 0.0, 12.0),
        pose(0.3, 0.0, -15.0),
    ] {
        let (m, r0) = locate_off(&reference, &world, truth, off, window);
        match m {
            Err(MatchRefused::WindowEdge) => edge += 1,
            Err(MatchRefused::NoOverlap) => {}
            Ok(m) => {
                let far = (m.pose.x_m - r0.x_m).abs().max((m.pose.y_m - r0.y_m).abs());
                assert!(far <= window.xy_m + 1e-9, "{off:?}: {m:?}");
                assert!(wrap(m.pose.theta_rad - r0.theta_rad).abs() <= window.yaw_rad + 1e-9);
                panic!("{off:?}: matched {m:?} with the truth outside the window");
            }
            Err(e) => panic!("{off:?}: {e:?}"),
        }
    }
    assert!(edge > 0, "the window edge is reached");
}

#[test]
fn a_field_of_posts_at_a_repeating_spacing_is_ambiguous() {
    // 0.1 m posts every 0.5 m: a shift by one spacing scores as well.
    let posts = |x: f64, y: f64| {
        let fx = (x + 10.0).rem_euclid(0.5);
        let fy = (y + 10.0).rem_euclid(0.5);
        fx < 0.1 && fy < 0.1 && x.abs() < 4.5 && y.abs() < 4.5
    };
    let world = crate::sim::room_where(10.0, 0.05, posts);
    let p = LocalizeParams::default();
    let reference = Reference::new(&world, &p).unwrap();
    let truth = pose(0.27, 0.23, 20.0);
    let (m, _) = locate_off(
        &reference,
        &world,
        truth,
        pose(0.1, 0.05, 1.0),
        SearchWindow::default(),
    );
    // Ambiguous is what this field reaches; Plateau is covered at the gate's level only
    // (`the_gate_refuses_in_its_order`).
    assert_eq!(m, Err(MatchRefused::Ambiguous));
}

fn searched(best: f64, off: (f64, f64, f64), ratio: f64, plateau_m: f64) -> Searched {
    Searched {
        best,
        pose: Pose2::IDENTITY,
        points: 100,
        off,
        ratio,
        plateau_m,
    }
}

#[test]
fn the_gate_refuses_in_its_order() {
    let p = LocalizeParams::default();
    let w = SearchWindow::default();
    let ok = searched(80.0, (0.1, -0.2, 0.01), 1.2, 0.05);
    assert_eq!(ok.gate(w, &p), Ok(()));
    let all_bad = searched(20.0, (0.7, 0.0, 0.0), 1.0, 0.5);
    assert_eq!(all_bad.gate(w, &p), Err(MatchRefused::NoOverlap));
    let edge = searched(80.0, (0.0, 0.66, 0.0), 1.0, 0.5);
    assert_eq!(edge.gate(w, &p), Err(MatchRefused::WindowEdge));
    let turned = searched(80.0, (0.0, 0.0, deg(6.6)), 1.2, 0.0);
    assert_eq!(turned.gate(w, &p), Err(MatchRefused::WindowEdge));
    // On the margin, from lattice steps, is inside.
    let on = searched(80.0, (0.65, -0.65, deg(6.5)), 1.2, 0.0);
    assert_eq!(on.gate(w, &p), Ok(()));
    let ambiguous = searched(80.0, (0.0, 0.0, 0.0), 1.02, 0.5);
    assert_eq!(ambiguous.gate(w, &p), Err(MatchRefused::Ambiguous));
    let plateau = searched(80.0, (0.0, 0.0, 0.0), 1.5, 0.16);
    assert_eq!(plateau.gate(w, &p), Err(MatchRefused::Plateau));
    let names: Vec<_> = MatchRefused::ALL.iter().map(|r| r.name()).collect();
    assert_eq!(
        names,
        [
            "too_few_points",
            "one_direction",
            "no_overlap",
            "window_edge",
            "ambiguous",
            "plateau"
        ]
    );
    for (i, r) in MatchRefused::ALL.iter().enumerate() {
        assert_eq!(r.index(), i);
        assert!(!r.to_string().is_empty());
    }
}

#[test]
fn a_reference_refuses_what_is_not_a_map() {
    let p = LocalizeParams::default();
    let empty = Grid::new(0.0, 0.0, 0.05, 0, 0, 0i8);
    assert_eq!(Reference::new(&empty, &p).err(), Some(MapRefused::Empty));
    let nothing = room(4.0, 0.05, &[]);
    assert_eq!(Reference::new(&nothing, &p).err(), Some(MapRefused::Empty));
    let speck = room(4.0, 0.05, &[(0.0, 0.0, 0.2, 0.2)]);
    assert!(matches!(
        Reference::new(&speck, &p),
        Err(MapRefused::TooFewOccupied { occupied }) if occupied < 200
    ));
    // Walls seen from one spot: little free floor.
    let mut seen_once = walled(4.0, &[]);
    for (i, c) in seen_once.data.iter_mut().enumerate() {
        if *c < 0 && i % 10 != 0 {
            *c = GRID_UNKNOWN;
        }
    }
    assert!(matches!(
        Reference::new(&seen_once, &p),
        Err(MapRefused::TooLittleFree { .. })
    ));
    assert!(
        MapRefused::TooLittleFree { free: 3 }
            .to_string()
            .contains('3')
    );
    let r = Reference::new(&l_room(), &p).unwrap();
    assert!(r.covers(3.9, -3.9, 0.0) && r.covers(4.1, 0.0, 0.2));
    assert!(!r.covers(4.5, 0.0, 0.2) && !r.covers(f64::NAN, 0.0, 1.0));
}

#[test]
fn only_wall_faces_are_scored() {
    // A wall 0.5 m thick: its inner cells are far from a face.
    let world = walled(6.0, &[(-0.25, -2.0, 0.25, 2.0)]);
    let r = Reference::new(&world, &LocalizeParams::default()).unwrap();
    let at = |x: f64, y: f64| r.cell(x, y).unwrap();
    assert!(r.face[at(-0.24, 0.0)] && r.face[at(0.24, 0.0)]);
    assert!(!r.face[at(0.0, 0.0)]);
    assert!(r.dist_m[at(0.0, 0.0)] > 0.15);
    // The outer wall's back borders nothing observed beyond the grid: its outer cells are not
    // faces.
    assert!(!r.face[at(-2.99, 0.0)]);
}

fn a_match(at: Pose2, correction: Pose2) -> Match {
    Match {
        correction,
        pose: at,
        points: 100,
        score: 0.9,
        ratio: 2.0,
        plateau_m: 0.0,
    }
}

#[test]
fn the_consensus_adopts_only_across_motion() {
    let p = LocalizeParams::default();
    let c = pose(0.5, 0.0, 5.0);
    // At rest: three agreeing matches keep building.
    let mut k = Consensus::default();
    let odom = pose(1.0, 1.0, 0.0);
    for seq in 1..=5u64 {
        let a = k.offer(&a_match(c.compose(odom), c), odom, seq, &p);
        assert_eq!(
            a,
            Agreement::Building {
                count: seq as usize
            }
        );
    }
    // With motion: adopted on the third.
    let mut k = Consensus::default();
    let mut last = Agreement::Disagree;
    for (seq, x) in [(1u64, 0.0), (3, 0.2), (5, 0.4)] {
        let odom = pose(x, 0.0, 0.0);
        last = k.offer(&a_match(c.compose(odom), c), odom, seq, &p);
    }
    assert_eq!(last, Agreement::Adopt(c));
    assert_eq!(k.count(), 0);
    // A match placed elsewhere restarts the streak.
    let mut k = Consensus::default();
    let odom = pose(0.0, 0.0, 0.0);
    k.offer(&a_match(c.compose(odom), c), odom, 1, &p);
    let other = pose(0.8, 0.0, 5.0);
    let odom = pose(0.4, 0.0, 0.0);
    assert_eq!(
        k.offer(&a_match(other.compose(odom), other), odom, 2, &p),
        Agreement::Disagree
    );
    assert_eq!(k.count(), 1);
    // Fewer than `agree_min_span` updates apart keeps building.
    let quick = LocalizeParams { agree_n: 2, ..p };
    let mut k = Consensus::default();
    k.offer(&a_match(c, c), Pose2::IDENTITY, 1, &quick);
    let odom = pose(0.5, 0.0, 0.0);
    assert_eq!(
        k.offer(&a_match(c.compose(odom), c), odom, 2, &quick),
        Agreement::Building { count: 2 }
    );
    let odom = pose(0.6, 0.0, 0.0);
    assert_eq!(
        k.offer(&a_match(c.compose(odom), c), odom, 3, &quick),
        Agreement::Adopt(c)
    );
}

#[test]
fn quality_falls_on_refusals_and_the_correction_holds() {
    let p = LocalizeParams::default();
    let reference = Reference::new(&l_room(), &p).unwrap();
    let c = pose(0.3, -0.1, 3.0);
    let mut loc = Localizer::new(reference, p, c).unwrap();
    for i in 1..=130u64 {
        let s = loc.update(&[], Pose2::IDENTITY, SearchWindow::default());
        let want = if i >= 120 {
            Quality::Lost
        } else if i >= 30 {
            Quality::Uncertain
        } else {
            Quality::Tracking
        };
        assert_eq!(s.quality, want, "update {i}");
        assert_eq!(s.correction, c);
        assert_eq!(s.last, Some(Err(MatchRefused::TooFewPoints)));
    }
    assert_eq!(loc.status().refused, [130, 0, 0, 0, 0, 0]);
    assert_eq!(loc.status().quality.name(), "lost");
    assert!(
        Localizer::new(
            loc.reference().clone(),
            LocalizeParams { lost_after: 1, ..p },
            c
        )
        .is_err()
    );
}

#[test]
fn a_base_at_rest_on_a_true_pose_stays_tracking() {
    let world = l_room();
    let p = LocalizeParams::default();
    let c = true_correction();
    let mut loc = Localizer::new(Reference::new(&world, &p).unwrap(), p, c).unwrap();
    let truth = pose(-1.5, -1.0, 30.0);
    let odom = c.inverse().compose(truth);
    let window = SearchWindow {
        xy_m: 0.3,
        yaw_rad: deg(4.0),
    };
    let mut noise = Noise::new(11);
    let sensor = RangeSensor::default();
    for i in 0..300 {
        let points = sensor.scan(&world, truth, &mut noise).points();
        let s = loc.update(&points, odom, window);
        assert_eq!(s.quality, Quality::Tracking, "update {i}: {s:?}");
    }
    let s = loc.status();
    assert_eq!(s.adopted, 0);
    assert_eq!(s.correction, c);
    assert!(s.refused.iter().sum::<u64>() < 30, "{s:?}");
}

#[test]
fn a_localizer_adopts_a_better_correction_as_the_base_moves() {
    let world = l_room();
    let p = LocalizeParams::default();
    let truth_c = true_correction();
    let wrong = truth_c.compose(pose(0.25, -0.15, 3.0));
    let mut loc = Localizer::new(Reference::new(&world, &p).unwrap(), p, wrong).unwrap();
    let mut noise = Noise::new(5);
    let sensor = RangeSensor::default();
    for k in 0..12 {
        let truth = pose(-2.0 + 0.15 * k as f64, -1.5, 20.0);
        let odom = truth_c.inverse().compose(truth);
        let points = sensor.scan(&world, truth, &mut noise).points();
        loc.update(&points, odom, SearchWindow::default());
    }
    let s = loc.status();
    assert!(s.adopted >= 1, "{s:?}");
    let truth = pose(0.0, -1.5, 20.0);
    let odom = truth_c.inverse().compose(truth);
    let at = loc.pose(odom);
    assert!(
        (at.x_m - truth.x_m).hypot(at.y_m - truth.y_m) < 0.07,
        "{at:?}"
    );
}

#[test]
fn the_same_inputs_give_the_same_match_bits() {
    let world = l_room();
    let reference = Reference::new(&world, &LocalizeParams::default()).unwrap();
    let truth = pose(1.5, -2.0, -100.0);
    let one = locate_off(
        &reference,
        &world,
        truth,
        pose(0.3, 0.2, 4.0),
        SearchWindow::default(),
    );
    let two = locate_off(
        &reference,
        &world,
        truth,
        pose(0.3, 0.2, 4.0),
        SearchWindow::default(),
    );
    let bits = |m: &Match| {
        [
            m.correction.x_m,
            m.correction.y_m,
            m.correction.theta_rad,
            m.score,
            m.ratio,
            m.plateau_m,
        ]
        .map(f64::to_bits)
    };
    assert_eq!(bits(&one.0.unwrap()), bits(&two.0.unwrap()));
}

#[test]
fn params_refuse_what_cannot_run() {
    assert_eq!(LocalizeParams::default().validate(), Ok(()));
    let p = LocalizeParams::default();
    // Each set below is refused by `locate` too, before it searches.
    let world = l_room();
    let reference = Reference::new(&world, &p).unwrap();
    let base = pose(-1.0, -1.0, 0.0);
    let points = seen(&world, base, 3);
    for bad in [
        LocalizeParams { tol_m: 0.0, ..p },
        LocalizeParams {
            coarse_xy_m: f64::NAN,
            ..p
        },
        LocalizeParams { fine_div: 0, ..p },
        LocalizeParams { min_points: 0, ..p },
        LocalizeParams {
            max_points: 10,
            ..p
        },
        LocalizeParams {
            plateau_frac: 1.5,
            ..p
        },
        LocalizeParams { agree_n: 0, ..p },
        LocalizeParams {
            stale_after: 0,
            ..p
        },
        LocalizeParams {
            direction_bin_rad: 4.0,
            ..p
        },
        LocalizeParams {
            direction_bin_rad: 0.0,
            ..p
        },
        LocalizeParams {
            coarse_xy_m: 0.0,
            ..p
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
        assert_eq!(
            reference.locate(
                &points,
                Pose2::IDENTITY,
                base,
                SearchWindow::default(),
                &bad
            ),
            Err(MatchRefused::NoOverlap),
            "{bad:?}"
        );
    }
    assert_eq!(SearchWindow::default().validate(), Ok(()));
    for bad in [
        SearchWindow {
            xy_m: f64::NAN,
            yaw_rad: 0.1,
        },
        SearchWindow {
            xy_m: 0.5,
            yaw_rad: 0.0,
        },
        SearchWindow {
            xy_m: 0.5,
            yaw_rad: 4.0,
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
        assert_eq!(
            reference.locate(&points, Pose2::IDENTITY, base, bad, &p),
            Err(MatchRefused::NoOverlap),
            "{bad:?}"
        );
    }
}
