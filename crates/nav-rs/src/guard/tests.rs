use super::*;
use crate::costmap::{CostParams, costmap};
use crate::follow::{DiffDriveBase, Limits};
use crate::footprint::{REFERENCE_BOX, TEST_HULL, lethal_in};
use crate::sim::Noise;
use crate::test_support::base;

/// 4 x 4 m at 0.05, centred on the origin, with a wall cell at `(x, 0)`.
fn crop_with_wall_at(x: f64) -> Grid<u8> {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    let (ix, _) = g.cell_of(x, 0.0).unwrap();
    for iy in 30..50 {
        g.data[iy * 80 + ix] = 54;
    }
    costmap(&g, &CostParams::default())
}

#[test]
fn a_twist_into_a_wall_inside_the_stop_sweep_is_stopped() {
    let fwd = DiffTwist { v: 0.3, w: 0.0 };
    // Stop time 0.375 s + 0.3 s at 0.3 m/s sweeps 0.2 m; the inscribed ring starts 0.42 m
    // before the wall.
    let near = crop_with_wall_at(0.55);
    let (out, v) = guard(
        fwd,
        Pose2::default(),
        Some(&near),
        0,
        &[],
        &base(),
        &GuardParams::default(),
    );
    assert_eq!(v, Verdict::Stopped(StopReason::Collision));
    assert_eq!(out, DiffTwist::ZERO);
    let far = crop_with_wall_at(1.5);
    let (out, v) = guard(
        fwd,
        Pose2::default(),
        Some(&far),
        0,
        &[],
        &base(),
        &GuardParams::default(),
    );
    assert_eq!(v, Verdict::Admit);
    assert_eq!(out, fwd);
    // Backing away from the near wall is fine.
    let back = DiffTwist { v: -0.2, w: 0.0 };
    assert_eq!(
        guard(
            back,
            Pose2::default(),
            Some(&near),
            0,
            &[],
            &base(),
            &GuardParams::default()
        )
        .1,
        Verdict::Admit
    );
}

/// Centre 0.40 m from a wall, inside the 0.42 m ring: every cell of a sweep toward it reads
/// 253, so cost alone admitted it at full speed.
#[test]
fn from_inside_the_ring_only_motion_that_does_not_close_on_the_obstacle_is_admitted() {
    let c = crop_with_wall_at(0.40);
    assert_eq!(c.at_xy(0.0, 0.0), Some(INSCRIBED));
    let p = GuardParams::default();
    let fwd = DiffTwist { v: 0.3, w: 0.0 };
    assert_eq!(
        guard(fwd, Pose2::default(), Some(&c), 0, &[], &base(), &p),
        (DiffTwist::ZERO, Verdict::Stopped(StopReason::Collision))
    );
    // A slow creep is caught too: the distance is judged against the start's.
    let creep = DiffTwist { v: 0.02, w: 0.0 };
    assert_eq!(
        guard(creep, Pose2::default(), Some(&c), 0, &[], &base(), &p).1,
        Verdict::Stopped(StopReason::Collision)
    );
    // An arc that still closes on the wall is refused.
    let arc = DiffTwist { v: 0.3, w: 0.4 };
    assert_eq!(
        guard(arc, Pose2::default(), Some(&c), 0, &[], &base(), &p).1,
        Verdict::Stopped(StopReason::Collision)
    );
    // Backing away and turning in place leave, at the slow fraction.
    let back = DiffTwist { v: -0.2, w: 0.0 };
    assert_eq!(
        guard(back, Pose2::default(), Some(&c), 0, &[], &base(), &p),
        (DiffTwist { v: -0.1, w: 0.0 }, Verdict::Slowed)
    );
    let spin = DiffTwist { v: 0.0, w: 0.6 };
    assert_eq!(
        guard(spin, Pose2::default(), Some(&c), 0, &[], &base(), &p),
        (DiffTwist { v: 0.0, w: 0.3 }, Verdict::Slowed)
    );
    // Sliding along the wall (facing +y) neither closes nor is refused.
    let along = Pose2 {
        theta_rad: std::f64::consts::FRAC_PI_2,
        ..Pose2::default()
    };
    assert_eq!(
        guard(
            DiffTwist { v: 0.1, w: 0.0 },
            along,
            Some(&c),
            0,
            &[],
            &base(),
            &p
        )
        .1,
        Verdict::Slowed
    );
}

#[test]
fn a_stale_or_missing_costmap_stops_the_base() {
    let fwd = DiffTwist { v: 0.3, w: 0.0 };
    let far = crop_with_wall_at(1.5);
    let p = GuardParams::default();
    assert_eq!(
        guard(fwd, Pose2::default(), Some(&far), 1501, &[], &base(), &p).1,
        Verdict::Stopped(StopReason::StaleCostmap)
    );
    assert_eq!(
        guard(fwd, Pose2::default(), Some(&far), 1500, &[], &base(), &p).1,
        Verdict::Admit
    );
    assert_eq!(
        guard(fwd, Pose2::default(), None, 0, &[], &base(), &p).1,
        Verdict::Stopped(StopReason::NoCostmap)
    );
}

#[test]
fn a_sweep_into_a_keepout_is_stopped_and_one_leaving_it_admitted() {
    let free = crop_with_wall_at(1.9);
    let p = GuardParams::default();
    let fwd = DiffTwist { v: 0.3, w: 0.0 };
    let ahead = Circle {
        x: 0.5,
        y: 0.0,
        r: 0.4,
    };
    // The sweep (0.2 m) reaches the disc's edge at 0.1 m: stopped, though the cost is free.
    assert_eq!(
        guard(fwd, Pose2::default(), Some(&free), 0, &[ahead], &base(), &p),
        (DiffTwist::ZERO, Verdict::Stopped(StopReason::Keepout))
    );
    // A disc behind is not in the way.
    let behind = Circle { x: -0.5, ..ahead };
    assert_eq!(
        guard(
            fwd,
            Pose2::default(),
            Some(&free),
            0,
            &[behind],
            &base(),
            &p
        )
        .1,
        Verdict::Admit
    );
    // Already inside (an operator drove in): backing out passes, going deeper does not.
    let around = Circle { x: 0.2, ..ahead };
    let back = DiffTwist { v: -0.2, w: 0.0 };
    assert_eq!(
        guard(
            back,
            Pose2::default(),
            Some(&free),
            0,
            &[around],
            &base(),
            &p
        )
        .1,
        Verdict::Admit
    );
    assert_eq!(
        guard(
            fwd,
            Pose2::default(),
            Some(&free),
            0,
            &[around],
            &base(),
            &p
        )
        .1,
        Verdict::Stopped(StopReason::Keepout)
    );
}

#[test]
fn the_speed_drops_near_cost() {
    // The wall cell centred at 0.675 m: the 0.21 m sweep ends 0.45 m from it, in its
    // inflation (cost 223) but short of its inscribed ring.
    let c = crop_with_wall_at(0.68);
    let fwd = DiffTwist { v: 0.3, w: 0.1 };
    let (out, v) = guard(
        fwd,
        Pose2::default(),
        Some(&c),
        0,
        &[],
        &base(),
        &GuardParams::default(),
    );
    assert_eq!(v, Verdict::Slowed);
    assert!(out.v < 0.3 && out.v >= 0.15, "{out:?}");
    assert!(
        (out.w / out.v - fwd.w / fwd.v).abs() < 1e-9,
        "curvature kept"
    );
}

/// A 4 x 4 m crop with nothing in it but an unknown strip at x in [0.2, 0.4).
fn crop_with_unknown_strip(policy: crate::costmap::UnknownPolicy) -> Grid<u8> {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    for iy in 0..80 {
        for ix in 44..48 {
            g.data[iy * 80 + ix] = crate::cells::GRID_UNKNOWN;
        }
    }
    costmap(
        &g,
        &CostParams {
            unknown_policy: policy,
            ..CostParams::default()
        },
    )
}

#[test]
fn unknown_ahead_stops_only_under_forbid() {
    use crate::costmap::UnknownPolicy::{Forbid, Traverse};
    let fwd = DiffTwist { v: 0.3, w: 0.0 };
    let run = |policy| {
        let crop = crop_with_unknown_strip(policy);
        let p = GuardParams {
            unknown_policy: policy,
            ..GuardParams::default()
        };
        guard(fwd, Pose2::default(), Some(&crop), 0, &[], &base(), &p).1
    };
    assert_eq!(run(Forbid), Verdict::Stopped(StopReason::Collision));
    assert_ne!(run(Traverse), Verdict::Stopped(StopReason::Collision));
}

#[test]
fn leaving_the_crop_stops_only_under_forbid() {
    use crate::costmap::UnknownPolicy::{Forbid, Traverse};
    let fwd = DiffTwist { v: 0.3, w: 0.0 };
    // A 1 m crop, the base 0.1 m from its +x edge: the sweep (about 0.2 m) leaves it.
    let crop = Grid::new(-0.9, -0.5, 0.05, 20, 20, 0u8);
    let run = |policy| {
        let p = GuardParams {
            unknown_policy: policy,
            ..GuardParams::default()
        };
        guard(fwd, Pose2::default(), Some(&crop), 0, &[], &base(), &p).1
    };
    assert_eq!(run(Forbid), Verdict::Stopped(StopReason::Collision));
    assert_eq!(run(Traverse), Verdict::Admit);
}

/// The planner's 0.7 m corridor as a crop: wall cells' centres 0.375 m either side of y = 0.
fn corridor_crop(fp: Footprint) -> Grid<u8> {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    for iy in (0..33).chain(47..80) {
        for ix in 0..80 {
            g.data[iy * 80 + ix] = 54;
        }
    }
    costmap(
        &g,
        &CostParams {
            footprint: fp,
            ..CostParams::default()
        },
    )
}

fn boxed() -> GuardParams {
    GuardParams {
        footprint: crate::footprint::REFERENCE_BOX,
        ..GuardParams::default()
    }
}

/// Jambs along x at y = +-0.425 m, as in a 0.8 m doorway, and `extra` cells: the corner
/// circle (0.4714 m) at the origin reaches the jambs, the box (half-width 0.315 m) does not.
fn doorway_crop(extra: &[(f64, f64)]) -> Grid<u8> {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    for ix in 34..46 {
        g.data[48 * 80 + ix] = 54;
        g.data[31 * 80 + ix] = 54;
    }
    for &(x, y) in extra {
        let (ix, iy) = g.cell_of(x, y).unwrap();
        g.data[iy * 80 + ix] = 54;
    }
    costmap(
        &g,
        &CostParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..CostParams::default()
        },
    )
}

/// The trim onto the goal's heading in a doorway, 0.15 rad back to 0: admitted when the box
/// swept over that arc is clear though the circle is not; refused with no known stop, and when
/// a cell (centre (0.325, -0.275)) is under the box at the end of the arc but not at its start.
#[test]
fn a_trim_turn_needs_only_its_own_arc_clear() {
    let p = boxed();
    let trim = DiffTwist { v: 0.0, w: -0.2 };
    let pose = Pose2 {
        theta_rad: 0.15,
        ..Pose2::default()
    };
    let aimed = Aimed {
        cmd: trim,
        turn_to: Some(0.0),
    };
    let clear = doorway_crop(&[]);
    let bx = crate::footprint::REFERENCE_BOX;
    assert!(
        bx.turn_hit(&clear, 0.0, 0.0).is_some(),
        "the circle reaches the jambs"
    );
    assert_eq!(
        guard_aimed(aimed, pose, Some(&clear), 0, &[], &base(), &p),
        (trim, Verdict::Admit)
    );
    assert_eq!(
        guard(trim, pose, Some(&clear), 0, &[], &base(), &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    let speck = doorway_crop(&[(0.33, -0.27)]);
    assert!(
        bx.first_hit(&speck, 0.0, 0.0, 0.15).is_none(),
        "clear at the start"
    );
    assert!(
        bx.first_hit(&speck, 0.0, 0.0, 0.0).is_some(),
        "on it at the end"
    );
    assert_eq!(
        guard_aimed(aimed, pose, Some(&speck), 0, &[], &base(), &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    // A cell the box would cover 3 deg past the target (centre (0.325, -0.325)): inside the
    // margin for the yaw estimate's error, so the trim is refused.
    let past = doorway_crop(&[(0.33, -0.33)]);
    assert!(
        bx.first_hit(&past, 0.0, 0.0, 0.0).is_none(),
        "clear at the target"
    );
    assert!(bx.first_hit(&past, 0.0, 0.0, -TRIM_MARGIN_RAD).is_some());
    assert_eq!(
        guard_aimed(aimed, pose, Some(&past), 0, &[], &base(), &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    // The other way round the arc is the long one, through both jambs.
    let wrong = Aimed {
        cmd: DiffTwist { v: 0.0, w: 0.2 },
        ..aimed
    };
    assert_eq!(
        guard_aimed(wrong, pose, Some(&clear), 0, &[], &base(), &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
}

#[test]
fn the_box_drives_down_a_corridor_it_fits_but_may_not_turn_in_it() {
    let c = corridor_crop(crate::footprint::REFERENCE_BOX);
    let p = boxed();
    let fwd = DiffTwist { v: 0.2, w: 0.0 };
    assert_eq!(
        guard(fwd, Pose2::default(), Some(&c), 0, &[], &base(), &p),
        (fwd, Verdict::Admit)
    );
    // Wall cells 0.375 m away, inside the 0.471 m circle a corner sweeps.
    let spin = DiffTwist { v: 0.0, w: 0.4 };
    assert_eq!(
        guard(spin, Pose2::default(), Some(&c), 0, &[], &base(), &p),
        (DiffTwist::ZERO, Verdict::Stopped(StopReason::TurnBlocked))
    );
    // Facing the wall the side is clear but the nose is on it.
    let across = Pose2 {
        theta_rad: std::f64::consts::FRAC_PI_2,
        ..Pose2::default()
    };
    assert_eq!(
        guard(fwd, across, Some(&c), 0, &[], &base(), &p).1,
        Verdict::Stopped(StopReason::Collision)
    );
}

/// A keep-out set arrives with a zone just ahead of a box driving at it: painted into the
/// crop's logits (`ZoneLayer::paint`), the next twist is stopped as a collision; the crop
/// before the set, or with the zone out of reach, admits the same twist.
#[test]
fn the_guard_stops_a_twist_into_a_new_zone() {
    let fp = crate::footprint::REFERENCE_BOX;
    let params = CostParams {
        footprint: fp,
        ..CostParams::default()
    };
    let logits = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    let crop_with = |near_x: f64| {
        let mut l = logits.clone();
        crate::zones::ZoneLayer::new(
            vec![vec![
                [near_x, -0.3],
                [near_x + 0.4, -0.3],
                [near_x + 0.4, 0.3],
                [near_x, 0.3],
            ]],
            crate::zones::DEFAULT_MARGIN_M,
            1,
        )
        .unwrap()
        .paint(&mut l);
        costmap(&l, &params)
    };
    let fwd = DiffTwist { v: 0.2, w: 0.0 };
    let p = boxed();
    let before = costmap(&logits, &params);
    assert_eq!(
        guard(fwd, Pose2::default(), Some(&before), 0, &[], &base(), &p),
        (fwd, Verdict::Admit)
    );
    // The zone's edge 0.15 m past the 0.3507 m nose: its margin cells start at x 0.35.
    assert_eq!(
        guard(
            fwd,
            Pose2::default(),
            Some(&crop_with(0.5)),
            0,
            &[],
            &base(),
            &p
        ),
        (DiffTwist::ZERO, Verdict::Stopped(StopReason::Collision))
    );
    assert_eq!(
        guard(
            fwd,
            Pose2::default(),
            Some(&crop_with(1.5)),
            0,
            &[],
            &base(),
            &p
        ),
        (fwd, Verdict::Admit)
    );
}

/// A spin with a wall 0.425 m ahead: past the box's 0.3507 m nose, inside its 0.4714 m
/// circumscribed circle. Refused for the box as a blocked turn, admitted for the default
/// 0.42 m circle (the circle sweeps nothing new).
#[test]
fn a_turn_in_place_needs_the_circumscribed_circle_clear() {
    let c = crop_with_wall_at(0.43);
    let spin = DiffTwist { v: 0.0, w: 0.4 };
    assert_eq!(
        guard(spin, Pose2::default(), Some(&c), 0, &[], &base(), &boxed()).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    let far = crop_with_wall_at(0.55);
    assert_ne!(
        guard(
            spin,
            Pose2::default(),
            Some(&far),
            0,
            &[],
            &base(),
            &boxed()
        )
        .1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    assert_ne!(
        guard(
            spin,
            Pose2::default(),
            Some(&c),
            0,
            &[],
            &base(),
            &GuardParams::default()
        )
        .1,
        Verdict::Stopped(StopReason::Collision)
    );
}

/// A box already on a cell beside it (a speck under the side): driving away is admitted,
/// driving the side further onto it is not.
#[test]
fn a_box_pressed_against_a_cell_may_only_leave_it() {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    let (ix, iy) = g.cell_of(0.0, 0.26).unwrap();
    g.data[iy * 80 + ix] = 54;
    let c = costmap(
        &g,
        &CostParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..CostParams::default()
        },
    );
    let p = boxed();
    let away = Pose2 {
        theta_rad: -std::f64::consts::FRAC_PI_2,
        ..Pose2::default()
    };
    assert_ne!(
        guard(
            DiffTwist { v: 0.2, w: 0.0 },
            away,
            Some(&c),
            0,
            &[],
            &base(),
            &p
        )
        .1,
        Verdict::Stopped(StopReason::Collision)
    );
    let toward = Pose2 {
        theta_rad: std::f64::consts::FRAC_PI_2,
        ..Pose2::default()
    };
    assert_eq!(
        guard(
            DiffTwist { v: 0.2, w: 0.0 },
            toward,
            Some(&c),
            0,
            &[],
            &base(),
            &p
        )
        .1,
        Verdict::Stopped(StopReason::Collision)
    );
}

/// Two cases, closed loop: the base already has a cell under its left side at y 0.275 (one
/// cell, or a long strip), and a post sits 0.035 m past its nose at the right front corner.
/// Driving on must never bring the post under the box. Judging by the nearest cell's centre
/// distance alone would, since the nearest cell stays the side one.
fn pressed_drive(strip: bool, v: f64) {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    let mut post = g.clone();
    let (px, py) = g.cell_of(0.425, -0.275).unwrap();
    g.data[py * 80 + px] = 54;
    post.data[py * 80 + px] = 54;
    let (sx, sy) = g.cell_of(0.025, 0.275).unwrap();
    if strip {
        for x in 0..80 {
            g.data[sy * 80 + x] = 54;
        }
    } else {
        g.data[sy * 80 + sx] = 54;
    }
    let fp = crate::footprint::REFERENCE_BOX;
    let params = CostParams {
        footprint: fp,
        ..CostParams::default()
    };
    let (c, post) = (costmap(&g, &params), costmap(&post, &params));
    let p = boxed();
    // Nose 0.3507 m ahead: 0.035 m short of the post's centre at 0.425; the side cell just
    // behind the axle, so driving on moves the centre AWAY from it.
    let mut pose = Pose2 {
        x_m: 0.425 - 0.3507 - 0.035,
        ..Pose2::default()
    };
    assert!(
        fp.first_hit(&c, pose.x_m, pose.y_m, 0.0).is_some(),
        "pressed"
    );
    for _ in 0..200 {
        assert!(
            fp.first_hit(&post, pose.x_m, pose.y_m, 0.0).is_none(),
            "strip {strip} v {v}: post under the box at x {:.3}",
            pose.x_m
        );
        let (out, _) = guard(DiffTwist { v, w: 0.0 }, pose, Some(&c), 0, &[], &base(), &p);
        if out.is_zero() {
            break;
        }
        pose = base().step(pose, out, 0.05);
    }
    // Never past the post: its cell centre enters at a 0.035 m advance.
    let moved = pose.x_m - (0.425 - 0.3507 - 0.035);
    assert!(moved < 0.035, "strip {strip} v {v}: moved {moved:.3}");
}

/// A strip under the left side, 0.04 m in (a wall 4 cm inside the padded side), and nothing
/// else: a box on it may slide along it either way, but neither close on it nor turn.
fn on_a_wall() -> (Grid<u8>, Pose2) {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    let (_, sy) = g.cell_of(0.0, 0.275).unwrap();
    for x in 0..80 {
        g.data[sy * 80 + x] = 54;
    }
    let params = CostParams {
        footprint: crate::footprint::REFERENCE_BOX,
        ..CostParams::default()
    };
    (costmap(&g, &params), Pose2::default())
}

/// Closed loop at 0.05 s: how far `cmd` carries the base before the guard stops it.
fn travel(c: &Grid<u8>, start: Pose2, cmd: DiffTwist, ticks: usize) -> f64 {
    let mut pose = start;
    for _ in 0..ticks {
        let (out, _) = guard(cmd, pose, Some(c), 0, &[], &base(), &boxed());
        if out.is_zero() {
            break;
        }
        pose = base().step(pose, out, 0.05);
    }
    (pose.x_m - start.x_m).hypot(pose.y_m - start.y_m)
}

#[test]
fn a_box_on_a_wall_at_its_side_slides_along_it_but_never_closes_on_it() {
    let (c, pose) = on_a_wall();
    let fp = crate::footprint::REFERENCE_BOX;
    assert!(fp.first_hit(&c, 0.0, 0.0, 0.0).is_some(), "pressed");
    // Pressed, so slowed to half: 40 ticks at 0.1 m/s is 0.2 m.
    let fwd = travel(&c, pose, DiffTwist { v: 0.2, w: 0.0 }, 40);
    assert!(fwd > 0.19, "forward {fwd:.3}");
    let back = travel(&c, pose, DiffTwist { v: -0.1, w: 0.0 }, 40);
    assert!(back > 0.09, "reverse {back:.3}");
    // Toward the wall the nose closes on it, away from it the rear does; a spin sweeps it.
    for w in [0.3, -0.3] {
        assert_eq!(
            guard(
                DiffTwist { v: 0.2, w },
                pose,
                Some(&c),
                0,
                &[],
                &base(),
                &boxed()
            )
            .1,
            Verdict::Stopped(StopReason::Collision),
            "arc w {w}"
        );
    }
    assert_eq!(
        guard(
            DiffTwist { v: 0.0, w: 0.3 },
            pose,
            Some(&c),
            0,
            &[],
            &base(),
            &boxed()
        )
        .1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
}

/// The wall leans in by one cell ahead: the slide stops before the deeper cell comes under.
#[test]
fn a_slide_stops_where_the_wall_comes_deeper() {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    let (_, sy) = g.cell_of(0.0, 0.275).unwrap();
    for x in 0..80 {
        g.data[sy * 80 + x] = 54;
    }
    // From x 0.6 the wall is one cell further in (centre y 0.225).
    for x in 52..80 {
        g.data[(sy - 1) * 80 + x] = 54;
    }
    let params = CostParams {
        footprint: crate::footprint::REFERENCE_BOX,
        ..CostParams::default()
    };
    let c = costmap(&g, &params);
    let d = travel(&c, Pose2::default(), DiffTwist { v: 0.2, w: 0.0 }, 200);
    // The deeper cell's centre (x 0.625) is under the 0.3507 m nose after 0.27 m; the sweep's
    // look-ahead stops the base short of that.
    assert!(d > 0.1 && d < 0.275, "slid {d:.3}");
}

#[test]
fn a_pressed_box_creeping_on_is_stopped_before_a_post_at_its_nose() {
    pressed_drive(false, 0.05);
}

#[test]
fn a_box_sliding_along_a_wall_is_stopped_before_a_post_at_its_far_corner() {
    pressed_drive(true, 0.2);
}

/// Two 3-cell runs in contact along the left side, 0.01 m in at the rear and 0.06 m ahead:
/// an arc swinging the rear toward the wall is refused although the rear cell would stay
/// shallower than the front one. A cell already under the box may not deepen at all.
#[test]
fn a_contact_cell_may_not_deepen_even_within_the_sides_deepest() {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    for (x, y) in [
        (-0.075, 0.275),
        (-0.025, 0.275),
        (0.025, 0.275),
        (0.175, 0.225),
        (0.225, 0.225),
        (0.275, 0.225),
    ] {
        let (ix, iy) = g.cell_of(x, y).unwrap();
        g.data[iy * 80 + ix] = 54;
    }
    let params = CostParams {
        footprint: crate::footprint::REFERENCE_BOX,
        ..CostParams::default()
    };
    let c = costmap(&g, &params);
    let pose = Pose2 {
        y_m: -0.03,
        ..Pose2::default()
    };
    assert_eq!(
        guard(
            DiffTwist { v: 0.05, w: -0.3 },
            pose,
            Some(&c),
            0,
            &[],
            &base(),
            &boxed()
        )
        .1,
        Verdict::Stopped(StopReason::Collision)
    );
    assert_ne!(
        travel(&c, pose, DiffTwist { v: 0.1, w: 0.0 }, 10),
        0.0,
        "a straight slide is still admitted"
    );
}

/// A lone cell 2.5 cm under the padded right side, behind the wheels: the arc that swings that side
/// away from it is admitted, the one that swings it on is not. The sides of the body are 3.5 cm in.
#[test]
fn a_cell_under_the_margin_of_a_side_may_leave_by_it() {
    let crop = box_crop(&[(-0.075, -0.275)]);
    let judge = |y_m, w| {
        let at = Pose2 {
            y_m,
            ..Pose2::default()
        };
        assert!(!boxed().footprint.pressed(&crop, 0.0, y_m, 0.0).is_empty());
        let cmd = DiffTwist { v: 0.1, w };
        guard(cmd, at, Some(&crop), 0, &[], &base(), &boxed()).1
    };
    let hit = Verdict::Stopped(StopReason::Collision);
    assert_ne!(judge(0.015, -0.2), hit, "away from it");
    assert_eq!(judge(0.015, 0.2), hit, "onto it");
    assert_eq!(judge(-0.005, -0.2), hit, "it is under the body itself");
}

/// A box costmap with occupied cells at `cells` (world centres).
fn box_crop(cells: &[(f64, f64)]) -> Grid<u8> {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    for &(x, y) in cells {
        let (ix, iy) = g.cell_of(x, y).unwrap();
        g.data[iy * 80 + ix] = 54;
    }
    costmap(
        &g,
        &CostParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..CostParams::default()
        },
    )
}

/// A cell at the rear-left corner, 0.02 m past the rear edge and 0.04 m past the left side.
/// An arc swinging the rear toward the wall shrinks its rear depth while
/// it goes deeper past the left: refused, although its depth to the nearest side shrinks.
#[test]
fn a_corner_cell_may_not_go_deeper_past_the_contact_side_on_an_arc() {
    let c = box_crop(&[(-0.075, 0.275)]);
    let pose = Pose2 {
        x_m: 0.0157,
        ..Pose2::default()
    };
    assert!(
        crate::footprint::REFERENCE_BOX
            .first_hit(&c, pose.x_m, 0.0, 0.0)
            .is_some()
    );
    assert_eq!(
        guard(
            DiffTwist { v: 0.1, w: -0.5 },
            pose,
            Some(&c),
            0,
            &[],
            &base(),
            &boxed()
        )
        .1,
        Verdict::Stopped(StopReason::Collision)
    );
}

/// In contact at the left side (0.04 m) and a post just outside it near the nose.
/// An arc toward the post swings the nose onto it no deeper than the contact: closing on
/// it, not sliding, so refused; driving straight on is still a slide.
#[test]
fn a_new_cell_comes_under_the_side_only_on_a_straight_slide() {
    let c = box_crop(&[
        (-0.075, 0.275),
        (-0.025, 0.275),
        (0.025, 0.275),
        (0.325, 0.325),
    ]);
    let pose = Pose2::default();
    assert_eq!(
        guard(
            DiffTwist { v: 0.1, w: 0.3 },
            pose,
            Some(&c),
            0,
            &[],
            &base(),
            &boxed()
        )
        .1,
        Verdict::Stopped(StopReason::Collision)
    );
    assert_ne!(
        guard(
            DiffTwist { v: 0.1, w: 0.0 },
            pose,
            Some(&c),
            0,
            &[],
            &base(),
            &boxed()
        )
        .1,
        Verdict::Stopped(StopReason::Collision)
    );
}

/// A spurious strip 0.14 m inside the left side (deeper than the padding plus a cell)
/// and a post 0.09 m inside, 0.3 m ahead: a straight slide must not
/// bring the post under the box.
#[test]
fn a_deep_spurious_strip_sets_no_slide_depth_for_a_post() {
    let mut cells: Vec<(f64, f64)> = (0..80)
        .map(|i| (-2.0 + 0.025 + i as f64 * 0.05, 0.175))
        .collect();
    cells.push((0.675, 0.225));
    let c = box_crop(&cells);
    let fp = crate::footprint::REFERENCE_BOX;
    // Centres: strip at y 0.175 (0.14 m inside 0.315), post at y 0.225 (0.09 m inside).
    let post = box_crop(&[(0.675, 0.225)]);
    let mut pose = Pose2::default();
    for _ in 0..200 {
        assert!(
            fp.first_hit(&post, pose.x_m, pose.y_m, 0.0).is_none(),
            "post under the box at x {:.3}",
            pose.x_m
        );
        let (out, _) = guard(
            DiffTwist { v: 0.2, w: 0.0 },
            pose,
            Some(&c),
            0,
            &[],
            &base(),
            &boxed(),
        );
        if out.is_zero() {
            break;
        }
        pose = base().step(pose, out, 0.05);
    }
}

/// One speck is no contact run, 0.19 m in or 0.04 m in: nothing new may come under the
/// box, a post in line with the speck included.
#[test]
fn a_lone_speck_sets_no_slide_depth() {
    for speck in [(0.025, 0.125), (0.025, 0.275)] {
        lone_speck_then_post(speck);
    }
}

fn lone_speck_then_post(speck: (f64, f64)) {
    let c = box_crop(&[speck, (0.425, 0.275)]);
    let post = box_crop(&[(0.425, 0.275)]);
    let fp = crate::footprint::REFERENCE_BOX;
    let mut pose = Pose2::default();
    for _ in 0..200 {
        assert!(
            fp.first_hit(&post, pose.x_m, pose.y_m, 0.0).is_none(),
            "post under the box at x {:.3}",
            pose.x_m
        );
        let (out, _) = guard(
            DiffTwist { v: 0.2, w: 0.0 },
            pose,
            Some(&c),
            0,
            &[],
            &base(),
            &boxed(),
        );
        if out.is_zero() {
            break;
        }
        pose = base().step(pose, out, 0.05);
    }
}

/// A crop with occupied cells at these centres, costed for the box.
fn cells_crop(cells: &[(f64, f64)]) -> Grid<u8> {
    let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
    for &(x, y) in cells {
        let (ix, iy) = g.cell_of(x, y).unwrap();
        g.data[iy * 80 + ix] = 54;
    }
    costmap(
        &g,
        &CostParams {
            footprint: crate::footprint::REFERENCE_BOX,
            ..CostParams::default()
        },
    )
}

fn stopped(v: Verdict) -> bool {
    matches!(v, Verdict::Stopped(_))
}

/// A path that opens with a quarter turn left: a cell behind, inside the corner circle but off
/// the arc, admits it; one on the arc, or within 3 deg past its end, holds it.
#[test]
fn an_opening_turn_is_judged_on_its_own_arc() {
    use crate::follow::{FollowParams, Follower};
    use std::f64::consts::FRAC_PI_2;
    let (p, b, bx) = (boxed(), base(), crate::footprint::REFERENCE_BOX);
    let mut f = Follower::new(FollowParams::default());
    let path = [(0.0, 0.0), (0.0, 2.0)];
    let at = Pose2::default();
    let cmd = f.step(at, &path, FRAC_PI_2, 0, &b.limits, 0.05);
    let aimed = Aimed {
        cmd,
        turn_to: f.turning_to(),
    };
    let behind = cells_crop(&[(-0.425, -0.025)]);
    assert!(
        bx.turn_hit(&behind, 0.0, 0.0).is_some(),
        "inside the circle"
    );
    assert_eq!(
        guard(cmd, at, Some(&behind), 0, &[], &b, &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    let (_, v) = guard_aimed(aimed, at, Some(&behind), 0, &[], &b, &p);
    assert!(!stopped(v), "{v:?}");
    // The arc's direction: the same target turned right is the long way, through the cell.
    let wrong = Aimed {
        cmd: DiffTwist { v: 0.0, w: -cmd.w },
        ..aimed
    };
    assert_eq!(
        guard_aimed(wrong, at, Some(&behind), 0, &[], &b, &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    let on_arc = cells_crop(&[(0.175, 0.375)]);
    assert!(
        bx.first_hit(&on_arc, 0.0, 0.0, 0.0).is_none(),
        "clear at the start"
    );
    assert_eq!(
        guard_aimed(aimed, at, Some(&on_arc), 0, &[], &b, &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    let past = cells_crop(&[(-0.325, 0.325)]);
    assert!(
        bx.first_hit(&past, 0.0, 0.0, FRAC_PI_2).is_none(),
        "clear at the target"
    );
    assert!(
        bx.first_hit(&past, 0.0, 0.0, FRAC_PI_2 + TRIM_MARGIN_RAD)
            .is_some()
    );
    assert_eq!(
        guard_aimed(aimed, at, Some(&past), 0, &[], &b, &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
}

/// RPP realigning in place at a 132 deg vertex: judged on that turn's arc, a cell behind it
/// inside the corner circle lets it through with no hold; one on the arc, or within the
/// margin past it, holds the turn.
#[test]
fn a_turn_in_place_mid_path_is_judged_on_its_own_arc() {
    use crate::follow::{Base, FollowParams, Follower};
    let (p, b, bx) = (boxed(), base(), crate::footprint::REFERENCE_BOX);
    let path = [(-1.0, 0.0), (0.0, 0.0), (-0.8, 0.9)];
    let goal_yaw = 0.9f64.atan2(-0.8);
    let start = Pose2 {
        x_m: -1.0,
        ..Pose2::default()
    };
    // Where, with nothing about, the first turn in place after driving starts and stops.
    let mut f = Follower::new(FollowParams::default());
    let (mut q, mut drove) = (start, false);
    let (at, cmd, to) = loop {
        let cmd = f.step(q, &path, goal_yaw, 0, &b.limits, 0.05);
        if drove && cmd.v == 0.0 && cmd.w != 0.0 {
            break (q, cmd, f.turning_to().expect("a mid-path turn's target"));
        }
        drove |= cmd.v > 0.0;
        assert!(!f.done(), "no turn in place mid-path");
        q = b.step(q, cmd, 0.05);
    };
    assert!(cmd.w > 0.0 && at.x_m > -0.5, "{at:?} {cmd:?}");
    let rel = |r: f64, deg: f64| {
        let a = at.theta_rad + deg.to_radians();
        (at.x_m + r * a.cos(), at.y_m + r * a.sin())
    };
    let aimed = Aimed {
        cmd,
        turn_to: Some(to),
    };
    // Behind on the right, clear of the box on the way in and out.
    let right = cells_crop(&[rel(0.43, -142.0)]);
    assert!(
        bx.turn_hit(&right, at.x_m, at.y_m).is_some(),
        "inside the circle"
    );
    assert_eq!(
        guard(cmd, at, Some(&right), 0, &[], &b, &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    let on_arc = cells_crop(&[rel(0.42, 75.0)]);
    assert!(
        bx.first_hit(&on_arc, at.x_m, at.y_m, at.theta_rad)
            .is_none()
    );
    assert_eq!(
        guard_aimed(aimed, at, Some(&on_arc), 0, &[], &b, &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    // A cell the exact arc misses and the box covers 2 deg past its end.
    let by = turn_arc(at.theta_rad, to, cmd.w);
    let mut one = Grid::new(-2.0, -2.0, 0.05, 80, 80, 0u8);
    let near = (0..80 * 80).find(|&i| {
        let (x, y) = one.center(i % 80, i / 80);
        if (x - at.x_m).hypot(y - at.y_m) > bx.circumscribed_m() {
            return false;
        }
        one.data.fill(0);
        one.data[i] = crate::costmap::LETHAL;
        bx.sweep_hit(&one, at.x_m, at.y_m, at.theta_rad, by)
            .is_none()
            && bx
                .first_hit(&one, at.x_m, at.y_m, to + 2f64.to_radians())
                .is_some()
    });
    let i = near.expect("a cell just past the arc");
    let past = cells_crop(&[one.center(i % 80, i / 80)]);
    assert_eq!(
        guard_aimed(aimed, at, Some(&past), 0, &[], &b, &p).1,
        Verdict::Stopped(StopReason::TurnBlocked)
    );
    // Closed loop past the right-hand cell: through the turn and on to the goal, never held.
    let mut f = Follower::new(FollowParams::default());
    let (mut q, mut blocked_turns) = (start, 0);
    for _ in 0..2000 {
        let cmd = f.step(q, &path, goal_yaw, 0, &b.limits, 0.05);
        if f.done() {
            break;
        }
        let spin = cmd.v == 0.0 && cmd.w != 0.0;
        blocked_turns += usize::from(spin && bx.turn_hit(&right, q.x_m, q.y_m).is_some());
        let aimed = Aimed {
            cmd,
            turn_to: f.turning_to(),
        };
        let (out, v) = guard_aimed(aimed, q, Some(&right), 0, &[], &b, &p);
        assert!(!stopped(v), "held at {q:?}: {v:?}");
        q = b.step(q, out, 0.05);
    }
    assert!(f.done(), "never arrived: {q:?}");
    assert!(blocked_turns > 0, "never turned with the circle blocked");
}

/// The final trim in the doorway at a slow 0.5 rad/s^2: the ticks winding it down after it
/// is done are admitted on their own short arc, though the circle reaches both jambs.
#[test]
fn a_trim_winding_down_in_a_doorway_is_admitted() {
    use crate::follow::{Base, FollowParams, Follower};
    let b = DiffDriveBase {
        limits: Limits {
            a_ang: 0.5,
            ..Limits::default()
        },
    };
    let p = boxed();
    let clear = doorway_crop(&[]);
    let mut f = Follower::new(FollowParams::default());
    let path = [(0.0, 0.0), (0.01, 0.0)];
    let mut q = Pose2 {
        theta_rad: 0.15,
        ..Pose2::default()
    };
    let mut wind_down = 0;
    for _ in 0..200 {
        let cmd = f.step(q, &path, 0.0, 0, &b.limits, 0.05);
        wind_down += usize::from(f.done() && !cmd.is_zero());
        let aimed = Aimed {
            cmd,
            turn_to: f.turning_to(),
        };
        let (out, v) = guard_aimed(aimed, q, Some(&clear), 0, &[], &b, &p);
        assert!(!stopped(v), "held at {q:?}: {v:?}");
        q = b.step(q, out, 0.05);
    }
    assert!(f.done() && wind_down >= 2, "{wind_down}");
}

/// A base that refuses to be stepped for ever: a sweep that does not end fails the test, fast.
struct Bounded {
    inner: DiffDriveBase,
    steps: std::cell::Cell<usize>,
    stop_s: Option<f64>,
    /// It moves this many times the twist it is sent: a base faster than its model.
    scale: f64,
}

impl Bounded {
    fn new(stop_s: Option<f64>) -> Self {
        Self {
            inner: base(),
            steps: std::cell::Cell::new(0),
            stop_s,
            scale: 1.0,
        }
    }
}

impl Base for Bounded {
    fn limits(&self) -> Limits {
        self.inner.limits
    }
    fn step(&self, p: Pose2, c: DiffTwist, dt: f64) -> Pose2 {
        self.steps.set(self.steps.get() + 1);
        assert!(self.steps.get() <= 100_000, "the sweep does not end");
        let c = DiffTwist {
            v: c.v * self.scale,
            w: c.w * self.scale,
        };
        self.inner.step(p, c, dt)
    }
    fn stop_time(&self, c: DiffTwist) -> f64 {
        self.stop_s.unwrap_or_else(|| self.inner.stop_time(c))
    }
}

/// A free 6 m crop round the origin at the default cost parameters.
fn free_crop() -> Grid<u8> {
    costmap(&crate::sim::room(6.0, 0.05, &[]), &CostParams::default())
}

const STOPPED: (DiffTwist, Verdict) = (DiffTwist::ZERO, Verdict::Stopped(StopReason::Unsweepable));

/// A twist no sweep can follow (not finite, or so fast its travel is not), and a sample period
/// so long a box's travel in it is infinite: stopped before the base is stepped once.
#[test]
fn a_twist_or_sample_the_sweep_cannot_reach_is_stopped_unswept() {
    let crop = free_crop();
    let p = GuardParams::default();
    // A sample period `validate` takes, so long that a box's travel in it is infinite: no
    // reach to pick the cells near it from.
    let long = GuardParams {
        sample_s: 1e308,
        ..boxed()
    };
    let twist = |v, w| DiffTwist { v, w };
    let rows = [
        ("v NaN", twist(f64::NAN, 0.0), &p),
        ("v +inf", twist(f64::INFINITY, 0.0), &p),
        ("v -inf", twist(f64::NEG_INFINITY, 0.0), &p),
        ("w NaN", twist(0.2, f64::NAN), &p),
        ("w +inf", twist(0.2, f64::INFINITY), &p),
        ("v 1e300", twist(1e300, 0.0), &p),
        ("v 1e6", twist(1e6, 0.0), &p),
        ("a sample of 1e308 s", twist(2.0, 0.0), &long),
    ];
    for (what, cmd, p) in rows {
        let b = Bounded::new(None);
        let out = guard(cmd, Pose2::default(), Some(&crop), 0, &[], &b, p);
        assert_eq!(out, STOPPED, "{what}");
        assert_eq!(b.steps.get(), 0, "{what} was swept");
    }
}

/// An ordinary sweep is admitted in a bounded number of steps, and a box's sweep is stepped once
/// for its bounds and once to judge it, between samples only near a cell.
#[test]
fn a_box_sweep_is_stepped_once_for_its_bounds_and_once_to_judge_it() {
    let crop = free_crop();
    let p = GuardParams::default();
    // An ordinary sweep is untouched.
    let b = Bounded::new(None);
    let cmd = DiffTwist { v: 0.2, w: 0.0 };
    let out = guard(cmd, Pose2::default(), Some(&crop), 0, &[], &b, &p);
    assert_eq!(out, (cmd, Verdict::Admit));
    assert!((1..1000).contains(&b.steps.get()), "{}", b.steps.get());
    // A box steps each sample once for the sweep's bounds and once to judge it; it is
    // judged between samples only where an occupied cell is in reach.
    let fine = Grid::new(-1.0, -1.0, 0.005, 400, 400, 0u8);
    let mut g = Grid::new(-6.0, -6.0, 0.05, 240, 240, -10i8);
    g.data[115 * 240 + 141] = 54;
    let box_cost = CostParams {
        footprint: crate::footprint::REFERENCE_BOX,
        ..CostParams::default()
    };
    let near = costmap(&g, &box_cost);
    // A cell 0.775 m ahead: at 1.5 times the twist the sixth (last) sample's nose covers it,
    // while at the fifth it is past one sample's modelled travel (0.0485 m) of the nose.
    let mut g = Grid::new(-6.0, -6.0, 0.05, 240, 240, -10i8);
    g.data[120 * 240 + 135] = 54;
    let ahead = costmap(&g, &box_cost);
    enum Want {
        /// Admitted, each sample stepped once for the bounds and once to judge it.
        Admit,
        /// Not stopped, judged between samples near the cell.
        Between,
        Collision,
    }
    // What, stop time, command, crop, the base's twist scale, verdict.
    type Row<'a> = (&'a str, f64, DiffTwist, &'a Grid<u8>, f64, Want);
    let rows: [Row; 5] = [
        (
            "8006 samples, a free crop",
            400.0,
            DiffTwist { v: 1.0, w: 0.0 },
            &crop,
            1.0,
            Want::Admit,
        ),
        (
            "76 poses a sample wanted at 5 mm",
            7.5,
            DiffTwist { v: 1.5, w: 0.8 },
            &fine,
            1.0,
            Want::Admit,
        ),
        (
            "7 poses a sample, a free crop",
            3.0,
            DiffTwist { v: 1.5, w: 0.3 },
            &crop,
            1.0,
            Want::Admit,
        ),
        (
            "a cell 8 mm outside the corner's path",
            3.0,
            DiffTwist { v: 1.5, w: 0.3 },
            &near,
            1.0,
            Want::Between,
        ),
        (
            "a base 1.5 times faster than its twist, onto a cell at its last sample",
            0.0,
            DiffTwist { v: 0.97, w: 0.0 },
            &ahead,
            1.5,
            Want::Collision,
        ),
    ];
    for (what, stop_s, cmd, crop, scale, want) in rows {
        let circle = Bounded {
            scale,
            ..Bounded::new(Some(stop_s))
        };
        // Run only to count the circle's base steps; its verdict is not this row's question.
        let _ = guard(cmd, Pose2::default(), Some(crop), 0, &[], &circle, &p);
        let n = circle.steps.get();
        let b = Bounded {
            scale,
            ..Bounded::new(Some(stop_s))
        };
        let out = guard(cmd, Pose2::default(), Some(crop), 0, &[], &b, &boxed());
        let steps = b.steps.get();
        match want {
            Want::Admit => {
                assert_eq!(out, (cmd, Verdict::Admit), "{what}");
                assert_eq!(steps, 2 * n, "{what}: n {n}");
            }
            Want::Between => assert!(
                !matches!(out.1, Verdict::Stopped(_)) && 2 * n < steps && steps < 7 * n,
                "{what}: {out:?}, {steps} steps, n {n}"
            ),
            Want::Collision => assert_eq!(
                out,
                (DiffTwist::ZERO, Verdict::Stopped(StopReason::Collision)),
                "{what}"
            ),
        }
    }
}

/// A cell the outline passes over between two samples stops the command as surely as one a
/// sample lands on: the default sweep finds what a 1 ms one finds.
/// A base at 1.5 m/s braking at 0.5 m/s²: a long sweep, past the pose cap on fine crops.
fn fast_limits() -> Limits {
    Limits {
        v_max: 1.5,
        w_max: 0.8,
        a_lin: 0.5,
        a_ang: 3.0,
    }
}

/// Free logits, 2 m square at 5 mm cells, from (-1, -1).
fn free_5mm() -> Grid<i8> {
    Grid::new(-1.0, -1.0, 0.005, 400, 400, -10i8)
}

#[test]
fn a_box_sweep_finds_what_a_1_ms_sweep_finds() {
    let footprint = crate::footprint::REFERENCE_BOX;
    let b = DiffDriveBase {
        limits: fast_limits(),
    };
    let coarse = GuardParams {
        footprint,
        ..GuardParams::default()
    };
    let fine = GuardParams {
        sample_s: 0.001,
        ..coarse
    };
    let cp = CostParams {
        footprint,
        ..CostParams::default()
    };
    let cases: [(f64, (usize, usize), bool, &str); 12] = [
        (
            0.3,
            (140, 115),
            true,
            "the outer front corner passes over it in 20 ms",
        ),
        (0.3, (160, 121), true, "the same, 15 ms"),
        (0.3, (174, 128), true, "the same, 15 ms"),
        (0.3, (183, 134), true, "the same, 15 ms"),
        (
            0.3,
            (118, 117),
            true,
            "under the rear at the start, the arc slides it sideways",
        ),
        (0.3, (118, 118), true, "the same"),
        (0.3, (118, 120), true, "the same"),
        (0.3, (118, 121), true, "the same"),
        (0.3, (140, 120), true, "dead ahead"),
        (0.3, (141, 115), false, "8 mm outside the corner's path"),
        (0.3, (116, 119), false, "behind the rear edge"),
        (
            0.0,
            (118, 117),
            false,
            "straight off a cell under the rear: leaving",
        ),
    ];
    // One sample of 32 poses, the outline grown by the rest of each step: it may stop more,
    // never less.
    let capped = GuardParams {
        sample_s: 3.3,
        ..coarse
    };
    let collides = |v: Verdict| matches!(v, Verdict::Stopped(StopReason::Collision));
    let mut wrong = Vec::new();
    // The same physical cell on a 2.5 cm grid whose centres fall on the 5 cm grid's.
    for (grid, origin, res, (gw, gh)) in [
        ("5 cm", -6.0, 0.05, (240, 240)),
        ("2.5 cm", -1.0125, 0.025, (220, 160)),
    ] {
        for (w, (ix, iy), stops, what) in cases {
            let (x, y) = (
                -6.0 + (ix as f64 + 0.5) * 0.05,
                -6.0 + (iy as f64 + 0.5) * 0.05,
            );
            let mut g = Grid::new(origin, origin, res, gw, gh, -10i8);
            let (jx, jy) = g.cell_of(x, y).unwrap();
            g.data[jy * gw + jx] = 54;
            let crop = costmap(&g, &cp);
            let cmd = DiffTwist { v: 1.5, w };
            let judge =
                |p: &GuardParams| guard(cmd, Pose2::default(), Some(&crop), 0, &[], &b, p).1;
            let (f, c) = (judge(&fine), judge(&coarse));
            if collides(f) != stops || collides(c) != stops {
                wrong.push(format!(
                    "{grid}, {what}: cell ({ix}, {iy}) w {w}: fine {f:?}, default {c:?}"
                ));
            }
            if grid == "5 cm" && stops && !collides(judge(&capped)) {
                wrong.push(format!(
                    "{grid}, {what}: cell ({ix}, {iy}) w {w}: capped {:?}",
                    judge(&capped)
                ));
            }
        }
    }
    // On a 5 mm crop a quarter cell at 1 m/s takes 40 poses a sample: past the cap. A cell
    // under the rear corner at the start may be driven off, never deeper.
    let mut g = free_5mm();
    let (jx, jy) = g.cell_of(-0.1, -0.3).unwrap();
    g.data[jy * 400 + jx] = 54;
    let crop = costmap(&g, &cp);
    for (v, stops, what) in [
        (1.0, false, "driving off it"),
        (-1.0, true, "backing onto it"),
    ] {
        let cmd = DiffTwist { v, w: 0.0 };
        let out = guard(cmd, Pose2::default(), Some(&crop), 0, &[], &b, &coarse).1;
        if collides(out) != stops {
            wrong.push(format!("5 mm, under the rear corner, {what}: {out:?}"));
        }
    }
    // Past the cap on a 5 mm crop. Pressed 7.5 mm into a wall along the left side, a slide
    // along it is the band rule's; an arc into it is not. A cell 0.05 mm under the left side
    // leaves it almost tangentially on an arc away, and is still within the grown outline
    // a period later; the other arc closes the side on it.
    let mut wall = free_5mm();
    for iy in 0..400 {
        if (0.305..0.45).contains(&wall.center(0, iy).1) {
            wall.data[iy * 400..(iy + 1) * 400].fill(54);
        }
    }
    let mut graze = Grid::new(-1.0, -0.98755, 0.005, 400, 400, -10i8);
    let (jx, jy) = graze.cell_of(0.0025, 0.31495).unwrap();
    graze.data[jy * 400 + jx] = 54;
    // A cell 0.7 mm inside the rear edge is driven off; the outer front corner would pass over
    // (1.025, -0.225) (row 1). In contact past the cap, the box is slowed (by 32/4336) until
    // its sweep fits 32 poses a sample: the slowed sweep stops before that cell, so Slowed.
    let mut clip = Grid::new(-1.0025, -0.6025, 0.005, 460, 200, -10i8);
    for (x, y) in [(-0.110, 0.0), (1.025, -0.225)] {
        let (jx, jy) = clip.cell_of(x, y).unwrap();
        clip.data[jy * 460 + jx] = 54;
    }
    // At the default period (66 poses wanted) a cell 1.2 mm inside the rear edge is driven
    // off, and the outer front corner brushes a cell 0.5 mm inside its own path for 5 ms
    // about 25 ms in: between two samples, while the box is still on the first.
    let mut brush = Grid::new(-1.00199, -0.59922, 0.005, 460, 200, -10i8);
    for (x, y) in [(-0.10949, -0.00172), (0.39051, -0.31172)] {
        let (jx, jy) = brush.cell_of(x, y).unwrap();
        brush.data[jy * 460 + jx] = 54;
    }
    // Three cells 0.5 mm under the left side (a contact) would leave it on an arc away and come
    // back near the rear 0.14 mm deeper than they started, inside one 0.15 s period. Pressed
    // past the cap, the box is slowed (by 32/1092) until its sweep fits 32 poses a sample: the
    // slowed sweep stops before they come back, so Slowed.
    let mut back = Grid::new(-0.1919, -0.036, 0.001, 600, 400, -10i8);
    for x in [0.1076, 0.1086, 0.1096] {
        let (jx, jy) = back.cell_of(x, 0.3145).unwrap();
        back.data[jy * 600 + jx] = 54;
    }
    let long = GuardParams {
        sample_s: 0.15,
        ..coarse
    };
    // A wall 4.5 mm under the left side ends 0.4 m ahead, and goes on 0.5 mm outside it: once
    // nothing is under the box it has left the wall, so a post ahead is a collision, not a
    // slide.
    let mut post = Grid::new(-1.0, -0.292, 0.005, 1400, 140, -10i8);
    for ix in 0..1400 {
        let x = post.center(ix, 0).0;
        if x >= -0.3 {
            let row = if x <= 0.4 { 120 } else { 121 };
            post.data[row * 1400 + ix] = 54;
        }
    }
    let (jx, _) = post.cell_of(1.2, 0.0).unwrap();
    post.data[120 * 1400 + jx] = 54;
    let rows = [
        (&wall, (1.0, 0.0), &coarse, false, "sliding along a wall"),
        (&wall, (1.0, 0.8), &coarse, true, "arcing into the wall"),
        (
            &graze,
            (1.0, 0.8),
            &coarse,
            false,
            "arcing off a grazed cell",
        ),
        (
            &graze,
            (1.0, -0.8),
            &coarse,
            true,
            "arcing onto the grazed cell",
        ),
        (
            &clip,
            (1.5, 0.3),
            &capped,
            false,
            "driven off a cell, a corner over one, capped",
        ),
        (
            &brush,
            (1.5, 0.3),
            &coarse,
            true,
            "driven off a cell, a corner brushing one",
        ),
        (
            &back,
            (1.5, -0.68),
            &long,
            false,
            "pressed, cells coming back deeper between capped poses",
        ),
        (
            &post,
            (1.5, 0.0),
            &coarse,
            true,
            "off a wall's end onto a post",
        ),
    ];
    for (g, (v, w), p, stops, what) in rows {
        let crop = costmap(g, &cp);
        let out = guard(
            DiffTwist { v, w },
            Pose2::default(),
            Some(&crop),
            0,
            &[],
            &b,
            p,
        );
        // A box in contact is slowed on the arc it asked for, never stopped for being in
        // contact alone, and what it is slowed to is safe under the 1 ms judge.
        let fine = GuardParams {
            sample_s: 0.001,
            ..*p
        };
        let rejudged = guard(out.0, Pose2::default(), Some(&crop), 0, &[], &b, &fine).1;
        if collides(out.1) != stops || (!stops && (out.0.v.abs() >= v.abs() || collides(rejudged)))
        {
            wrong.push(format!("5 mm, {what}: {out:?}, at 1 ms {rejudged:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Poses a sample and the outline's growth: a quarter cell apart up to 32 poses, then 32
/// with the rest of the step grown on. The cells read once a command stay a few thousand.
#[test]
fn a_box_sweep_is_judged_at_up_to_32_poses_a_sample_in_a_bounded_scan() {
    let fp = crate::footprint::REFERENCE_BOX;
    let twist = |v, w| DiffTwist { v, w };
    let parts = [
        // A restart from rest is judged at its samples.
        ((0.04, 0.15), 0.05, (1, 0.0)),
        ((0.3, 0.8), 0.05, (3, 0.0)),
        ((0.3, 0.8), 0.02, (7, 0.0)),
        ((1.5, 0.3), 0.05, (7, 0.0)),
        ((1.5, 0.3), 0.02, (17, 0.0)),
    ];
    for ((v, w), res, want) in parts {
        assert_eq!(
            sweep_parts(twist(v, w), &fp, res, &boxed()),
            Some(want),
            "({v}, {w}) at {res}"
        );
    }
    let (n, grow) = sweep_parts(twist(1.5, 0.8), &fp, 0.005, &boxed()).unwrap();
    assert!(n == 32 && (grow - 0.001683).abs() < 1e-6, "{n} {grow}");
    let fast = fast_limits();
    let scans = [
        (Limits::default(), (0.3, 0.8), 0.05, 700),
        (Limits::default(), (0.3, 0.8), 0.02, 4_000),
        (fast, (1.5, 0.3), 0.05, 8_500),
        (fast, (1.5, 0.3), 0.02, 50_000),
    ];
    for (limits, (v, w), res, most) in scans {
        let (b, cmd, p) = (DiffDriveBase { limits }, twist(v, w), boxed());
        let side = (12.0 / res) as usize;
        let all = Grid::new(-6.0, -6.0, res, side, side, crate::costmap::LETHAL);
        let n = sweep_samples(cmd, &b, &p).unwrap();
        let (_, grow) = sweep_parts(cmd, &fp, res, &p).unwrap();
        let pad = fp.circumscribed_m() + 2.0 * near_reach(cmd, &fp, grow, &p);
        let read = lethal_in(&all, sweep_box(cmd, Pose2::default(), n, &b, &p, pad)).len();
        assert!(read <= most, "({v}, {w}) at {res}: {read} cells");
    }
}

/// The cost of one box guard call in the sweep: median and p95 of 200 calls, each after 20
/// warm ones. Run with `--ignored --nocapture` in release.
#[test]
#[ignore]
fn time_one_guard_call() {
    use std::hint::black_box;
    use std::time::Instant;
    let footprint = crate::footprint::REFERENCE_BOX;
    let cp = CostParams {
        footprint,
        ..CostParams::default()
    };
    let p = GuardParams {
        footprint,
        ..GuardParams::default()
    };
    let fast = fast_limits();
    let free: fn(f64, f64) -> bool = |_, _| false;
    let tunnel: fn(f64, f64) -> bool = |_, y| 0.36 <= y.abs() && y.abs() <= 0.42;
    // Pressed into a wall along the left side: past the cap on 5 mm, every quarter-cell pose.
    let wall: fn(f64, f64) -> bool = |_, y| (0.305..0.45).contains(&y);
    let rows = [
        (
            "default-5cm",
            6.0,
            0.05,
            Limits::default(),
            (0.3, 0.8),
            free,
        ),
        (
            "default-2cm",
            6.0,
            0.02,
            Limits::default(),
            (0.3, 0.8),
            free,
        ),
        ("fast-5cm", 12.0, 0.05, fast, (1.5, 0.3), free),
        ("fast-2cm", 12.0, 0.02, fast, (1.5, 0.3), free),
        ("tunnel-2cm", 12.0, 0.02, fast, (1.5, 0.0), tunnel),
        ("pressed-5mm", 12.0, 0.005, fast, (1.5, 0.0), wall),
        ("pressed-2cm", 12.0, 0.02, fast, (1.5, 0.0), wall),
    ];
    for (name, side, res, limits, (v, w), occupied) in rows {
        let crop = costmap(&crate::sim::room_where(side, res, occupied), &cp);
        let b = DiffDriveBase { limits };
        let cmd = DiffTwist { v, w };
        let call = || {
            guard(
                black_box(cmd),
                black_box(Pose2::default()),
                Some(black_box(&crop)),
                0,
                &[],
                &b,
                &p,
            )
        };
        for _ in 0..20 {
            black_box(call());
        }
        let mut us: Vec<f64> = (0..200)
            .map(|_| {
                let t = Instant::now();
                let out = black_box(call());
                let dt = t.elapsed().as_secs_f64() * 1e6;
                assert!(!matches!(out.1, Verdict::Stopped(_)), "{name}: {out:?}");
                dt
            })
            .collect();
        us.sort_by(f64::total_cmp);
        println!("{name}: median {:.1} us, p95 {:.1} us", us[100], us[190]);
    }
}

/// A keep-out with a NaN or infinite field, or a radius that is not positive, contains no
/// point, so it would be ignored.
#[test]
fn a_pose_or_keepout_that_cannot_be_swept_is_stopped_and_a_zero_twist_still_passes() {
    let crop = free_crop();
    let p = GuardParams::default();
    let disc = |x, r| Circle { x, y: 0.0, r };
    let cases = [
        (
            Pose2 {
                x_m: f64::NAN,
                ..Pose2::default()
            },
            None,
        ),
        (
            Pose2 {
                theta_rad: f64::NAN,
                ..Pose2::default()
            },
            None,
        ),
        (
            Pose2 {
                x_m: f64::INFINITY,
                ..Pose2::default()
            },
            None,
        ),
        (Pose2::default(), Some(disc(f64::NAN, 0.5))),
        (Pose2::default(), Some(disc(f64::INFINITY, 0.5))),
        (Pose2::default(), Some(disc(1.0, -0.5))),
        (Pose2::default(), Some(disc(1.0, 0.0))),
    ];
    for (pose, keepout) in cases {
        let keepouts: Vec<Circle> = keepout.into_iter().collect();
        let b = Bounded::new(None);
        let cmd = DiffTwist { v: 0.2, w: 0.0 };
        let out = guard(cmd, pose, Some(&crop), 0, &keepouts, &b, &p);
        assert_eq!(out, STOPPED, "{pose:?} {keepouts:?}");
        let out = guard(DiffTwist::ZERO, pose, Some(&crop), 0, &keepouts, &b, &p);
        let zero = (DiffTwist::ZERO, Verdict::Admit);
        assert_eq!(out, zero, "{pose:?} {keepouts:?}");
    }
}

#[test]
fn a_stop_time_that_is_not_finite_or_is_negative_is_stopped() {
    let crop = free_crop();
    let cmd = DiffTwist { v: 0.2, w: 0.0 };
    let at = |b: &Bounded, p: &GuardParams| guard(cmd, Pose2::default(), Some(&crop), 0, &[], b, p);
    for stop_s in [f64::INFINITY, f64::NAN] {
        let b = Bounded::new(Some(stop_s));
        assert_eq!(
            at(&b, &GuardParams::default()),
            STOPPED,
            "stop time {stop_s}"
        );
    }
    // A sample period or extra horizon that is not real: rows of
    // `guard_params_refuse_a_set_the_sweep_cannot_use`.
    // A negative acceleration gives a term `max` drops: the sweep would cover the
    // extra horizon alone (0.09 m at 0.3 m/s), short of the ring 0.13 m ahead.
    let wall = crop_with_wall_at(0.55);
    let limits = |a_lin, a_ang| Limits {
        a_lin,
        a_ang,
        ..Limits::default()
    };
    let (fwd, spin) = (DiffTwist { v: 0.3, w: 0.0 }, DiffTwist { v: 0.0, w: 0.5 });
    let cases = [(limits(-0.8, 3.0), fwd), (limits(0.8, -3.0), spin)];
    for (limits, cmd) in cases {
        let b = DiffDriveBase { limits };
        let p = GuardParams::default();
        let out = guard(cmd, Pose2::default(), Some(&wall), 0, &[], &b, &p);
        assert_eq!(out, STOPPED, "{limits:?} {cmd:?}");
    }
    // Any base's negative stop time, not only the differential drive's.
    let b = Bounded::new(Some(-1.0));
    let out = guard(
        fwd,
        Pose2::default(),
        Some(&wall),
        0,
        &[],
        &b,
        &GuardParams::default(),
    );
    assert_eq!(out, STOPPED, "a negative stop time");
}

#[test]
fn guard_params_refuse_a_set_the_sweep_cannot_use() {
    assert_eq!(GuardParams::default().validate(), Ok(()));
    let bad = [
        GuardParams {
            sample_s: 0.0,
            ..GuardParams::default()
        },
        GuardParams {
            sample_s: f64::NAN,
            ..GuardParams::default()
        },
        GuardParams {
            sample_s: f64::INFINITY,
            ..GuardParams::default()
        },
        GuardParams {
            extra_horizon_s: -0.1,
            ..GuardParams::default()
        },
        GuardParams {
            extra_horizon_s: f64::NAN,
            ..GuardParams::default()
        },
        GuardParams {
            slow_min_frac: 1.5,
            ..GuardParams::default()
        },
        GuardParams {
            slow_min_frac: f64::NAN,
            ..GuardParams::default()
        },
        GuardParams {
            footprint: Footprint::Circle { radius_m: -1.0 },
            ..GuardParams::default()
        },
        GuardParams {
            sample_s: -0.05,
            ..GuardParams::default()
        },
        GuardParams {
            extra_horizon_s: -1.0,
            ..GuardParams::default()
        },
        GuardParams {
            slow_min_frac: -0.5,
            ..GuardParams::default()
        },
    ];
    // Unchecked, every one of them stops the base: none is swept with.
    let crop = free_crop();
    let cmd = DiffTwist { v: 0.2, w: 0.0 };
    for p in bad {
        assert!(p.validate().is_err(), "{p:?}");
        let out = guard(cmd, Pose2::default(), Some(&crop), 0, &[], &base(), &p);
        assert_eq!(out, STOPPED, "{p:?}");
    }
    // A negative period sampled one step behind the base and admitted a drive into a wall
    // ahead; a negative slow-down sent a base backing off a wall forward into it, unswept.
    let wall = crop_with_wall_at(0.55);
    let backwards = GuardParams {
        sample_s: -0.05,
        ..GuardParams::default()
    };
    let fwd = DiffTwist { v: 0.3, w: 0.0 };
    let out = guard(
        fwd,
        Pose2::default(),
        Some(&wall),
        0,
        &[],
        &base(),
        &backwards,
    );
    assert_eq!(out, STOPPED);
    let reversing = GuardParams {
        slow_min_frac: -0.5,
        ..GuardParams::default()
    };
    let back_off = DiffTwist { v: -0.2, w: 0.0 };
    let near = crop_with_wall_at(0.40);
    let out = guard(
        back_off,
        Pose2::default(),
        Some(&near),
        0,
        &[],
        &base(),
        &reversing,
    );
    assert_eq!(out, STOPPED);
}

#[test]
fn a_turn_target_that_is_not_finite_is_no_target() {
    use crate::footprint::REFERENCE_BOX;
    let cost = CostParams {
        footprint: REFERENCE_BOX,
        ..CostParams::default()
    };
    let crop = costmap(
        &crate::sim::room(6.0, 0.05, &[(0.40, 0.0, 0.45, 0.05)]),
        &cost,
    );
    let p = GuardParams {
        footprint: REFERENCE_BOX,
        ..GuardParams::default()
    };
    let cmd = DiffTwist { v: 0.0, w: 0.5 };
    let at = |turn_to| {
        let b = Bounded::new(None);
        guard_aimed(
            Aimed { cmd, turn_to },
            Pose2::default(),
            Some(&crop),
            0,
            &[],
            &b,
            &p,
        )
        .1
    };
    assert_eq!(at(None), Verdict::Stopped(StopReason::TurnBlocked));
    assert_eq!(
        at(Some(0.05)),
        Verdict::Admit,
        "a short trim is judged on its arc"
    );
    for to in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            at(Some(to)),
            Verdict::Stopped(StopReason::TurnBlocked),
            "turn_to {to}"
        );
    }
}

/// A body 0.705 m by 0.584 m, most of it behind the axle, padded.
const TAIL: Footprint = Footprint::Rect {
    x_min_m: -0.528,
    x_max_m: 0.247,
    y_min_m: -0.327,
    y_max_m: 0.327,
};

/// A 4 m crop whose cells split at 0.32 and 0.37 m left of the origin, occupied where `seen` is,
/// and `seen` by its cells.
fn seen_crop(fp: Footprint, seen: &[(f64, f64)]) -> (Grid<u8>, Points) {
    let mut g = Grid::new(-2.0, -2.03, 0.05, 80, 80, -10i8);
    for &(x, y) in seen {
        let (ix, iy) = g.cell_of(x, y).unwrap();
        g.data[iy * 80 + ix] = 54;
    }
    let params = CostParams {
        footprint: fp,
        ..CostParams::default()
    };
    let points = Points::new(&g, seen.iter().copied());
    (costmap(&g, &params), points)
}

/// The faces of a wall 0.1 m thick across the way at x 0.6, seen every 5 mm, with a gap from
/// y -0.365 to 0.365.
fn seen_gap() -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for side in [-1.0, 1.0] {
        for k in 0..200 {
            let y = side * (0.365 + 0.005 * f64::from(k));
            out.extend([(0.6, y), (0.7, y)]);
        }
        out.extend((0..=20).map(|k| (0.6 + 0.005 * f64::from(k), side * 0.365)));
    }
    out
}

fn guard_seen(
    fp: Footprint,
    aimed: Aimed,
    pose: Pose2,
    crop: &Grid<u8>,
    points: Option<&Points>,
) -> (DiffTwist, Verdict) {
    let p = GuardParams {
        footprint: fp,
        ..GuardParams::default()
    };
    let areas = Areas {
        points,
        ..Areas::default()
    };
    guard_zoned(aimed, pose, Some(crop), 0, areas, &base(), &p)
}

/// Closed loop at 0.05 s: where `cmd` carries a [`TAIL`] base in 20 s, or until it is held.
fn drive_seen(cmd: DiffTwist, mut pose: Pose2, crop: &Grid<u8>, points: Option<&Points>) -> Pose2 {
    let aimed = Aimed { cmd, turn_to: None };
    for _ in 0..400 {
        let (out, _) = guard_seen(TAIL, aimed, pose, crop, points);
        if out.is_zero() {
            break;
        }
        pose = base().step(pose, out, 0.05);
    }
    pose
}

fn under(fp: Footprint, q: Pose2, points: &[(f64, f64)]) -> bool {
    let cells: Vec<Cell> = points.iter().map(|&(x, y)| (0, x, y)).collect();
    fp.holds_any(&cells, q.x_m, q.y_m, q.theta_rad, 0.0)
}

/// The corner of a jamb 3 cm nearer than its cell's centre, driven at: held before the corner is
/// under the box, where the cell alone lets it come 2 cm under and more.
#[test]
fn a_point_nearer_than_its_cells_centre_stops() {
    let jamb = [(1.025 - 0.0212, 0.995 - 0.0212)];
    let (crop, points) = seen_crop(TAIL, &jamb);
    let start = Pose2 {
        x_m: 0.75,
        y_m: 0.72,
        theta_rad: std::f64::consts::FRAC_PI_4,
    };
    let fwd = DiffTwist { v: 0.02, w: 0.0 };
    let q = drive_seen(fwd, start, &crop, Some(&points));
    assert!(q.x_m > 0.8 && !under(TAIL, q, &jamb), "{q:?}");
    let q = drive_seen(fwd, start, &crop, None);
    assert!(under(TAIL.grown(-0.02), q, &jamb), "{q:?}");
}

/// Through a gap of 0.73 m, 2.5 cm off its middle: the box passes the wall as seen with 1 cm to
/// spare, and one of its cells has the centre 7 mm under the side.
#[test]
fn a_gap_the_points_leave_open_is_passed_where_its_cells_stop() {
    let wall = seen_gap();
    let (crop, points) = seen_crop(TAIL, &wall);
    let start = Pose2 {
        y_m: 0.025,
        ..Pose2::default()
    };
    let fwd = DiffTwist { v: 0.2, w: 0.0 };
    let q = drive_seen(fwd, start, &crop, Some(&points));
    assert!(q.x_m > 1.25, "the tail is past the wall: {q:?}");
    let q = drive_seen(fwd, start, &crop, None);
    assert!(q.x_m < 0.4, "before the wall: {q:?}");
    // A trim between the jambs is judged the same way.
    let inside = Pose2 { x_m: 0.7, ..start };
    let trim = Aimed {
        cmd: DiffTwist { v: 0.0, w: 0.2 },
        turn_to: Some(0.01),
    };
    let blocked = Verdict::Stopped(StopReason::TurnBlocked);
    let v = guard_seen(TAIL, trim, inside, &crop, Some(&points)).1;
    assert_ne!(v, blocked);
    assert_eq!(guard_seen(TAIL, trim, inside, &crop, None).1, blocked);
}

/// A leg 2 cm thick beside the jamb, in a cell that the wall marks too: seen, it stops the box,
/// which passes the wall and the cell's centre.
#[test]
fn a_thin_leg_in_a_walls_cell_stops() {
    let mut seen = seen_gap();
    let fwd = DiffTwist { v: 0.2, w: 0.0 };
    let start = Pose2::default();
    let (crop, points) = seen_crop(TAIL, &seen);
    assert!(drive_seen(fwd, start, &crop, Some(&points)).x_m > 1.25);
    let leg = [(0.64, 0.322), (0.65, 0.322), (0.65, 0.342), (0.64, 0.342)];
    seen.extend(leg);
    let (with_leg, points) = seen_crop(TAIL, &seen);
    assert_eq!(with_leg, crop, "the wall marks its cell already");
    let q = drive_seen(fwd, start, &with_leg, Some(&points));
    assert!(q.x_m < 0.4 && !under(TAIL, q, &leg), "{q:?}");
    assert!(drive_seen(fwd, start, &with_leg, None).x_m > 1.25);
}

/// A point in a cell the crop calls free, forbidden or has not at all blocks a box and a circle;
/// one that is not finite is none; and points by another crop's cells stop the base.
#[test]
fn a_point_blocks_whatever_its_cell_says() {
    let fwd = Aimed {
        cmd: DiffTwist { v: 0.2, w: 0.0 },
        turn_to: None,
    };
    let collision = Verdict::Stopped(StopReason::Collision);
    let free = Grid::new(-2.0, -2.03, 0.05, 80, 80, 0u8);
    let circle = Footprint::Circle { radius_m: 0.3 };
    for fp in [TAIL, REFERENCE_BOX, circle] {
        let nose = fp.bounds().map_or(fp.circumscribed_m(), |b| b[1]);
        let at = Pose2::default();
        let run = |crop: &Grid<u8>, at: Pose2, seen: &[(f64, f64)]| {
            let points = Points::new(crop, seen.iter().copied());
            guard_seen(fp, fwd, at, crop, Some(&points)).1
        };
        let ahead = (nose + 0.05, 0.0);
        assert_eq!(run(&free, at, &[ahead]), collision, "{fp:?}");
        assert_eq!(run(&free, at, &[(f64::INFINITY, 0.0)]), Verdict::Admit);
        let mut unseen = free.clone();
        let (ix, iy) = unseen.cell_of(ahead.0, ahead.1).unwrap();
        unseen.data[iy * 80 + ix] = crate::costmap::NO_INFORMATION;
        assert_eq!(run(&unseen, at, &[ahead]), collision, "{fp:?}");
        // The nose just inside the crop, the point 1 cm past its edge.
        let edge = Pose2 {
            x_m: 1.99 - nose,
            ..at
        };
        assert_eq!(run(&free, edge, &[]), Verdict::Admit, "{fp:?}");
        assert_eq!(run(&free, edge, &[(2.01, 0.0)]), collision, "{fp:?}");
        let moved = Grid::new(-2.05, -2.03, 0.05, 80, 80, 0u8);
        let points = Points::new(&moved, []);
        assert_eq!(guard_seen(fp, fwd, at, &free, Some(&points)), STOPPED);
    }
}

/// With a point under the nose the box may back off it and go no further onto it, whether its
/// cell's centre is under the nose too, is not, or there is no cell.
#[test]
fn a_box_on_a_point_may_only_leave_it() {
    let free = Grid::new(-2.0, -2.03, 0.05, 80, 80, 0u8);
    let nose = 0.247;
    // The centres of the points' cells are at 0.225, 0.275 and past the crop's edge.
    for (x, point) in [(0.0, 0.24), (0.0201, 0.2501), (2.02 - nose, 2.01)] {
        let at = Pose2 {
            x_m: x,
            ..Pose2::default()
        };
        assert!(under(TAIL, at, &[(point, 0.0)]));
        let points = Points::new(&free, [(point, 0.0)]);
        let run = |v: f64| {
            let cmd = DiffTwist { v, w: 0.0 };
            guard_seen(TAIL, Aimed { cmd, turn_to: None }, at, &free, Some(&points)).1
        };
        assert_eq!(run(0.005), Verdict::Stopped(StopReason::Collision), "{x}");
        assert_eq!(run(-0.1), Verdict::Slowed, "{x}");
    }
    // On a point at its side it drives on, but not onto another, on the crop or off it.
    let cmd = DiffTwist { v: 0.1, w: 0.0 };
    for x in [0.0, 1.99 - nose] {
        let at = Pose2 {
            x_m: x,
            ..Pose2::default()
        };
        let (side, ahead) = ((x, 0.325), (x + nose + 0.02, 0.0));
        let run = |seen: &[(f64, f64)]| {
            let points = Points::new(&free, seen.iter().copied());
            guard_seen(TAIL, Aimed { cmd, turn_to: None }, at, &free, Some(&points)).1
        };
        assert_eq!(run(&[side]), Verdict::Slowed, "{x}");
        assert_eq!(
            run(&[side, ahead]),
            Verdict::Stopped(StopReason::Collision),
            "{x}"
        );
    }
}

/// Random twists among random cells: an index of no points judges every one as no index does.
#[test]
fn no_points_change_nothing() {
    let mut rnd = Noise::new(3);
    let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
    let (mut held, mut moved) = (0, 0);
    for fp in [TAIL, REFERENCE_BOX, Footprint::Circle { radius_m: 0.3 }] {
        for _ in 0..60 {
            let cells: Vec<_> = (0..6).map(|_| (draw(-0.9, 0.9), draw(-0.9, 0.9))).collect();
            let crop = seen_crop(fp, &cells).0;
            let none = Points::new(&crop, []);
            for _ in 0..20 {
                let at = Pose2 {
                    x_m: draw(-0.3, 0.3),
                    y_m: draw(-0.3, 0.3),
                    theta_rad: draw(-3.0, 3.0),
                };
                let spins = draw(0.0, 1.0) < 0.3;
                let cmd = DiffTwist {
                    v: if spins { 0.0 } else { draw(-0.3, 0.3) },
                    w: draw(-0.6, 0.6),
                };
                let to = at.theta_rad + draw(0.0, 0.6).copysign(cmd.w);
                let aimed = Aimed {
                    cmd,
                    turn_to: spins.then_some(to),
                };
                let out = guard_seen(fp, aimed, at, &crop, None);
                assert_eq!(guard_seen(fp, aimed, at, &crop, Some(&none)), out);
                if stopped(out.1) {
                    held += 1;
                } else {
                    moved += 1;
                }
            }
        }
    }
    assert!(held > 500 && moved > 500, "{held} held, {moved} not");
}

/// A hull 7 mm on something with the flank of its tail, 4 cm inside the box round it, turns away from
/// it either way and does not back onto it. One that is as deep under the nose's cut leaves backwards.
#[test]
fn a_hull_turns_away_from_what_its_cut_side_is_on() {
    let run = |(x, y): (f64, f64), v: f64, w: f64| {
        assert!(under(TEST_HULL, Pose2::default(), &[(x, y)]));
        // One cell, its centre there.
        let mut crop = Grid::new(x - 2.025, y - 2.025, 0.05, 81, 81, 0u8);
        crop.data[40 * 81 + 40] = crate::costmap::LETHAL;
        let cmd = DiffTwist { v, w };
        let aimed = Aimed { cmd, turn_to: None };
        guard_seen(TEST_HULL, aimed, Pose2::default(), &crop, None).1
    };
    let collision = Verdict::Stopped(StopReason::Collision);
    for side in [-1.0, 1.0] {
        let tail = (-0.40, side * 0.24);
        let nose = (0.13, side * 0.23);
        for w in [-0.1, 0.0, 0.1] {
            assert!(!stopped(run(tail, 0.1, w)), "{side} {w}");
            assert_eq!(run(tail, -0.1, w), collision, "{side} {w}");
            assert!(!stopped(run(nose, -0.1, w)), "{side} {w}");
            assert_eq!(run(nose, 0.1, w), collision, "{side} {w}");
        }
    }
}

/// Random twists of a hull among random points, each kept up until it is held: it never comes to
/// be on one, and it moves where the box round it does not.
#[test]
fn a_hull_never_comes_onto_what_is_seen() {
    let mut rnd = Noise::new(5);
    let mut draw = |lo: f64, hi: f64| lo + (hi - lo) * rnd.uniform();
    let free = Grid::new(-2.0, -2.03, 0.05, 80, 80, 0u8);
    let (mut held, mut hull_only) = (0, 0);
    for _ in 0..300 {
        let seen: Vec<_> = (0..4).map(|_| (draw(-0.9, 0.9), draw(-0.9, 0.9))).collect();
        let mut at = Pose2::default();
        if under(TEST_HULL, at, &seen) {
            continue;
        }
        let points = Points::new(&free, seen.iter().copied());
        let cmd = DiffTwist {
            v: draw(-0.2, 0.2),
            w: draw(-0.6, 0.6),
        };
        let aimed = Aimed { cmd, turn_to: None };
        let guarded = |fp, at| guard_seen(fp, aimed, at, &free, Some(&points)).0;
        let boxed_moves = !guarded(TEST_HULL.boxed(), at).is_zero();
        for step in 0..60 {
            let out = guarded(TEST_HULL, at);
            if out.is_zero() {
                held += 1;
                break;
            }
            hull_only += usize::from(step == 0 && !boxed_moves);
            at = base().step(at, out, 0.05);
            assert!(!under(TEST_HULL, at, &seen), "{at:?} {seen:?}");
        }
    }
    assert!(held > 50 && hull_only > 10, "{held} held, {hull_only}");
}
