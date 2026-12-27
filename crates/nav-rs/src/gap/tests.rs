use super::*;
use crate::follow::{Base, DiffDriveBase, Limits};

const BOX: Footprint = Footprint::Rect {
    x_min_m: -0.493,
    x_max_m: 0.212,
    y_min_m: -0.292,
    y_max_m: 0.292,
};
const V: f64 = 0.08;
const DT_S: f64 = 0.1;

/// Two jambs 0.12 m deep, `width` apart and centred on `y`, with a wall to either side, a point
/// every 2 cm and each up to 2 mm off.
fn door(x: f64, y: f64, width: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for side in [-1.0, 1.0] {
        for i in 0..=6 {
            out.push((x + 0.02 * i as f64, y + side * width / 2.0));
        }
        for i in 1..=20 {
            let left = y + side * (width / 2.0 + 0.02 * i as f64);
            out.extend([(x, left), (x + 0.12, left)]);
        }
    }
    for (i, p) in out.iter_mut().enumerate() {
        p.0 += 0.001 * ((i * 7 % 5) as f64 - 2.0);
        p.1 += 0.001 * ((i * 11 % 5) as f64 - 2.0);
    }
    out
}

/// Drives a base that turns by `pull` rad/s on its own to 1 m past `x` 1.2; the least room it had.
fn cross(world: &[(f64, f64)], start: Pose2, pull: f64, learn: bool) -> f64 {
    let base = DiffDriveBase {
        limits: Limits::default(),
    };
    let (mut at, mut drift, mut bend, mut least) = (start, Drift::default(), 0.0, f64::MAX);
    for i in 1..400u64 {
        let back = at.inverse();
        let seen = world.iter().map(|p| back.apply(p.0, p.1));
        let way = steer(seen, &BOX, at, V, bend, &GapParams::default());
        bend = way.bend;
        let off = if learn { drift.rad_s() } else { 0.0 };
        let sent = DiffTwist {
            v: V,
            w: way.w - off,
        };
        drift.note(i * 100_000_000, at.theta_rad, sent);
        let real = DiffTwist {
            w: sent.w + pull,
            ..sent
        };
        at = base.step(at, real, DT_S);
        least = least.min(room(&BOX, at, world));
        if at.x_m > 2.2 {
            return least;
        }
    }
    panic!("not through: {at:?}");
}

#[test]
fn it_centres_itself_in_a_door_of_0_67_m_the_line_misses() {
    // 43 mm a side at most, and the line is 3 cm off the door's middle.
    let world = door(1.2, 0.03, 0.67);
    for start in [[0.0, 0.0, 0.0], [0.0, 0.05, 0.03], [0.0, -0.04, -0.05]] {
        let least = cross(&world, Pose2::from(start), 0.0, true);
        assert!(least > 0.025, "{start:?}: {least}");
    }
}

#[test]
fn a_base_that_pulls_aside_keeps_its_room_by_learning_how_much() {
    let world = door(1.2, 0.0, 0.67);
    for pull in [-0.03, 0.03] {
        let start = Pose2::default();
        let (with, without) = (
            cross(&world, start, pull, true),
            cross(&world, start, pull, false),
        );
        assert!(with > 0.02, "{pull}: {with}");
        assert!(with > without, "{pull}: {with} {without}");
    }
}

#[test]
fn a_door_narrower_than_the_base_has_no_room_on_any_way() {
    let world = door(0.5, 0.0, 0.57);
    let way = steer(world, &BOX, Pose2::default(), V, 0.0, &GapParams::default());
    assert_eq!(way.room_m, 0.0);
}

/// A hull is steered as the box round it: the cut corners are room it does not count on.
#[test]
fn a_hull_goes_through_a_door_as_its_box_does() {
    use crate::footprint::TEST_HULL;
    let world = door(0.5, 0.02, 0.67);
    let ways = [TEST_HULL, TEST_HULL.boxed()].map(|fp| {
        steer(
            world.clone(),
            &fp,
            Pose2::default(),
            V,
            0.0,
            &GapParams::default(),
        )
    });
    assert_eq!(ways[0], ways[1]);
    assert!(ways[0].room_m > 0.0 && ways[0].room_m < ROOM_MAX_M);
}

#[test]
fn with_nothing_near_it_drives_straight_and_a_ray_with_no_return_is_nothing() {
    let rays = [(f64::NAN, 0.0), (f64::INFINITY, 0.1)];
    let way = steer(rays, &BOX, Pose2::default(), V, 0.0, &GapParams::default());
    assert_eq!((way.w, way.room_m), (0.0, ROOM_MAX_M));
}

fn learned(pull: f64, sent: impl Fn(u64) -> DiffTwist) -> f64 {
    let (mut drift, mut yaw) = (Drift::default(), 3.1);
    for i in 1..200u64 {
        let cmd = sent(i);
        drift.note(i * 100_000_000, wrap(yaw), cmd);
        yaw += (cmd.w + pull) * DT_S;
    }
    drift.rad_s()
}

#[test]
fn the_drift_is_what_was_not_asked_for_and_stays_bounded() {
    let straight = |_| DiffTwist { v: V, w: 0.0 };
    let bends = |i: u64| DiffTwist {
        v: V,
        w: if (i / 20).is_multiple_of(2) {
            0.1
        } else {
            -0.1
        },
    };
    assert!((learned(0.03, straight) - 0.03).abs() < 0.002);
    assert!((learned(-0.03, bends) + 0.03).abs() < 0.012);
    assert_eq!(learned(0.5, straight), DRIFT_MAX_RAD_S);
}

#[test]
fn a_turn_on_the_spot_teaches_nothing() {
    assert_eq!(learned(0.05, |_| DiffTwist { v: 0.0, w: 0.2 }), 0.0);
    // Nor do the first moments of a roll.
    let starts = |i: u64| DiffTwist {
        v: if i.is_multiple_of(15) { 0.0 } else { V },
        w: 0.0,
    };
    assert_eq!(learned(0.05, starts), 0.0);
}

#[test]
fn a_set_it_cannot_use_is_refused() {
    assert!(GapParams::default().validate().is_ok());
    for look_m in [0.0, f64::NAN, 6.0] {
        let p = GapParams {
            look_m,
            ..GapParams::default()
        };
        assert!(p.validate().is_err(), "{look_m}");
    }
}
