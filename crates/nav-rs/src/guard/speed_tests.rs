use super::*;
use crate::costmap::{CostParams, costmap};
use crate::test_support::base;
use crate::zones::{MIN_SPEED_LIMIT_MPS, SpeedZone, ZoneError};

fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

fn zones(list: &[(Vec<[f64; 2]>, f64)]) -> SpeedZones {
    let zs = list
        .iter()
        .map(|(polygon, v_max)| SpeedZone {
            polygon: polygon.clone(),
            v_max: *v_max,
        })
        .collect();
    SpeedZones::new(zs, 1).expect("valid zones")
}

fn free_crop() -> Grid<u8> {
    costmap(&crate::sim::room(8.0, 0.05, &[]), &CostParams::default())
}

fn zoned(
    cmd: DiffTwist,
    pose: Pose2,
    crop: &Grid<u8>,
    speed: Option<&SpeedZones>,
) -> (DiffTwist, Verdict) {
    let areas = Areas {
        speed,
        ..Areas::default()
    };
    let aimed = Aimed { cmd, turn_to: None };
    guard_zoned(
        aimed,
        pose,
        Some(crop),
        0,
        areas,
        &base(),
        &GuardParams::default(),
    )
}

/// A fixed xorshift, so a failure reproduces.
struct Draw(u64);
impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn span(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

#[test]
fn with_no_zone_in_reach_the_guard_judges_as_guard_aimed() {
    let mut d = Draw(0x005e_ed0f_2000);
    let far = zones(&[(square(50.0, 50.0, 51.0, 51.0), 0.05)]);
    let empty = SpeedZones::default();
    for i in 0..2000 {
        // Up to three boxes in an 8 m room, moved from case to case.
        let walls: Vec<_> = (0..(i % 4))
            .map(|k| {
                let x = -3.0 + k as f64 * 1.5 + (i % 7) as f64 * 0.1;
                (x, -0.5, x + 0.3, 0.5)
            })
            .collect();
        let crop = costmap(&crate::sim::room(8.0, 0.05, &walls), &CostParams::default());
        let pose = Pose2 {
            x_m: d.span(-3.0, 3.0),
            y_m: d.span(-3.0, 3.0),
            theta_rad: d.span(-3.2, 3.2),
        };
        let cmd = DiffTwist {
            v: d.span(-0.4, 0.4),
            w: d.span(-1.0, 1.0),
        };
        let plain = guard_aimed(
            Aimed { cmd, turn_to: None },
            pose,
            Some(&crop),
            0,
            &[],
            &base(),
            &GuardParams::default(),
        );
        let bits = |o: (DiffTwist, Verdict)| (o.0.v.to_bits(), o.0.w.to_bits(), o.1);
        for speed in [None, Some(&empty), Some(&far)] {
            let z = zoned(cmd, pose, &crop, speed);
            assert_eq!(bits(z), bits(plain), "case {i}: {cmd:?} at {pose:?}");
        }
    }
}

/// Pins that the limit scales `v` and `w` together, so the arc the command drives is kept; a
/// command under the limit and a turn in place pass untouched.
#[test]
fn a_command_in_a_zone_is_limited_on_its_arc_or_passes_untouched() {
    let z = zones(&[(square(-1.0, -1.0, 1.0, 1.0), 0.1)]);
    let crop = free_crop();
    let twist = |v, w| DiffTwist { v, w };
    // What, command, whether it is limited.
    let rows = [
        ("forward left", twist(0.3, 0.2), true),
        ("forward right", twist(0.25, -0.6), true),
        ("backward", twist(-0.3, 0.4), true),
        ("under the limit", twist(0.08, 0.3), false),
        ("a turn in place", twist(0.0, 0.8), false),
    ];
    for (what, cmd, limited) in rows {
        let (out, v) = zoned(cmd, Pose2::default(), &crop, Some(&z));
        if !limited {
            assert_eq!((out, v), (cmd, Verdict::Admit), "{what}: untouched");
            continue;
        }
        assert_eq!(v, Verdict::Limited, "{what} {cmd:?}");
        assert_eq!(out.v.abs(), 0.1, "{what} {cmd:?}: exactly the limit");
        assert_eq!(out.v.signum(), cmd.v.signum(), "{what}: the sign kept");
        assert!(
            (out.w / out.v - cmd.w / cmd.v).abs() < 1e-12,
            "{what} {cmd:?} -> {out:?}: the arc bent"
        );
    }
}

#[test]
fn a_zone_is_seen_from_outside_before_the_centre_enters() {
    let z = zones(&[(square(0.0, -1.0, 2.0, 1.0), 0.1)]);
    let crop = free_crop();
    let fast = DiffTwist { v: 0.3, w: 0.0 };
    // Stop time 0.375 s + 0.3 s at 0.3 m/s sweeps 0.2 m ahead.
    let outside = Pose2 {
        x_m: -0.15,
        ..Pose2::default()
    };
    assert_eq!(z.limit_at(outside.x_m, outside.y_m), None);
    assert_eq!(zoned(fast, outside, &crop, Some(&z)).1, Verdict::Limited);
    let farther = Pose2 {
        x_m: -0.5,
        ..Pose2::default()
    };
    assert_eq!(
        zoned(fast, farther, &crop, Some(&z)),
        (fast, Verdict::Admit)
    );
}

/// Pins that the limit is read along the swept motion, not at the pose alone: the base is
/// already at the zone's limit when it crosses into it.
#[test]
fn the_base_is_at_the_limit_when_it_enters_a_zone() {
    let z = zones(&[(square(0.0, -1.0, 2.0, 1.0), 0.1)]);
    let crop = free_crop();
    let b = base();
    let mut q = Pose2 {
        x_m: -2.0,
        ..Pose2::default()
    };
    let mut first_limited = None;
    let mut entered = false;
    for tick in 0..200 {
        let (cmd, v) = zoned(DiffTwist { v: 0.3, w: 0.0 }, q, &crop, Some(&z));
        if v == Verdict::Limited && first_limited.is_none() {
            assert_eq!(
                z.limit_at(q.x_m, q.y_m),
                None,
                "tick {tick}: already inside"
            );
            first_limited = Some(tick);
        }
        let next = b.step(q, cmd, 0.05);
        if !entered && z.limit_at(next.x_m, next.y_m).is_some() {
            entered = true;
            assert!(
                cmd.v <= 0.1 + 1e-12,
                "tick {tick}: entered the zone at {} m/s",
                cmd.v
            );
        }
        q = next;
    }
    assert!(first_limited.is_some() && entered);
}

#[test]
fn a_stop_and_a_slow_down_outrank_the_limit_and_overlaps_take_the_lowest() {
    let z = zones(&[(square(-1.0, -1.0, 1.0, 1.0), 0.2)]);
    // A wall 0.45 m ahead: even the limited sweep reaches its inscribed ring, a stop.
    let wall = costmap(
        &crate::sim::room(8.0, 0.05, &[(0.45, -1.0, 0.5, 1.0)]),
        &CostParams::default(),
    );
    let fast = DiffTwist { v: 0.3, w: 0.0 };
    assert_eq!(
        zoned(fast, Pose2::default(), &wall, Some(&z)),
        (DiffTwist::ZERO, Verdict::Stopped(StopReason::Collision))
    );
    // Cost on the sweep, no stop: slowed below the limit, never above it.
    let near = costmap(
        &crate::sim::room(8.0, 0.05, &[(0.6, -1.0, 0.65, 1.0)]),
        &CostParams::default(),
    );
    let (out, v) = zoned(fast, Pose2::default(), &near, Some(&z));
    assert_eq!(v, Verdict::Slowed);
    assert!(out.v > 0.0 && out.v < 0.2, "{out:?}");
    let (plain, pv) = zoned(DiffTwist { v: 0.2, w: 0.0 }, Pose2::default(), &near, None);
    assert_eq!(pv, Verdict::Slowed);
    assert_eq!(out, plain, "the slow-down multiplies the limited command");
    // Two zones over the pose: the lower limit holds.
    let both = zones(&[
        (square(-1.0, -1.0, 1.0, 1.0), 0.2),
        (square(-0.5, -0.5, 0.5, 0.5), 0.05),
    ]);
    let (out, v) = zoned(fast, Pose2::default(), &free_crop(), Some(&both));
    assert_eq!((out.v, v), (0.05, Verdict::Limited));
}

#[test]
fn speed_zones_refuse_what_keepouts_refuse_and_a_bad_limit() {
    let ok = square(0.0, 0.0, 1.0, 1.0);
    let mk = |polygon: Vec<[f64; 2]>, v_max| SpeedZones::new(vec![SpeedZone { polygon, v_max }], 0);
    assert!(mk(ok.clone(), 0.2).is_ok());
    assert!(mk(ok.clone(), MIN_SPEED_LIMIT_MPS).is_ok());
    assert!(matches!(
        mk(vec![[0.0, 0.0], [1.0, 0.0]], 0.2),
        Err(ZoneError::TooFewVertices { zone: 0, .. })
    ));
    assert!(matches!(
        mk(vec![[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], 0.2),
        Err(ZoneError::NotSimple { zone: 0 })
    ));
    assert!(matches!(
        mk(vec![[0.0, 0.0], [f64::NAN, 0.0], [0.0, 1.0]], 0.2),
        Err(ZoneError::BadCoordinate { zone: 0 })
    ));
    for v in [
        0.0,
        MIN_SPEED_LIMIT_MPS / 2.0,
        -0.3,
        f64::NAN,
        f64::INFINITY,
    ] {
        assert_eq!(
            mk(ok.clone(), v),
            Err(ZoneError::BadSpeed { zone: 0 }),
            "{v}"
        );
    }
    let many = (0..33)
        .map(|i| SpeedZone {
            polygon: square(i as f64 * 2.0, 0.0, i as f64 * 2.0 + 1.0, 1.0),
            v_max: 0.2,
        })
        .collect();
    assert!(matches!(
        SpeedZones::new(many, 0),
        Err(ZoneError::TooManyZones(33))
    ));
    assert!(
        ZoneError::BadSpeed { zone: 2 }
            .to_string()
            .contains("zone 2")
    );
    // The edge is inside.
    let z = zones(&[(ok, 0.2)]);
    assert_eq!(z.limit_at(1.0, 0.5), Some(0.2));
    assert_eq!(z.limit_at(0.0, 0.0), Some(0.2));
    assert_eq!(z.limit_at(1.01, 0.5), None);
}

#[test]
fn the_guarded_speed_never_exceeds_the_lowest_limit_on_the_sweep_or_the_ask() {
    let mut d = Draw(0x0bad_cafe_1000);
    let crop = free_crop();
    let p = GuardParams::default();
    for i in 0..1000 {
        let n = 1 + (i % 3);
        let list: Vec<_> = (0..n)
            .map(|_| {
                let (x, y) = (d.span(-3.0, 2.0), d.span(-3.0, 2.0));
                let (w, h) = (d.span(0.2, 1.5), d.span(0.2, 1.5));
                (square(x, y, x + w, y + h), d.span(0.02, 0.5))
            })
            .collect();
        let z = zones(&list);
        let pose = Pose2 {
            x_m: d.span(-3.0, 3.0),
            y_m: d.span(-3.0, 3.0),
            theta_rad: d.span(-3.2, 3.2),
        };
        let cmd = DiffTwist {
            v: d.span(-0.4, 0.4),
            w: d.span(-1.0, 1.0),
        };
        let (out, _) = zoned(cmd, pose, &crop, Some(&z));
        assert!(out.v.abs() <= cmd.v.abs(), "case {i}");
        if cmd.v.abs() >= SPIN_V_EPS
            && let Some(Some(limit)) = sweep_limit(&z, cmd, pose, &base(), &p)
        {
            assert!(
                out.v.abs() <= limit + 1e-12,
                "case {i}: {out:?} over {limit}"
            );
        }
    }
}
