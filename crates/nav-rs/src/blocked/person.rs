//! How a blocker moves, for the blocked report: speed and heading from a short track of its
//! centre, how that moves against the base and the route, and when its keep-out would leave the
//! route at constant velocity. A guess the report labels as one: the reasoner adds a margin, and a
//! wait that runs out is reported again.

/// Faster than this over [`WINDOW_NS`] is moving: a stationary person's detected centre jitters,
/// which a single endpoint difference reads as motion.
pub const MOVING_MPS: f64 = 0.15;
/// The velocity is fitted over this much of the track.
pub const WINDOW_NS: u64 = 1_000_000_000;
/// ...and needs at least this much of it.
pub const MIN_SPAN_NS: u64 = 500_000_000;
/// The clear prediction looks this far ahead, s.
pub const HORIZON_S: f64 = 30.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionKind {
    /// Too little of a track to tell: a person who just came into view.
    Unknown,
    Stationary,
    Toward,
    Away,
    Crossing,
    Along,
}

impl MotionKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Stationary => "stationary",
            Self::Toward => "toward",
            Self::Away => "away",
            Self::Crossing => "crossing",
            Self::Along => "along",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion {
    pub moving: bool,
    pub speed_mps: f64,
    pub heading_rad: f64,
    pub kind: MotionKind,
    pub predicted_clear_s: Option<f64>,
}

/// Least-squares velocity of `track` (`(ns, (x, y))`, oldest first) over its last [`WINDOW_NS`];
/// `None` with under [`MIN_SPAN_NS`] of it, or with stamps in it out of order. A fit, not an
/// endpoint difference: the jitter of a standing person averages out.
pub fn velocity(track: &[(u64, (f64, f64))]) -> Option<(f64, f64)> {
    let last = track.last()?.0;
    let pts: Vec<&(u64, (f64, f64))> = track
        .iter()
        .filter(|(t, _)| last.saturating_sub(*t) <= WINDOW_NS)
        .collect();
    if pts.windows(2).any(|w| w[1].0 < w[0].0) {
        return None;
    }
    let first = pts.first()?.0;
    if last - first < MIN_SPAN_NS || pts.len() < 3 {
        return None;
    }
    let n = pts.len() as f64;
    let ts: Vec<f64> = pts.iter().map(|(t, _)| (t - first) as f64 * 1e-9).collect();
    let tm = ts.iter().sum::<f64>() / n;
    let (xm, ym) = pts
        .iter()
        .fold((0.0, 0.0), |a, (_, p)| (a.0 + p.0 / n, a.1 + p.1 / n));
    let stt: f64 = ts.iter().map(|t| (t - tm).powi(2)).sum();
    if stt == 0.0 {
        return None;
    }
    let (sx, sy) = ts.iter().zip(&pts).fold((0.0, 0.0), |a, (t, (_, p))| {
        (a.0 + (t - tm) * (p.0 - xm), a.1 + (t - tm) * (p.1 - ym))
    });
    Some((sx / stt, sy / stt))
}

/// When, at constant velocity `v` from `at`, a circle of `radius` has passed `route` for good:
/// 0 if it never covers a point of it, `None` if it still does at [`HORIZON_S`]. A circle about
/// to step onto the route is not clear: it is clear once it has crossed.
pub fn clear_after(
    at: (f64, f64),
    v: (f64, f64),
    route: &[(f64, f64)],
    radius: f64,
) -> Option<f64> {
    let steps = (HORIZON_S / 0.1) as usize;
    let blocked = |t: f64| {
        let c = (at.0 + v.0 * t, at.1 + v.1 * t);
        crate::blocked::options::to_path(route, c) < radius
    };
    match (0..=steps).rev().find(|&i| blocked(i as f64 * 0.1)) {
        None => Some(0.0),
        Some(i) if i == steps => None,
        Some(i) => Some((i + 1) as f64 * 0.1),
    }
}

/// How the blocker on `track` moves against the base at `base` and the remaining `route`, whose
/// keep-out circle is `radius` round its centre.
pub fn motion(
    track: &[(u64, (f64, f64))],
    route: &[(f64, f64)],
    radius: f64,
    base: (f64, f64),
) -> Motion {
    let still = Motion {
        moving: false,
        speed_mps: 0.0,
        heading_rad: 0.0,
        kind: MotionKind::Stationary,
        predicted_clear_s: None,
    };
    let (Some(v), Some(&(_, at))) = (velocity(track), track.last()) else {
        return Motion {
            kind: MotionKind::Unknown,
            ..still
        };
    };
    let speed = v.0.hypot(v.1);
    if speed <= MOVING_MPS {
        return Motion {
            speed_mps: speed,
            heading_rad: v.1.atan2(v.0),
            ..still
        };
    }
    let u = (v.0 / speed, v.1 / speed);
    let to_base = (base.0 - at.0, base.1 - at.1);
    let d = to_base.0.hypot(to_base.1).max(1e-9);
    let toward = (u.0 * to_base.0 + u.1 * to_base.1) / d;
    let along = crate::blocked::options::direction_near(route, at)
        .map_or(0.0, |r| (u.0 * r.0 + u.1 * r.1).abs());
    let kind = if toward > 0.7 {
        MotionKind::Toward
    } else if toward < -0.7 {
        MotionKind::Away
    } else if along > 0.7 {
        MotionKind::Along
    } else {
        MotionKind::Crossing
    };
    Motion {
        moving: true,
        speed_mps: speed,
        heading_rad: v.1.atan2(v.0),
        kind,
        predicted_clear_s: clear_after(at, v, route, radius),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// 10 Hz crops of a centre moving at `v` from `p0`, `n` of them.
    fn track(p0: (f64, f64), v: (f64, f64), n: u64) -> Vec<(u64, (f64, f64))> {
        (0..n)
            .map(|i| {
                let t = i as f64 * 0.1;
                (i * 100 * MS, (p0.0 + v.0 * t, p0.1 + v.1 * t))
            })
            .collect()
    }

    /// The route: 0..5 m along x.
    fn route() -> Vec<(f64, f64)> {
        (0..=50).map(|i| (i as f64 * 0.1, 0.0)).collect()
    }

    /// A crosser at 1 m/s, its 1.2 m keep-out reaching the route, clears it 2.4 s after it is
    /// 1.2 m short of it; read moving and crossing.
    #[test]
    fn a_crosser_clears_the_route_in_about_two_point_four_seconds() {
        let t = track((2.5, -2.2), (0.0, 1.0), 11);
        let m = motion(&t, &route(), 1.2, (0.0, 0.0));
        assert!(m.moving && (m.speed_mps - 1.0).abs() < 1e-6, "{m:?}");
        assert_eq!(m.kind, MotionKind::Crossing);
        // Now at y -1.2: clear once past y +1.2.
        let c = m.predicted_clear_s.unwrap();
        assert!((c - 2.4).abs() < 0.11, "{c}");
    }

    /// A standing person whose centre jitters 0.1 m crop to crop reads stationary, no clear time.
    #[test]
    fn a_jittery_stander_is_stationary() {
        let t: Vec<(u64, (f64, f64))> = (0..11)
            .map(|i| {
                let j = if i % 2 == 0 { 0.05 } else { -0.05 };
                (i * 100 * MS, (2.5 + j, 0.3 - j))
            })
            .collect();
        let m = motion(&t, &route(), 1.2, (0.0, 0.0));
        assert!(!m.moving, "{m:?}");
        assert_eq!(
            (m.kind, m.predicted_clear_s),
            (MotionKind::Stationary, None)
        );
    }

    #[test]
    fn toward_away_and_along_are_told_apart() {
        let base = (0.0, 0.0);
        let at = |v| motion(&track((3.0, 0.5), v, 11), &route(), 1.2, base).kind;
        assert_eq!(at((-1.0, 0.0)), MotionKind::Toward);
        assert_eq!(at((1.0, 0.0)), MotionKind::Away);
        // Off to the side of the base, walking the route's way.
        let side = motion(
            &track((2.0, 3.0), (1.0, 0.0), 11),
            &route(),
            1.2,
            (2.0, 0.0),
        )
        .kind;
        assert_eq!(side, MotionKind::Along);
    }

    /// Nav hands over a SIMPLIFIED route: a straight leg is its two ends. A crosser mid-leg still
    /// covers it, and the leg is still the direction a walker along it is judged against.
    #[test]
    fn a_two_point_route_is_judged_on_its_segment_not_its_ends() {
        let leg = [(0.0, 0.0), (5.0, 0.0)];
        let m = motion(&track((2.5, -2.2), (0.0, 1.0), 11), &leg, 1.2, (0.0, 0.0));
        let c = m.predicted_clear_s.unwrap();
        assert!((c - 2.4).abs() < 0.11, "{c}");
        // Walking the long leg near its corner (ends at (5.5, 0.3)), the base off to the side: the
        // short leg's midpoint is nearer, but the long leg is the one it walks.
        let bent = [(0.0, 0.0), (6.0, 0.0), (6.0, 0.5)];
        let walker = motion(&track((4.5, 0.3), (1.0, 0.0), 11), &bent, 1.2, (5.5, -3.0));
        assert_eq!(walker.kind, MotionKind::Along);
    }

    #[test]
    fn too_short_a_track_is_no_velocity() {
        assert_eq!(velocity(&track((0.0, 0.0), (1.0, 0.0), 3)), None);
        assert_eq!(velocity(&[]), None);
        // Stamps out of order are no track to fit.
        let back = [
            (5_000 * MS, (0.0, 0.0)),
            (4_500 * MS, (0.1, 0.0)),
            (4_000 * MS, (0.2, 0.0)),
        ];
        assert_eq!(velocity(&back), None);
        let m = motion(&track((0.0, 0.0), (1.0, 0.0), 3), &route(), 1.2, (0.0, 0.0));
        assert_eq!((m.kind, m.moving), (MotionKind::Unknown, false));
    }
}
