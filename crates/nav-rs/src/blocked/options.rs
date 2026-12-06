//! What can be done about a blocker, checked before anyone is asked: a reroute (the planner's own
//! answer with the blocker lethal), a push (a straight lane for the object and the base behind
//! it), a pick-and-place (a stand pose in reach and a spot to put it down off the route). Pure
//! geometry on the cost grid; none of it moves anything.

use crate::Grid;
use crate::blocked::blocker::{Affordance, Obj};
use crate::costmap::{INSCRIBED, centre_blocked};
use crate::explore::unknown_along;
use crate::planner::{PlanOpts, path_length, plan};

/// Why an option is not feasible. The discriminants are stable wire codes: never renumber.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Infeasible {
    /// The blocker matched no labelled object: nothing to push or pick.
    NoObject = 1,
    Person = 2,
    NotMovable = 3,
    /// No direction with room for the object and the base behind it.
    NoPushLane = 4,
    NotGraspable = 5,
    /// No reachable pose within arm's reach of the object.
    NoStandPose = 6,
    /// Nowhere in reach to put it down off the route.
    NoPlaceSpot = 7,
    /// The planner found no way round.
    NoPath = 8,
}

impl Infeasible {
    pub fn from_code(c: u8) -> Option<Self> {
        Some(match c {
            1 => Self::NoObject,
            2 => Self::Person,
            3 => Self::NotMovable,
            4 => Self::NoPushLane,
            5 => Self::NotGraspable,
            6 => Self::NoStandPose,
            7 => Self::NoPlaceSpot,
            8 => Self::NoPath,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RerouteOpt {
    pub path: Vec<(f64, f64)>,
    /// Longer than the path it replaces by this, m (negative: shorter).
    pub extra_m: f64,
    pub extra_s: f64,
    /// Of its length, over cells nobody has seen: the planner prices them, it cannot know them.
    pub unknown_m: f64,
}

/// A path round the blocker already lethal in `cost`, and what it costs over `remaining_len_m`;
/// `grid` is the logits it was planned on.
pub fn reroute(
    path: Vec<(f64, f64)>,
    remaining_len_m: f64,
    v_max: f64,
    grid: &Grid<i8>,
) -> RerouteOpt {
    let extra_m = path_length(&path) - remaining_len_m;
    RerouteOpt {
        unknown_m: unknown_length_m(&path, grid),
        path,
        extra_m,
        extra_s: extra_m / v_max.max(1e-3),
    }
}

/// A reroute with more than this share of its length over unknown cells is "through unmapped
/// space". A detour round a box crosses some unknown cells (the box's own shadow) and is
/// ordinary; one mostly over never-seen cells is a guess.
pub const UNMAPPED_SHARE: f64 = 0.5;

/// Whether a reroute of `length_m` with `unknown_m` of it unknown is through unmapped space.
pub fn through_unmapped(unknown_m: f64, length_m: f64) -> bool {
    unknown_m > UNMAPPED_SHARE * length_m && unknown_m > 0.0
}

/// Metres of `path` over unknown cells of `grid` (off it counts as unknown), sampled at a
/// quarter cell.
pub fn unknown_length_m(path: &[(f64, f64)], grid: &Grid<i8>) -> f64 {
    unknown_along(grid, path, grid.res / 4.0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PushOpt {
    pub feasible: Result<(), Infeasible>,
    /// Where the base starts the push, facing along `dir_rad`.
    pub approach: (f64, f64, f64),
    pub dir_rad: f64,
    pub distance_m: f64,
    /// Sideways off the route, not along it.
    pub lateral: bool,
}

impl PushOpt {
    fn no(why: Infeasible) -> Self {
        Self {
            feasible: Err(why),
            approach: (0.0, 0.0, 0.0),
            dir_rad: 0.0,
            distance_m: 0.0,
            lateral: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct PushParams {
    pub robot_radius_m: f64,
    /// The longest push tried, m.
    pub push_max_m: f64,
}

/// Every cell centre within `half` (x, y half-extents) of `(cx, cy)` stays off lethal.
fn box_clear(cost: &Grid<u8>, cx: f64, cy: f64, half: (f64, f64)) -> bool {
    let step = cost.res / 2.0;
    let nx = ((2.0 * half.0) / step).ceil() as usize;
    let ny = ((2.0 * half.1) / step).ceil() as usize;
    (0..=ny).all(|j| {
        (0..=nx).all(|i| {
            let x = cx - half.0 + i as f64 * (2.0 * half.0) / nx.max(1) as f64;
            let y = cy - half.1 + j as f64 * (2.0 * half.1) / ny.max(1) as f64;
            cost.at_xy(x, y).is_none_or(|c| !centre_blocked(c))
        })
    })
}

/// Between the base's footprint and the pushed object's face at the push's approach pose, m.
pub const APPROACH_GAP_M: f64 = 0.05;

/// Distance from `p` to the segment `a`-`b`, m.
fn to_segment(a: (f64, f64), b: (f64, f64), p: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (a.0 + t * dx - p.0).hypot(a.1 + t * dy - p.1)
}

/// Distance from `p` to the polyline `path`, m (a lone point counts; empty is `f64::MAX`).
pub fn to_path(path: &[(f64, f64)], p: (f64, f64)) -> f64 {
    if let [a] = path {
        return to_segment(*a, *a, p);
    }
    path.windows(2)
        .map(|w| to_segment(w[0], w[1], p))
        .fold(f64::MAX, f64::min)
}

/// The unit direction of `path`'s segment nearest `p`. Nearest by distance to the segment, not
/// its midpoint: a simplified path's long segment has its midpoint far from a blocker on it.
pub fn direction_near(path: &[(f64, f64)], p: (f64, f64)) -> Option<(f64, f64)> {
    path.windows(2)
        .filter(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1) > 1e-9)
        .min_by(|x, y| to_segment(x[0], x[1], p).total_cmp(&to_segment(y[0], y[1], p)))
        .map(|w| {
            let (dx, dy) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            let n = dx.hypot(dy);
            (dx / n, dy / n)
        })
}

/// A straight push of `obj` on `cost` (the grid inflated WITHOUT the object, so the object's own
/// cells do not block its push): along the route's direction `route_dir`, then 90 degrees either
/// side. Feasible when the object's box swept to its end pose stays off lethal, the base behind it
/// stays clear of the inscribed ring all the way, and `route` keeps the footprint off the object at
/// its end pose. The shortest such push wins, along the route first.
pub fn push(
    cost: &Grid<u8>,
    obj: &Obj,
    aff: &Affordance,
    route: &[(f64, f64)],
    route_dir: f64,
    p: &PushParams,
) -> PushOpt {
    if aff.person {
        return PushOpt::no(Infeasible::Person);
    }
    if !aff.movable {
        return PushOpt::no(Infeasible::NotMovable);
    }
    let half = (obj.size_m[0] / 2.0, obj.size_m[1] / 2.0);
    let (cx, cy) = (obj.center_m[0], obj.center_m[1]);
    let step = 0.1;
    for (k, dir) in [
        route_dir,
        route_dir + std::f64::consts::FRAC_PI_2,
        route_dir - std::f64::consts::FRAC_PI_2,
    ]
    .into_iter()
    .enumerate()
    {
        let (s, c) = dir.sin_cos();
        // The box's extent along the push, so the base starts a margin behind its face.
        let along = (half.0 * c).abs() + (half.1 * s).abs();
        let back = along + p.robot_radius_m + APPROACH_GAP_M;
        let approach = (cx - back * c, cy - back * s);
        if cost
            .at_xy(approach.0, approach.1)
            .is_none_or(|v| v >= INSCRIBED)
        {
            continue;
        }
        let n = (p.push_max_m / step).floor() as usize;
        for i in 1..=n {
            let d = i as f64 * step;
            let end = (cx + d * c, cy + d * s);
            // The object's box at every step of the way, and the base's centre behind it.
            let swept_ok = (0..=i).all(|j| {
                let t = j as f64 * step;
                let (ox, oy) = (cx + t * c, cy + t * s);
                box_clear(cost, ox, oy, half)
                    && cost
                        .at_xy(approach.0 + t * c, approach.1 + t * s)
                        .is_some_and(|v| v < INSCRIBED)
            });
            if !swept_ok {
                break;
            }
            let reach = p.robot_radius_m + half.0.hypot(half.1);
            if to_path(route, end) > reach {
                return PushOpt {
                    feasible: Ok(()),
                    approach: (approach.0, approach.1, dir),
                    dir_rad: crate::wrap(dir),
                    distance_m: d,
                    lateral: k > 0,
                };
            }
        }
    }
    PushOpt::no(Infeasible::NoPushLane)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickOpt {
    pub feasible: Result<(), Infeasible>,
    /// Where the base stands, facing the object.
    pub stand: (f64, f64, f64),
    pub place: (f64, f64),
}

impl PickOpt {
    fn no(why: Infeasible) -> Self {
        Self {
            feasible: Err(why),
            stand: (0.0, 0.0, 0.0),
            place: (0.0, 0.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct PickParams {
    pub robot_radius_m: f64,
    /// Base centre to the object's centre the arm reaches, m.
    pub reach_m: f64,
    /// Stand poses planned to before giving up: each is an A*.
    pub max_tries: usize,
}

/// Pick `obj` up and put it down off `route`, on `cost` (inflated WITHOUT the object). Stand
/// poses ring the object at `reach_m`, facing it; the nearest (straight-line) clear ones are
/// planned to from `start` until one is reachable. The place spot is the nearest point within
/// `reach_m` of the stand pose on a cell no obstacle inflates, at least the robot's radius plus the
/// object's half-diagonal off the route and off the object's own spot.
pub fn pick_place(
    cost: &Grid<u8>,
    obj: &Obj,
    aff: &Affordance,
    route: &[(f64, f64)],
    start: (f64, f64),
    p: &PickParams,
) -> PickOpt {
    if aff.person {
        return PickOpt::no(Infeasible::Person);
    }
    if !aff.graspable {
        return PickOpt::no(Infeasible::NotGraspable);
    }
    let (cx, cy) = (obj.center_m[0], obj.center_m[1]);
    let clear = |x: f64, y: f64| cost.at_xy(x, y).is_some_and(|v| v < INSCRIBED);
    let mut ring: Vec<(f64, f64, f64)> = (0..16)
        .map(|k| {
            let a = k as f64 * std::f64::consts::TAU / 16.0;
            let (x, y) = (cx + p.reach_m * a.cos(), cy + p.reach_m * a.sin());
            // Facing the object.
            (x, y, crate::wrap(a + std::f64::consts::PI))
        })
        .filter(|&(x, y, _)| clear(x, y))
        .collect();
    ring.sort_by(|a, b| {
        let d = |q: &(f64, f64, f64)| (q.0 - start.0).hypot(q.1 - start.1);
        d(a).total_cmp(&d(b))
    });
    let opts = PlanOpts {
        goal_tolerance_m: 0.05,
        ..PlanOpts::default()
    };
    let Some(stand) = ring
        .into_iter()
        .take(p.max_tries)
        .find(|q| plan(cost, start, (q.0, q.1), &opts).is_ok())
    else {
        return PickOpt::no(Infeasible::NoStandPose);
    };
    let off = p.robot_radius_m + (obj.size_m[0] / 2.0).hypot(obj.size_m[1] / 2.0);
    let mut best: Option<(f64, (f64, f64))> = None;
    let rings = (p.reach_m / cost.res).ceil() as usize;
    for i in 1..=rings {
        let r = i as f64 * cost.res;
        let n = ((std::f64::consts::TAU * r / cost.res).ceil() as usize).max(8);
        for k in 0..n {
            let a = k as f64 * std::f64::consts::TAU / n as f64;
            let q = (stand.0 + r * a.cos(), stand.1 + r * a.sin());
            let spot_free = cost.at_xy(q.0, q.1) == Some(0);
            if spot_free
                && to_path(route, q) >= off
                && (q.0 - cx).hypot(q.1 - cy) >= off
                && best.is_none_or(|(d, _)| r < d)
            {
                best = Some((r, q));
            }
        }
        if best.is_some() {
            break;
        }
    }
    match best {
        Some((_, place)) => PickOpt {
            feasible: Ok(()),
            stand,
            place,
        },
        None => PickOpt::no(Infeasible::NoPlaceSpot),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocked::blocker::affordance;
    use crate::costmap::{CostParams, costmap, mask_box};
    use crate::test_support::{OCC, floor};
    use nav_core::cells::GRID_UNKNOWN;

    fn params() -> CostParams {
        CostParams {
            footprint: crate::footprint::Footprint::Circle { radius_m: 0.3 },
            inflation_radius_m: 0.6,
            ..Default::default()
        }
    }

    fn obj(x: f64, y: f64, s: f64) -> Obj {
        Obj {
            id: 4,
            class_id: 0,
            center_m: [x, y, s / 2.0],
            size_m: [s, s, s],
        }
    }

    const PUSH: PushParams = PushParams {
        robot_radius_m: 0.3,
        push_max_m: 1.5,
    };

    #[test]
    fn a_box_in_open_floor_is_pushed_along_the_route_off_it() {
        // The grid WITHOUT the object: open floor.
        let c = costmap(&floor(), &params());
        let o = obj(2.0, 2.0, 0.35);
        let route = [(0.5, 2.0), (2.6, 2.0)];
        let r = push(&c, &o, &affordance(0, [0.35; 3]), &route, 0.0, &PUSH);
        assert_eq!(r.feasible, Ok(()));
        assert!(!r.lateral);
        // Off the route's end (2.6) by the robot's radius and the box's half-diagonal: 0.55 m.
        assert!(r.distance_m > 1.1 && r.distance_m <= 1.3, "{r:?}");
        assert!((r.approach.0 - (2.0 - 0.175 - 0.35)).abs() < 1e-9, "{r:?}");
    }

    #[test]
    fn a_wall_beyond_the_box_turns_the_push_sideways_and_a_person_is_never_pushed() {
        let mut g = floor();
        // A wall across at x 2.4..2.5.
        mask_box(&mut g, [2.4, 0.0, 2.5, 4.0], OCC);
        let c = costmap(&g, &params());
        let o = obj(2.0, 2.0, 0.35);
        let route = [(0.5, 2.0), (2.0, 2.0)];
        let r = push(&c, &o, &affordance(0, [0.35; 3]), &route, 0.0, &PUSH);
        assert_eq!(r.feasible, Ok(()), "{r:?}");
        assert!(r.lateral, "{r:?}");
        let p = push(&c, &o, &affordance(1, [0.4, 0.4, 1.7]), &route, 0.0, &PUSH);
        assert_eq!(p.feasible, Err(Infeasible::Person));
        let chair = push(
            &c,
            &o,
            &affordance(62, [0.45, 0.45, 0.9]),
            &route,
            0.0,
            &PUSH,
        );
        assert_eq!(chair.feasible, Err(Infeasible::NotMovable));
    }

    #[test]
    fn a_box_boxed_in_has_no_push_lane() {
        let mut g = floor();
        // Walls on three sides, close: x 2.3, y 1.7 and y 2.3.
        mask_box(&mut g, [2.3, 1.0, 2.4, 3.0], OCC);
        mask_box(&mut g, [1.0, 1.6, 2.4, 1.65], OCC);
        mask_box(&mut g, [1.0, 2.35, 2.4, 2.4], OCC);
        let c = costmap(&g, &params());
        let r = push(
            &c,
            &obj(2.0, 2.0, 0.35),
            &affordance(0, [0.35; 3]),
            &[(0.5, 2.0), (2.0, 2.0)],
            0.0,
            &PUSH,
        );
        assert_eq!(r.feasible, Err(Infeasible::NoPushLane));
    }

    #[test]
    fn a_small_object_has_a_stand_pose_in_reach_and_a_spot_off_the_route() {
        let c = costmap(&floor(), &params());
        let o = obj(2.0, 2.0, 0.25);
        let route = [(0.5, 2.0), (5.5, 2.0)];
        let p = PickParams {
            robot_radius_m: 0.3,
            reach_m: 0.6,
            max_tries: 4,
        };
        let r = pick_place(&c, &o, &affordance(27, [0.25; 3]), &route, (0.5, 2.0), &p);
        assert_eq!(r.feasible, Ok(()), "{r:?}");
        let d = (r.stand.0 - 2.0).hypot(r.stand.1 - 2.0);
        assert!((d - 0.6).abs() < 1e-9, "{r:?}");
        // The nearest stand pose to the start is on the near side, facing +x.
        assert!(r.stand.0 < 2.0 && r.stand.2.abs() < 1e-9, "{r:?}");
        let off = 0.3 + 0.125f64.hypot(0.125);
        assert!(to_path(&route, r.place) >= off, "{r:?}");
        assert!((r.place.0 - r.stand.0).hypot(r.place.1 - r.stand.1) <= 0.6 + 1e-9);
        let big = pick_place(&c, &o, &affordance(0, [0.5; 3]), &route, (0.5, 2.0), &p);
        assert_eq!(big.feasible, Err(Infeasible::NotGraspable));
    }

    #[test]
    fn a_reroute_reports_what_it_adds() {
        let seen = Grid::new(-1.0, -1.0, 0.05, 80, 80, -10i8);
        let r = reroute(vec![(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)], 2.0, 0.3, &seen);
        assert!((r.extra_m - (2.0 * 2f64.sqrt() - 2.0)).abs() < 1e-9);
        assert!((r.extra_s - r.extra_m / 0.3).abs() < 1e-9);
        assert_eq!(r.unknown_m, 0.0);
        for c in 1..=8 {
            assert_eq!(Infeasible::from_code(c).map(|x| x as u8), Some(c));
        }
    }

    /// The planner prices unknown cells, so a route through an unseen wall reads feasible; the
    /// report has to say how much of it nobody has seen. Spelled out: 1 m of a 3 m route.
    #[test]
    fn a_reroute_counts_the_metres_it_runs_over_unknown_cells() {
        let mut g = Grid::new(0.0, 0.0, 0.05, 80, 40, -10i8);
        for y in 0..40 {
            for x in 20..40 {
                g.data[y * 80 + x] = GRID_UNKNOWN;
            }
        }
        // Along y = 1 from x 0.5 to 3.5: x 1.0..2.0 is unknown.
        let path = [(0.5, 1.0), (3.5, 1.0)];
        assert!((unknown_length_m(&path, &g) - 1.0).abs() < 1e-9);
        // Off the grid is unknown too: 0.5 m past its x = 4.0 edge.
        let past = [(3.0, 1.0), (4.5, 1.0)];
        assert!((unknown_length_m(&past, &g) - 0.5).abs() < 1e-9);
        let r = reroute(path.to_vec(), 3.0, 0.3, &g);
        assert!((r.unknown_m - 1.0).abs() < 1e-9, "{r:?}");
        // The two example shares in the constant's doc fall either side of the line.
        assert!(!through_unmapped(1.20, 3.26));
        assert!(through_unmapped(6.66, 8.56));
        assert!(!through_unmapped(0.0, 0.0));
    }
}
