//! Keep-out attribution: a plan with the zones painted in, and which refusals are a zone's.

use crate::Grid;
use crate::costmap::{CostParams, costmap};
use crate::footprint::Footprint;
use crate::zones::{ZoneLayer, covers_marked_centre};

use super::check::segment_samples;
use super::{PlanError, PlanOpts, Turns, clear, plan_turning};

/// [`plan_turning`] on `logits` costed with `params`, kept out of `zones`' polygons inflated by
/// their margin, with the failures a zone causes told apart.
///
/// `logits` must be denoised already (a zone painted before the speck filter can be filtered out)
/// and must NOT already carry the zones: this paints them itself, and tells a zone's failure from
/// an obstacle's by solving again on `logits` as given. Pre-painted logits make that second solve
/// see the zones as obstacles, so a zone's failure reads as an obstacle's (a recoverable
/// [`PlanError::NoPath`] for a [`PlanError::RouteBlockedByKeepout`]). A caller that builds its own
/// costmap paints with [`ZoneLayer::paint`] and repaints ([`crate::zones::repaint`]) after any
/// step that writes free cells (a recovery clear, `mask_box`).
///
/// - The footprint at the goal, on `t.goal_yaw`, touches the inflated zones (any cell of the
///   mask, or within the margin of a polygon, [`ZoneLayer::touches`]):
///   [`PlanError::GoalInKeepout`], checked before the goal could be snapped, so a goal inside a
///   zone is refused, never moved out.
/// - The footprint at the start, on `t.start_yaw`, touches a BARE zone (margin 0):
///   [`PlanError::StartInKeepout`]. A start in the margin only plans out of it by the planner's
///   escape ([`Footprint::keeps_off`]: what is under the outline goes no deeper, nothing new comes
///   under it). When the CENTRE stands on a margin cell, the margin cells under the outline are
///   lifted for this solve so the centre can leave; the margin cells round them still stop any
///   motion deeper or sideways. Every plan from a start in the margin is checked never to come back
///   onto the margin once it has left it. Such a plan starts on a cell lethal in the fully
///   painted grid, so [`first_blocked`] on that grid refuses it at its first sample, as it
///   refuses any start on an obstacle; a box with only its outline in the margin is not affected.
/// - Every plan is checked against the bare zones: the outline at each segment's heading (the
///   first segment at `t.start_yaw` too), at quarter-cell samples, never touches one; one that
///   does is [`PlanError::RouteBlockedByKeepout`].
/// - [`PlanError::NoPath`] or [`PlanError::TurnBlocked`] with the zones, but a plan without them:
///   [`PlanError::RouteBlockedByKeepout`]. Only those failures pay for the second solve. A NoPath
///   from the expansion budget ([`PlanOpts::max_expansions`]: the zones' detour searched more
///   cells than it allows) is attributed the same way, and so becomes fatal where NoPath would
///   have been cleared and retried.
/// - [`PlanError::GoalInLethal`] where the goal's cell is clear without the zones and inscribed
///   or lethal with them: [`PlanError::GoalInKeepout`].
///
/// Every other result is [`plan_turning`]'s on the logits with the zones painted: an obstacle's
/// error stays an obstacle's even where a zone's inflation shares the blame. Off the grid is
/// checked first, as [`plan`] does. `None`, or a layer with no polygons, is [`plan_turning`] on
/// `costmap(logits, params)`.
///
/// [`first_blocked`]: super::first_blocked
/// [`plan`]: super::plan
pub fn plan_with_zones(
    logits: &Grid<i8>,
    params: &CostParams,
    start: (f64, f64),
    goal: (f64, f64),
    opts: &PlanOpts,
    t: &Turns,
    zones: Option<&ZoneLayer>,
) -> Result<Vec<(f64, f64)>, PlanError> {
    let Some(zones) = zones.filter(|z| !z.is_empty()) else {
        return plan_turning(&costmap(logits, params), start, goal, opts, t);
    };
    let (sx, sy) = logits
        .cell_of(start.0, start.1)
        .ok_or(PlanError::StartOffGrid)?;
    let (gx, gy) = logits
        .cell_of(goal.0, goal.1)
        .ok_or(PlanError::GoalOffGrid)?;
    let mut painted = logits.clone();
    let mask = zones.paint(&mut painted);
    let bare = zones.bare();
    let bare_mask = bare.rasterise(logits);
    let fp = opts.footprint;
    if zones.touches(&mask, &fp, goal.0, goal.1, t.goal_yaw) {
        return Err(PlanError::GoalInKeepout);
    }
    if bare.touches(&bare_mask, &fp, start.0, start.1, t.start_yaw) {
        return Err(PlanError::StartInKeepout);
    }
    let in_margin = zones.touches(&mask, &fp, start.0, start.1, t.start_yaw);
    if in_margin && mask.at(sx, sy) && !bare_mask.at(sx, sy) {
        // The centre on a margin cell: lift the margin cells under the outline (centre rule),
        // back to what the logits say there.
        let (s, c) = t.start_yaw.sin_cos();
        for (k, l) in painted.data.iter_mut().enumerate() {
            if !mask.data[k] || bare_mask.data[k] {
                continue;
            }
            let (px, py) = mask.center(k % mask.width, k / mask.width);
            let (dx, dy) = (px - start.0, py - start.1);
            if fp.contains_local(c * dx + s * dy, -s * dx + c * dy) {
                *l = logits.data[k];
            }
        }
    }
    let cost = costmap(&painted, params);
    let without = || plan_turning(&costmap(logits, params), start, goal, opts, t);
    match plan_turning(&cost, start, goal, opts, t) {
        Ok(p) => {
            if enters_bare(&p, &bare, &bare_mask, &fp, t.start_yaw, cost.res)
                || (in_margin && returns_to_margin(&p, &mask, &fp, t.start_yaw, cost.res))
            {
                Err(PlanError::RouteBlockedByKeepout)
            } else {
                Ok(p)
            }
        }
        Err(PlanError::NoPath | PlanError::TurnBlocked) if without().is_ok() => {
            Err(PlanError::RouteBlockedByKeepout)
        }
        Err(PlanError::GoalInLethal)
            if clear(costmap(logits, params).at(gx, gy)) && !clear(cost.at(gx, gy)) =>
        {
            Err(PlanError::GoalInKeepout)
        }
        r => r,
    }
}

/// Whether the outline along `path` touches a bare zone: at quarter-cell samples of each
/// segment, on its heading, and on `start_yaw` along the first (the base has not turned yet).
fn enters_bare(
    path: &[(f64, f64)],
    bare: &ZoneLayer,
    mask: &Grid<bool>,
    fp: &Footprint,
    start_yaw: f64,
    res: f64,
) -> bool {
    path.windows(2).enumerate().any(|(i, w)| {
        let (a, b) = (w[0], w[1]);
        let theta = (b.1 - a.1).atan2(b.0 - a.0);
        let n = segment_samples(a, b, res);
        (0..=n).any(|k| {
            let f = k as f64 / n as f64;
            let (x, y) = (a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1));
            bare.touches(mask, fp, x, y, theta)
                || (i == 0 && bare.touches(mask, fp, x, y, start_yaw))
        })
    })
}

/// Whether `path`, from a start in the margin, comes back onto a cell of `mask` (the outline at
/// each segment's heading covering a marked centre, the planner's rule) after the first sample
/// where it covers none, on the first segment at `start_yaw` too (the base has not turned yet).
fn returns_to_margin(
    path: &[(f64, f64)],
    mask: &Grid<bool>,
    fp: &Footprint,
    start_yaw: f64,
    res: f64,
) -> bool {
    let mut left = false;
    for (i, w) in path.windows(2).enumerate() {
        let (a, b) = (w[0], w[1]);
        let theta = (b.1 - a.1).atan2(b.0 - a.0);
        let n = segment_samples(a, b, res);
        for k in 0..=n {
            let f = k as f64 / n as f64;
            let (x, y) = (a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1));
            let on = covers_marked_centre(mask, fp, x, y, theta);
            if left && on {
                return true;
            }
            left |= !on && (i > 0 || !covers_marked_centre(mask, fp, x, y, start_yaw));
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::first_blocked;
    use super::super::fixtures::*;
    use super::*;

    use crate::test_support::floor;

    /// A goal 0.05 m inside the zone's 0.10 m margin: the planner alone, on the painted grid,
    /// snaps it out to a clear cell within its tolerance and plans there; with the zones it is
    /// refused, before any snap. A goal clear of the margin plans.
    #[test]
    fn a_goal_inside_a_zone_is_not_snapped_out() {
        let g = floor();
        let z = zones(vec![square()]);
        let opts = PlanOpts {
            goal_tolerance_m: 0.5,
            footprint: FP,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let inside = (2.95, 2.0);
        let mut painted = g.clone();
        z.paint(&mut painted);
        let snapped = plan_turning(&costmap(&painted, &params()), (0.5, 2.0), inside, &opts, &t)
            .expect("the planner alone snaps it out");
        assert_ne!(*snapped.last().unwrap(), inside);
        assert_eq!(
            plan_with_zones(&g, &params(), (0.5, 2.0), inside, &opts, &t, Some(&z)),
            Err(PlanError::GoalInKeepout)
        );
        // Deep inside, too.
        assert_eq!(
            plan_with_zones(&g, &params(), (0.5, 2.0), (3.5, 2.0), &opts, &t, Some(&z)),
            Err(PlanError::GoalInKeepout)
        );
        let clear = (2.5, 2.0);
        let p = plan_with_zones(&g, &params(), (0.5, 2.0), clear, &opts, &t, Some(&z))
            .expect("a goal clear of the margin");
        assert_eq!(*p.last().unwrap(), clear);
        // The box, on the goal's heading, against the margin's first cell (x 2.85..2.90):
        // nose-on (0.3507 m) at x 2.5 it reaches x 2.8507 and touches; side-on (0.315 m
        // half-width) it reaches 2.815 and plans.
        let boxed = PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..opts
        };
        let go = |yaw: f64| {
            plan_with_zones(
                &g,
                &params(),
                (0.5, 2.0),
                (2.5, 2.0),
                &boxed,
                &still(0.0, yaw),
                Some(&z),
            )
        };
        assert_eq!(go(0.0), Err(PlanError::GoalInKeepout));
        assert!(go(std::f64::consts::FRAC_PI_2).is_ok());
    }

    /// A band of zone across the floor: no path with it, one without it. A real wall across
    /// stays an obstacle's NoPath, with or without a zone; a band with a gap is planned through,
    /// off every zone cell.
    #[test]
    fn no_path_with_zones_but_one_without_is_route_blocked_by_keepout() {
        let g = floor();
        let opts = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let (s, e) = ((0.5, 2.0), (5.5, 2.0));
        let band = vec![[2.8, -1.0], [3.2, -1.0], [3.2, 5.0], [2.8, 5.0]];
        assert!(plan_with_zones(&g, &params(), s, e, &opts, &t, None).is_ok());
        assert_eq!(
            plan_with_zones(&g, &params(), s, e, &opts, &t, Some(&zones(vec![band]))),
            Err(PlanError::RouteBlockedByKeepout)
        );
        // The box the robot runs, through `route` and its lead-outs: the same attribution.
        let boxed = PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..opts
        };
        let band_z = zones(vec![vec![[2.8, -1.0], [3.2, -1.0], [3.2, 5.0], [2.8, 5.0]]]);
        assert!(plan_with_zones(&g, &params(), s, e, &boxed, &t, None).is_ok());
        assert_eq!(
            plan_with_zones(&g, &params(), s, e, &boxed, &t, Some(&band_z)),
            Err(PlanError::RouteBlockedByKeepout)
        );
        let mut walled = g.clone();
        wall_x(&mut walled, 90, 0..80);
        let far_box = zones(vec![vec![[0.2, 0.2], [0.4, 0.2], [0.3, 0.4]]]);
        assert_eq!(
            plan_with_zones(&walled, &params(), s, e, &boxed, &t, Some(&far_box)),
            Err(PlanError::NoPath)
        );
        let far = zones(vec![vec![[0.2, 0.2], [0.4, 0.2], [0.3, 0.4]]]);
        assert_eq!(
            plan_with_zones(&walled, &params(), s, e, &opts, &t, Some(&far)),
            Err(PlanError::NoPath)
        );
        let gapped = zones(vec![
            vec![[2.8, -1.0], [3.2, -1.0], [3.2, 1.6], [2.8, 1.6]],
            vec![[2.8, 2.6], [3.2, 2.6], [3.2, 5.0], [2.8, 5.0]],
        ]);
        let p = plan_with_zones(&g, &params(), s, e, &opts, &t, Some(&gapped)).expect("the gap");
        let mask = gapped.rasterise(&g);
        let n = p.len();
        for (i, w) in p.windows(2).enumerate() {
            for k in 0..=20 {
                let f = k as f64 / 20.0;
                let q = (
                    w[0].0 + f * (w[1].0 - w[0].0),
                    w[0].1 + f * (w[1].1 - w[0].1),
                );
                // The planner's rule: the sample's cell, by its centre.
                let (ix, iy) = g.cell_of(q.0, q.1).unwrap();
                let c = g.center(ix, iy);
                assert!(
                    !crate::zones::footprint_touches(&mask, &FP, c.0, c.1, 0.0),
                    "segment {i} of {n} at {q:?}"
                );
            }
        }
    }

    /// The base inside a zone (a new set over it, or a fix that moved it): refused as such,
    /// where without the zone the same start plans. Off the grid is still off the grid.
    #[test]
    fn a_start_inside_a_zone_is_start_in_keepout() {
        let g = floor();
        let z = zones(vec![square()]);
        let opts = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let goal = (0.5, 0.5);
        for start in [(3.5, 2.0), (2.95, 2.0), (2.8, 2.0)] {
            assert!(plan_with_zones(&g, &params(), start, goal, &opts, &t, None).is_ok());
            assert_eq!(
                plan_with_zones(&g, &params(), start, goal, &opts, &t, Some(&z)),
                Err(PlanError::StartInKeepout),
                "{start:?}"
            );
        }
        assert_eq!(
            plan_with_zones(&g, &params(), (-1.0, 2.0), goal, &opts, &t, Some(&z)),
            Err(PlanError::StartOffGrid)
        );
    }

    /// The bare distance from the outline to the zones along `path`, at quarter-cell samples on
    /// each segment's heading.
    fn depths(path: &[(f64, f64)], z: &ZoneLayer, fp: &Footprint) -> Vec<f64> {
        let bare = z.bare();
        path.windows(2)
            .flat_map(|w| {
                let th = (w[1].1 - w[0].1).atan2(w[1].0 - w[0].0);
                (0..=20).map(move |k| {
                    let f = f64::from(k) / 20.0;
                    (
                        w[0].0 + f * (w[1].0 - w[0].0),
                        w[0].1 + f * (w[1].1 - w[0].1),
                        th,
                    )
                })
            })
            .map(|(x, y, th)| bare.distance_m(fp, x, y, th))
            .collect()
    }

    /// Whether `path` leaves the margin without ever going deeper: the bare distance never
    /// shrinks (1 mm of slack) while the outline is on the mask, and once off it, it never comes
    /// back onto it (the planner's centre rule).
    fn leaves_without_deepening(path: &[(f64, f64)], z: &ZoneLayer, g: &Grid<i8>, fp: &Footprint) {
        let mask = z.rasterise(g);
        let d = depths(path, z, fp);
        let mut left = false;
        let mut k = 0;
        for w in path.windows(2) {
            let th = (w[1].1 - w[0].1).atan2(w[1].0 - w[0].0);
            for j in 0..=20 {
                let f = f64::from(j) / 20.0;
                let q = (
                    w[0].0 + f * (w[1].0 - w[0].0),
                    w[0].1 + f * (w[1].1 - w[0].1),
                );
                let on = crate::zones::covers_marked_centre(&mask, fp, q.0, q.1, th);
                assert!(!(left && on), "back on the margin at {q:?}: {path:?}");
                if !left && k > 0 {
                    assert!(d[k] >= d[k - 1] - 1e-3, "deeper at {q:?}: {:?}", &d[..=k]);
                }
                left |= !on;
                k += 1;
            }
        }
        assert!(left, "never left the margin: {path:?}");
    }

    /// A band of zone along y 0 .. 1.52 (not on a cell border), x 0.5 .. 5.5.
    fn ledge() -> Vec<[f64; 2]> {
        vec![[0.5, 0.0], [5.5, 0.0], [5.5, 1.52], [0.5, 1.52]]
    }

    /// The box facing away from the ledge, its padded rear edge (0.1107 m behind the axle) 0.04 m
    /// off the bare zone: inside the 0.10 m margin, off the zone. To a goal up and to the right
    /// it may not turn there (a rear corner would swing deeper), so it leads out straight up and
    /// turns past the margin, never deeper. A circle in the margin plans out too, and so does the
    /// box with its centre on a margin cell (0.30 m of margin).
    #[test]
    fn a_start_in_the_margin_plans_out_without_going_deeper() {
        let g = floor();
        let z = zones(vec![ledge()]);
        let boxed = PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..PlanOpts::default()
        };
        let up = std::f64::consts::FRAC_PI_2;
        let start = (1.5, 1.52 + 0.04 + 0.1107);
        let fp = crate::footprint::REFERENCE_BOX;
        let mask = z.rasterise(&g);
        assert!(z.touches(&mask, &fp, start.0, start.1, up), "in the margin");
        assert!(
            !z.bare()
                .touches(&z.bare().rasterise(&g), &fp, start.0, start.1, up)
        );
        let goal = (4.5, 3.0);
        let p = plan_with_zones(
            &g,
            &box_params(),
            start,
            goal,
            &boxed,
            &still(up, 0.0),
            Some(&z),
        )
        .expect("plans out of the margin");
        leaves_without_deepening(&p, &z, &g, &fp);
        let mut painted = g.clone();
        z.paint(&mut painted);
        assert_eq!(
            first_blocked(&p, &costmap(&painted, &box_params()), &fp),
            None,
            "the path check on the painted grid passes it"
        );
        // A circle (0.20 m) 0.05 m off the bare zone.
        let c = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let cs = (2.0, 1.52 + 0.05 + 0.20);
        assert!(z.touches(&mask, &FP, cs.0, cs.1, 0.0));
        let p = plan_with_zones(&g, &params(), cs, goal, &c, &still(0.0, 0.0), Some(&z))
            .expect("the circle plans out");
        leaves_without_deepening(&p, &z, &g, &FP);
        assert_eq!(first_blocked(&p, &costmap(&painted, &params()), &FP), None);
        // The centre on a margin cell: 0.30 m of margin, the zone behind the base (its rear edge
        // 0.1107 m back, 0.069 m off the zone).
        let wide = crate::zones::ZoneLayer::new(vec![ledge()], 0.30, 3).unwrap();
        let s = (1.5, 1.52 + 0.069 + 0.1107);
        let wmask = wide.rasterise(&g);
        let (sx, sy) = g.cell_of(s.0, s.1).unwrap();
        assert!(wmask.at(sx, sy), "the centre on a margin cell");
        assert!(
            !wide
                .bare()
                .touches(&wide.bare().rasterise(&g), &fp, s.0, s.1, up)
        );
        let p = plan_with_zones(
            &g,
            &box_params(),
            s,
            (1.5, 3.5),
            &boxed,
            &still(up, up),
            Some(&wide),
        )
        .expect("plans out with its centre on the margin");
        leaves_without_deepening(&p, &wide, &g, &fp);
        let mut wpainted = g.clone();
        wide.paint(&mut wpainted);
        // Known limit: the start stands on a cell lethal in the fully painted grid, so the path
        // check there refuses it at once, as it refuses any start on an obstacle.
        assert_eq!(
            first_blocked(&p, &costmap(&wpainted, &box_params()), &fp),
            Some(s)
        );
    }

    /// The box's side over the bare zone (0.01 m into it), or a circle on it: refused.
    #[test]
    fn a_start_on_the_bare_zone_is_start_in_keepout() {
        let g = floor();
        let z = zones(vec![ledge()]);
        let boxed = PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..PlanOpts::default()
        };
        let goal = (4.5, 3.0);
        let start = (1.5, 1.52 - 0.01 + 0.315);
        assert!(
            plan_with_zones(
                &g,
                &box_params(),
                start,
                goal,
                &boxed,
                &still(0.0, 0.0),
                None
            )
            .is_ok()
        );
        assert_eq!(
            plan_with_zones(
                &g,
                &box_params(),
                start,
                goal,
                &boxed,
                &still(0.0, 0.0),
                Some(&z)
            ),
            Err(PlanError::StartInKeepout)
        );
        let c = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        assert_eq!(
            plan_with_zones(
                &g,
                &params(),
                (2.0, 1.70),
                goal,
                &c,
                &still(0.0, 0.0),
                Some(&z)
            ),
            Err(PlanError::StartInKeepout)
        );
    }

    /// The negative control: the box's side 0.15 m off the zone, past the margin and its cells,
    /// plans as it would without the zone.
    #[test]
    fn a_start_just_outside_the_margin_plans() {
        let g = floor();
        let z = zones(vec![ledge()]);
        let boxed = PlanOpts {
            footprint: crate::footprint::REFERENCE_BOX,
            ..PlanOpts::default()
        };
        let start = (1.5, 1.52 + 0.15 + 0.315);
        let fp = crate::footprint::REFERENCE_BOX;
        assert!(!z.touches(&z.rasterise(&g), &fp, start.0, start.1, 0.0));
        let p = plan_with_zones(
            &g,
            &box_params(),
            start,
            (4.5, 3.0),
            &boxed,
            &still(0.0, 0.0),
            Some(&z),
        )
        .expect("plans");
        let d = depths(&p, &z, &fp);
        assert!(d.iter().all(|&d| d > 0.1), "{d:?}");
    }

    /// The 0.7 m corridor of `long_corridor` built of zones instead of walls (0.94 m between the
    /// bare zones: the box fits with its margin, its corner circle does not): no turn there and
    /// no lead-out, as with walls, but only the zones block it, so it is a keep-out failure.
    #[test]
    fn a_turn_blocked_only_by_zones_is_route_blocked_by_keepout() {
        let mut g = long_corridor();
        for y in (0..13).chain(27..40) {
            for x in 20..60 {
                g.data[y * g.width + x] = -10;
            }
        }
        let z = zones(vec![
            vec![[1.0, 0.1], [3.0, 0.1], [3.0, 0.53], [1.0, 0.53]],
            vec![[1.0, 1.47], [3.0, 1.47], [3.0, 1.9], [1.0, 1.9]],
        ]);
        let (start, goal) = ((1.625, 1.025), (0.45, 1.0));
        let t = turns(0.0, 0.0);
        let fp = crate::footprint::REFERENCE_BOX;
        assert!(!z.touches(&z.rasterise(&g), &fp, start.0, start.1, 0.0));
        let mut painted = g.clone();
        z.paint(&mut painted);
        assert_eq!(
            plan_turning(
                &costmap(&painted, &box_params()),
                start,
                goal,
                &box_opts(),
                &t
            ),
            Err(PlanError::TurnBlocked),
            "painted, the turn is blocked"
        );
        assert!(plan_with_zones(&g, &box_params(), start, goal, &box_opts(), &t, None).is_ok());
        assert_eq!(
            plan_with_zones(&g, &box_params(), start, goal, &box_opts(), &t, Some(&z)),
            Err(PlanError::RouteBlockedByKeepout)
        );
        // The control: the walled corridor with a zone far off stays an obstacle's TurnBlocked.
        let far = zones(vec![vec![[5.0, 0.2], [5.5, 0.2], [5.2, 0.5]]]);
        assert_eq!(
            plan_with_zones(
                &long_corridor(),
                &box_params(),
                start,
                goal,
                &box_opts(),
                &t,
                Some(&far)
            ),
            Err(PlanError::TurnBlocked)
        );
    }

    /// The goal cell inscribed only by a zone's margin cells (the costmap's 0.20 m circle against
    /// a 0.10 m footprint, so the footprint check passes and the snap, with no tolerance, does
    /// not): a keep-out failure. A goal on a wall stays GoalInLethal.
    #[test]
    fn a_goal_inscribed_only_by_a_zone_is_goal_in_keepout() {
        let g = floor();
        let z = zones(vec![vec![[3.02, 1.5], [4.0, 1.5], [4.0, 2.5], [3.02, 2.5]]]);
        let small = PlanOpts {
            footprint: Footprint::Circle { radius_m: 0.10 },
            goal_tolerance_m: 0.0,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let goal = (2.775, 2.025);
        assert!(plan_with_zones(&g, &params(), (0.5, 2.0), goal, &small, &t, None).is_ok());
        let mut painted = g.clone();
        z.paint(&mut painted);
        assert_eq!(
            plan_turning(&costmap(&painted, &params()), (0.5, 2.0), goal, &small, &t),
            Err(PlanError::GoalInLethal),
            "painted, the goal cell is inscribed"
        );
        assert_eq!(
            plan_with_zones(&g, &params(), (0.5, 2.0), goal, &small, &t, Some(&z)),
            Err(PlanError::GoalInKeepout)
        );
        let mut walled = g.clone();
        wall_x(&mut walled, 20, 30..50);
        assert_eq!(
            plan_with_zones(
                &walled,
                &params(),
                (0.5, 2.0),
                (1.025, 2.025),
                &small,
                &t,
                Some(&z)
            ),
            Err(PlanError::GoalInLethal)
        );
    }

    /// The input contract: the logits must not carry the zones already. Painted twice, the
    /// band's route failure reads as an obstacle's NoPath (recoverable: cleared and retried
    /// forever) instead of RouteBlockedByKeepout.
    #[test]
    fn pre_painted_logits_lose_the_attribution() {
        let g = floor();
        let opts = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let (s, e) = ((0.5, 2.0), (5.5, 2.0));
        let band = zones(vec![vec![[2.8, -1.0], [3.2, -1.0], [3.2, 5.0], [2.8, 5.0]]]);
        assert_eq!(
            plan_with_zones(&g, &params(), s, e, &opts, &t, Some(&band)),
            Err(PlanError::RouteBlockedByKeepout)
        );
        let mut pre = g.clone();
        band.paint(&mut pre);
        let misused = plan_with_zones(&pre, &params(), s, e, &opts, &t, Some(&band));
        assert_eq!(misused, Err(PlanError::NoPath));
        assert!(misused.unwrap_err().is_recoverable());
    }

    /// A plan the painted solve accepts but whose outline crosses a bare zone is refused: here
    /// the costmap's 0.05 m circle passes a 0.3 m gap the 0.20 m footprint does not fit.
    #[test]
    fn a_plan_whose_outline_enters_a_bare_zone_is_route_blocked_by_keepout() {
        let g = floor();
        let thin = CostParams {
            footprint: Footprint::Circle { radius_m: 0.05 },
            ..params()
        };
        let opts = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let t = still(0.0, 0.0);
        let gap = crate::zones::ZoneLayer::new(
            vec![
                vec![[2.8, -1.0], [3.2, -1.0], [3.2, 1.86], [2.8, 1.86]],
                vec![[2.8, 2.16], [3.2, 2.16], [3.2, 5.0], [2.8, 5.0]],
            ],
            0.0,
            3,
        )
        .unwrap();
        let (s, e) = ((0.5, 2.0), (5.5, 2.0));
        let mut painted = g.clone();
        gap.paint(&mut painted);
        assert!(plan_turning(&costmap(&painted, &thin), s, e, &opts, &t).is_ok());
        assert_eq!(
            plan_with_zones(&g, &thin, s, e, &opts, &t, Some(&gap)),
            Err(PlanError::RouteBlockedByKeepout)
        );
        // On the start's heading along the first segment: a box facing the zone's cells (from y
        // 2.40) 0.02 m short of them (nose 0.3507), sliding along, stays clear; facing along it it
        // is clear too; a segment whose start heading puts the nose over a zone further along is
        // caught.
        let z = zones(vec![vec![[2.0, 2.42], [3.0, 2.42], [3.0, 3.0], [2.0, 3.0]]]);
        let bare = z.bare();
        let bm = bare.rasterise(&g);
        let fp = crate::footprint::REFERENCE_BOX;
        let up = std::f64::consts::FRAC_PI_2;
        let path = [(1.0, 2.40 - 0.3507 - 0.02), (2.5, 2.40 - 0.3507 - 0.02)];
        assert!(!enters_bare(&path, &bare, &bm, &fp, up, g.res));
        assert!(!enters_bare(&path, &bare, &bm, &fp, 0.0, g.res));
        let closer = [(1.0, 2.40 - 0.3507 + 0.01), (2.5, 2.40 - 0.3507 + 0.01)];
        assert!(!enters_bare(&closer, &bare, &bm, &fp, 0.0, g.res));
        assert!(enters_bare(&closer, &bare, &bm, &fp, up, g.res));
    }

    /// `Some` of a layer with no polygons is `None`, result for result.
    #[test]
    fn an_empty_layer_is_no_layer() {
        let g = floor();
        let empty = crate::zones::ZoneLayer::new(vec![], 0.1, 1).unwrap();
        let mut walled = g.clone();
        wall_x(&mut walled, 60, 0..80);
        let opts = PlanOpts {
            footprint: FP,
            ..PlanOpts::default()
        };
        let boxed = box_opts();
        let cases = [
            (&g, (0.5, 2.0), (5.5, 2.0), opts),
            (&walled, (0.5, 2.0), (5.5, 2.0), opts),
            (&g, (0.5, 2.0), (3.0, 2.0), boxed),
            (&g, (-1.0, 2.0), (3.0, 2.0), opts),
            (&g, (0.5, 2.0), (30.0, 2.0), opts),
        ];
        for (grid, s, e, o) in cases {
            for t in [still(0.0, 0.0), still(std::f64::consts::PI, 1.0)] {
                assert_eq!(
                    plan_with_zones(grid, &params(), s, e, &o, &t, Some(&empty)),
                    plan_with_zones(grid, &params(), s, e, &o, &t, None),
                    "{s:?} -> {e:?}"
                );
            }
        }
    }
}
