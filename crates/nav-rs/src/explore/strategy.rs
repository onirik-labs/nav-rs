//! Where to look next: the [`Strategy`] trait, the two the crate has, and [`Toward`] places.

use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_4, PI, TAU};

use super::{FRONTIER_REACH_M, Known, edge_within, facing, largest_first, nearest_where, roomy};
use crate::cells::is_occupied;
use crate::check::{non_negative, positive};
use crate::{Grid, Pose2, wrap};

/// A goal and what it is expected to show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Offer {
    pub goal: Pose2,
    /// Floor it may show for the first time, m2.
    pub gain_m2: f64,
}

/// Where to look next. The [`super::Explorer`] asks it for goals, drops those that no path
/// reaches or that have shown nothing before, and takes the one with the most gain for its time:
/// a strategy decides what is worth seeing, never what is safe.
pub trait Strategy {
    /// Goals for a base at `from`, in any order. The base may turn anywhere `clearance_m` is
    /// [`known_free`](super::known_free); a goal elsewhere may not be reached.
    fn offers(&mut self, known: &Known, from: Pose2, clearance_m: f64) -> Vec<Offer>;

    /// Refuse settings it cannot work with: [`super::Explorer::new`] asks.
    fn validate(&self) -> Result<(), String> {
        Ok(())
    }

    /// Turned by no more than this, a view from one spot shows the same floor, rad.
    fn same_rad(&self) -> f64 {
        0.35
    }

    /// Whether `goal`, set earlier and still running, has something left to show. When it says
    /// false the [`super::Explorer`] takes the next goal without driving to the end of this one.
    fn still_shows(&self, _known: &Known, _goal: Pose2) -> bool {
        true
    }

    /// The place the exploration is for, if there is one: see [`Toward`].
    fn target(&self) -> Option<(f64, f64)> {
        None
    }

    /// The base is at the target. Sets the next one; false if there is none, and nothing changes.
    fn next_target(&mut self) -> bool {
        false
    }
}

/// So a strategy can be picked at run time.
impl<S: Strategy + ?Sized> Strategy for Box<S> {
    fn offers(&mut self, known: &Known, from: Pose2, clearance_m: f64) -> Vec<Offer> {
        (**self).offers(known, from, clearance_m)
    }

    fn validate(&self) -> Result<(), String> {
        (**self).validate()
    }

    fn same_rad(&self) -> f64 {
        (**self).same_rad()
    }

    fn still_shows(&self, known: &Known, goal: Pose2) -> bool {
        (**self).still_shows(known, goal)
    }

    fn target(&self) -> Option<(f64, f64)> {
        (**self).target()
    }

    fn next_target(&mut self) -> bool {
        (**self).next_target()
    }
}

/// The goals of `inner` on the way to places, one after the other, which may lie in floor nobody
/// has seen.
///
/// The [`super::Explorer`] takes goals nearer the target than the base first, and the others when
/// no way leads to any of those: the way may lead round. Once the target is seen floor it is the
/// goal, if a path reaches it. The base passes it without a stop, and the run ends at the last one
/// with [`super::End::Reached`]. A target never seen as floor or never reached leaves the ends of
/// `inner` alone. Without a target it is `inner`.
#[derive(Clone, Debug, PartialEq)]
pub struct Toward<S> {
    pub inner: S,
    /// x and y on the map, m: those still ahead.
    pub targets: VecDeque<(f64, f64)>,
}

impl<S: Strategy> Strategy for Toward<S> {
    fn offers(&mut self, known: &Known, from: Pose2, clearance_m: f64) -> Vec<Offer> {
        self.inner.offers(known, from, clearance_m)
    }

    fn validate(&self) -> Result<(), String> {
        let finite = |t: &&(f64, f64)| t.0.is_finite() && t.1.is_finite();
        if let Some((x, y)) = self.targets.iter().find(|t| !finite(t)) {
            return Err(format!("targets must be finite, got ({x}, {y})"));
        }
        self.inner.validate()
    }

    fn same_rad(&self) -> f64 {
        self.inner.same_rad()
    }

    fn still_shows(&self, known: &Known, goal: Pose2) -> bool {
        self.inner.still_shows(known, goal)
    }

    fn target(&self) -> Option<(f64, f64)> {
        self.targets.front().copied()
    }

    fn next_target(&mut self) -> bool {
        let more = self.targets.len() > 1;
        if more {
            self.targets.pop_front();
        }
        more
    }
}

/// The edges of the seen floor (Yamauchi, CIRA 1997), for a sensor that looks all round.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct Frontiers {
    /// The fewest cells a frontier counts with.
    pub min_cells: usize,
    /// A goal this near the base is left out: it would be reached at once and show nothing, m.
    pub reached_m: f64,
    /// Leave a goal for the next one as soon as no edge is left near it: a sensor with a long sight
    /// has seen from afar what the goal was to show.
    pub drop_seen: bool,
}

/// An edge moves on while the base drives up to it: one this much farther from the goal than
/// [`FRONTIER_REACH_M`] is still the goal's own, m.
const EDGE_SPARE_M: f64 = 0.5;

impl Default for Frontiers {
    fn default() -> Self {
        Self {
            min_cells: 8,
            reached_m: 0.25,
            drop_seen: false,
        }
    }
}

impl Strategy for Frontiers {
    fn offers(&mut self, known: &Known, from: Pose2, clearance_m: f64) -> Vec<Offer> {
        let g = known.floor();
        let room = roomy(g, clearance_m);
        let free =
            |x, y| nearest_where(g, x, y, FRONTIER_REACH_M, |ix, iy| room[iy * g.width + ix]);
        let far = |p: &Pose2| (p.x_m - from.x_m).hypot(p.y_m - from.y_m) > self.reached_m;
        // All of them, not `MAX_FRONTIERS`: the largest may be out of reach or have shown nothing.
        largest_first(g, from, self.min_cells, free)
            .flat_map(|f| {
                // What lies behind an edge is not known: its length, as deep as a goal may be
                // from it.
                let gain_m2 = f.cells as f64 * g.res * FRONTIER_REACH_M;
                // Beside its middle, and beside its nearest cell: `approach_goal`.
                let near = free(f.nearest.0, f.nearest.1).map(|at| facing(at, f.nearest));
                [Some(f.goal), near]
                    .into_iter()
                    .flatten()
                    // The middle of an edge that runs round the base can be far from all of it.
                    .filter(|p| far(p) && self.still_shows(known, *p))
                    .map(move |goal| Offer { goal, gain_m2 })
            })
            .collect()
    }

    fn still_shows(&self, known: &Known, goal: Pose2) -> bool {
        let reach_m = FRONTIER_REACH_M + EDGE_SPARE_M;
        !self.drop_seen || edge_within(known.floor(), goal.x_m, goal.y_m, reach_m)
    }

    fn validate(&self) -> Result<(), String> {
        non_negative(&[("reached_m", self.reached_m)])
    }
}

/// What a sensor sees of the floor: a cone ahead of it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Cone {
    /// Where it looks from, ahead of the base's turning centre, m.
    pub ahead_m: f64,
    /// The nearest and the farthest floor it sees, m from there.
    pub near_m: f64,
    pub far_m: f64,
    /// To each side of straight ahead, rad.
    pub half_angle_rad: f64,
}

impl Cone {
    /// Refuse a cone that sees nothing.
    pub fn validate(&self) -> Result<(), String> {
        non_negative(&[("near_m", self.near_m)])?;
        positive(&[
            ("far_m", self.far_m),
            ("half_angle_rad", self.half_angle_rad),
        ])?;
        if !self.ahead_m.is_finite() {
            return Err(format!("ahead_m must be finite, got {}", self.ahead_m));
        }
        if self.far_m <= self.near_m {
            return Err(format!(
                "far_m ({}) must be above near_m ({})",
                self.far_m, self.near_m
            ));
        }
        if self.half_angle_rad > PI {
            return Err(format!(
                "half_angle_rad must be at most pi, got {}",
                self.half_angle_rad
            ));
        }
        Ok(())
    }

    /// The smallest circle round it: how far ahead of the turning centre its own lies, and its
    /// radius, m.
    fn circle(&self) -> (f64, f64) {
        let (s, c) = self.half_angle_rad.sin_cos();
        let (mid, radius) = if self.half_angle_rad <= FRAC_PI_4 {
            (0.5 / c, 0.5 / c)
        } else {
            (c.max(0.0), if c > 0.0 { s } else { 1.0 })
        };
        (self.ahead_m + mid * self.far_m, radius * self.far_m)
    }

    /// Calls `see` with the index of the cells in the cone from a base at `q`, up to and with
    /// the first on each ray that `stops` it. A cell may come more than once. A grid without
    /// cells or a resolution shows nothing.
    pub fn look<T: Copy>(
        &self,
        g: &Grid<T>,
        q: Pose2,
        stops: impl Fn(usize) -> bool,
        mut see: impl FnMut(usize),
    ) {
        // No ray is longer than the grid, nor a cone wider than a turn, whatever the fields say:
        // a grid with no size gets two rays that end at once.
        let far_m = self
            .far_m
            .min((g.width as f64).hypot(g.height as f64) * g.res);
        let half_angle_rad = self.half_angle_rad.min(PI);
        let (s, c) = q.theta_rad.sin_cos();
        // In cells from the grid's corner: a division a sample is most of what a ray costs.
        let ex = (q.x_m + self.ahead_m * c - g.origin_x) / g.res;
        let ey = (q.y_m + self.ahead_m * s - g.origin_y) / g.res;
        let step = g.res * 0.5;
        // A cell apart at the far end: twice as many would add half a percent of the cells.
        let rays = (2.0 * half_angle_rad * far_m / g.res).ceil().max(1.0) as usize;
        let steps = (far_m / step) as usize;
        let near = (self.near_m / step).ceil() as usize;
        let (w, h) = (g.width as i32, g.height as i32);
        for r in 0..=rays {
            let side = r as f64 / rays as f64 * 2.0 - 1.0;
            let (s, c) = (q.theta_rad + side * half_angle_rad).sin_cos();
            for k in 0..=steps {
                let d = k as f64 * 0.5;
                let (x, y) = (ex + d * c, ey + d * s);
                // Truncated toward 0, so the sign is asked first.
                let (ix, iy) = (x as i32, y as i32);
                if !(x >= 0.0 && y >= 0.0) || ix >= w || iy >= h {
                    break;
                }
                let i = iy as usize * g.width + ix as usize;
                if k >= near {
                    see(i);
                }
                if stops(i) {
                    break;
                }
            }
        }
    }
}

/// The next best view for a sensor that sees a [`Cone`] of floor: spots inside the floor already
/// seen (Gonzalez-Banos and Latombe, IJRR 2002), the heading being part of the view (Bircher et
/// al., ICRA 2016).
#[derive(Clone, Debug, PartialEq)]
pub struct Views {
    cone: Cone,
    /// The view that saw each cell last, so that none counts twice.
    stamps: Vec<u32>,
    view: u32,
}

impl Views {
    /// Refuses what [`Cone::validate`] does.
    pub fn new(cone: Cone) -> Result<Self, String> {
        cone.validate()?;
        Ok(Self {
            cone,
            stamps: Vec::new(),
            view: 0,
        })
    }

    fn gain_m2(&mut self, known: &Known, q: Pose2) -> f64 {
        let (g, unseen) = (known.floor(), known.unseen());
        if self.stamps.len() != g.data.len() || self.view == u32::MAX {
            self.stamps = vec![0; g.data.len()];
            self.view = 0;
        }
        self.view += 1;
        let mut cells = 0u32;
        self.cone.look(
            g,
            q,
            |i| is_occupied(g.data[i]),
            |i| {
                if self.stamps[i] != self.view {
                    self.stamps[i] = self.view;
                    cells += u32::from(unseen.data[i]);
                }
            },
        );
        f64::from(cells) * g.res * g.res
    }

    /// One spot to turn at in each square of half the cone's depth, the nearest to its middle:
    /// views from spots closer than that show much the same.
    fn spots(&self, g: &Grid<i8>, clearance_m: f64) -> Vec<(f64, f64)> {
        let room = roomy(g, clearance_m);
        let side = (self.cone.far_m - self.cone.near_m) / 2.0;
        let n = ((side / g.res).round() as usize).max(1);
        let mut out = Vec::new();
        for by in (0..g.height).step_by(n) {
            for bx in (0..g.width).step_by(n) {
                let (mx, my) = g.center(bx + n / 2, by + n / 2);
                let off = |p: &(f64, f64)| (p.0 - mx).hypot(p.1 - my);
                out.extend(
                    (by..(by + n).min(g.height))
                        .flat_map(|y| (bx..(bx + n).min(g.width)).map(move |x| (x, y)))
                        .filter(|&(x, y)| room[y * g.width + x])
                        .map(|(x, y)| g.center(x, y))
                        .min_by(|a, b| off(a).total_cmp(&off(b))),
                );
            }
        }
        out
    }
}

impl Strategy for Views {
    fn offers(&mut self, known: &Known, from: Pose2, clearance_m: f64) -> Vec<Offer> {
        let g = known.floor();
        let headings = (TAU / self.cone.half_angle_rad).ceil() as usize;
        let mut spots = self.spots(g, clearance_m);
        spots.push((from.x_m, from.y_m));
        let any_near = any_near(known.unseen());
        let (mid_m, radius_m) = self.cone.circle();
        let mut out = Vec::new();
        for (x_m, y_m) in spots {
            for k in 0..headings {
                let goal = Pose2 {
                    x_m,
                    y_m,
                    theta_rad: wrap(from.theta_rad + k as f64 * TAU / headings as f64),
                };
                let (s, c) = goal.theta_rad.sin_cos();
                if !any_near(x_m + mid_m * c, y_m + mid_m * s, radius_m) {
                    continue;
                }
                let gain_m2 = self.gain_m2(known, goal);
                if gain_m2 > 0.0 {
                    out.push(Offer { goal, gain_m2 });
                }
            }
        }
        out
    }

    /// Half the cone's half angle: three quarters of the floor in both views are the same, and
    /// the next heading offered is farther off.
    fn same_rad(&self) -> f64 {
        self.cone.half_angle_rad / 2.0
    }
}

/// Whether `g` is true anywhere within `reach` of `(x, y)` along x and y, in four reads each:
/// casting rays for views that can show nothing new is most of what a large map would cost.
fn any_near(g: &Grid<bool>) -> impl Fn(f64, f64, f64) -> bool {
    let (w, h) = (g.width, g.height);
    // How many are true below and left of each corner.
    let mut sums = vec![0u32; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0;
        for x in 0..w {
            row += u32::from(g.data[y * w + x]);
            sums[(y + 1) * (w + 1) + x + 1] = sums[y * (w + 1) + x + 1] + row;
        }
    }
    let (ox, oy, res) = (g.origin_x, g.origin_y, g.res);
    move |x, y, reach| {
        // The first cell of the range and the one past its last, on the grid.
        let range = |at: f64, n: usize| {
            let cell = |v: f64| (v / res).floor();
            let last = (cell(at + reach) + 1.0).max(0.0) as usize;
            ((cell(at - reach).max(0.0) as usize).min(n), last.min(n))
        };
        let ((x0, x1), (y0, y1)) = (range(x - ox, w), range(y - oy, h));
        let below = |x: usize, y: usize| sums[y * (w + 1) + x];
        below(x1, y1) + below(x0, y0) > below(x0, y1) + below(x1, y0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cells::GRID_UNKNOWN;
    use crate::explore::known_free;
    use crate::test_support::{OCC, SEEN_FREE, floor, pose};

    const CONE: Cone = Cone {
        ahead_m: 0.2,
        near_m: 0.8,
        far_m: 1.9,
        half_angle_rad: 0.75,
    };

    /// 6 x 4 m, the floor seen up to x = 3 m.
    fn half() -> Grid<i8> {
        let mut g = floor();
        for i in 0..g.data.len() {
            if i % g.width >= 60 {
                g.data[i] = GRID_UNKNOWN;
            }
        }
        g
    }

    #[test]
    fn a_cone_sees_its_own_area_of_open_floor() {
        let known = Known::of_floor(Grid::new(0.0, 0.0, 0.05, 120, 80, GRID_UNKNOWN));
        let mut v = Views::new(CONE).unwrap();
        let area = CONE.half_angle_rad * (CONE.far_m.powi(2) - CONE.near_m.powi(2));
        // A cell on the rim counts whole.
        let arcs = 2.0 * CONE.half_angle_rad * (CONE.far_m + CONE.near_m);
        let rim = (arcs + 2.0 * (CONE.far_m - CONE.near_m)) * 0.05;
        for deg in [0.0, 30.0, 90.0, -135.0] {
            let gain = v.gain_m2(&known, pose(3.0, 2.0, deg));
            assert!(gain > area && gain < area + rim, "{deg}: {gain} of {area}");
        }
    }

    #[test]
    fn a_cone_looks_no_farther_than_the_grid_and_at_no_grid_without_size() {
        let long = Cone {
            far_m: 1e4,
            half_angle_rad: 1e4,
            ..CONE
        };
        let looks = |g: &Grid<i8>| {
            let mut n = 0;
            long.look(g, pose(1.0, 1.0, 0.0), |_| false, |_| n += 1);
            n
        };
        // 7.2 m corner to corner: 907 rays of at most 288 samples.
        assert!((1..300_000).contains(&looks(&floor())));
        for g in [
            Grid::default(),
            Grid {
                res: 0.0,
                ..floor()
            },
        ] {
            assert_eq!(looks(&g), 0);
            let known = Known::of_floor(g);
            let at = pose(0.0, 0.0, 0.0);
            assert!(Views::new(CONE).unwrap().offers(&known, at, 0.5).is_empty());
            assert!(Frontiers::default().offers(&known, at, 0.5).is_empty());
        }
    }

    #[test]
    fn views_that_can_show_nothing_new_cost_no_rays_and_no_offer() {
        let mut g = floor();
        // One corner of the floor is not seen, and a speck.
        for i in (0..g.data.len()).filter(|i| i % 120 >= 110 && i / 120 >= 70 || *i == 30 * 121) {
            g.data[i] = GRID_UNKNOWN;
        }
        let known = Known::of_floor(g);
        let from = pose(1.02, 3.01, 50.0);
        for half_angle_rad in [0.2, 0.75, 1.2, 2.5] {
            let cone = Cone {
                half_angle_rad,
                ..CONE
            };
            let mut v = Views::new(cone).unwrap();
            let offers = v.offers(&known, from, 0.5);
            let cast = v.view as usize;
            let headings = (TAU / half_angle_rad).ceil() as usize;
            let mut spots = v.spots(known.floor(), 0.5);
            spots.push((from.x_m, from.y_m));
            let gains = spots.iter().flat_map(|&(x, y)| {
                (0..headings).map(move |k| {
                    let turn = 360.0 * k as f64 / headings as f64;
                    pose(x, y, from.theta_rad.to_degrees() + turn)
                })
            });
            let worth = gains.filter(|q| v.gain_m2(&known, *q) > 0.0).count();
            assert_eq!(offers.len(), worth, "{half_angle_rad}");
            assert!(cast < spots.len() * headings, "{half_angle_rad}");
        }
    }

    #[test]
    fn a_wall_hides_the_floor_behind_it() {
        let mut g = half();
        for iy in 0..g.height {
            g.data[iy * g.width + 60] = OCC;
        }
        let mut v = Views::new(CONE).unwrap();
        assert_eq!(v.gain_m2(&Known::of_floor(g), pose(2.0, 2.0, 0.0)), 0.0);
        assert!(v.gain_m2(&Known::of_floor(half()), pose(2.0, 2.0, 0.0)) > 0.5);
    }

    #[test]
    fn the_best_view_stands_on_seen_floor_and_looks_past_its_edge() {
        let known = Known::of_floor(half());
        let from = pose(1.0, 2.0, 180.0);
        let mut v = Views::new(CONE).unwrap();
        let offers = v.offers(&known, from, 0.5);
        let best = offers
            .iter()
            .max_by(|a, b| a.gain_m2.total_cmp(&b.gain_m2))
            .unwrap();
        assert!(best.goal.theta_rad.cos() > 0.7, "{best:?}");
        // A turn where the base stands is a view too.
        assert!(
            offers
                .iter()
                .any(|o| (o.goal.x_m, o.goal.y_m) == (1.0, 2.0))
        );
        for o in &offers {
            let at = (o.goal.x_m, o.goal.y_m);
            assert!(at == (1.0, 2.0) || known_free(known.floor(), at.0, at.1, 0.5));
        }
    }

    #[test]
    fn a_frontier_offers_its_goal_and_the_longer_edge_gains_more() {
        let mut g = half();
        // A second edge, 1 m long, in the west wall's place.
        for iy in 30..50 {
            g.data[iy * g.width] = GRID_UNKNOWN;
        }
        let offers = Frontiers::default().offers(&Known::of_floor(g), pose(1.5, 1.0, 0.0), 0.4);
        let gain = |east: bool| {
            let side = offers.iter().filter(|o| (o.goal.x_m > 1.5) == east);
            side.map(|o| o.gain_m2).fold(0.0, f64::max)
        };
        assert!(gain(true) > gain(false) && gain(false) > 0.0, "{offers:?}");
        let seen = half();
        let on_seen = |o: &Offer| seen.at_xy(o.goal.x_m, o.goal.y_m) == Some(SEEN_FREE);
        assert!(offers.iter().all(on_seen), "{offers:?}");
    }

    #[test]
    fn a_frontier_all_round_the_base_is_looked_at_from_its_nearest_side() {
        // 2.4 m of seen floor each way: the middle of its edge is where the base stands.
        let mut g = Grid::new(0.0, 0.0, 0.05, 80, 80, GRID_UNKNOWN);
        for iy in 16..64 {
            g.data[iy * 80 + 16..iy * 80 + 64].fill(SEEN_FREE);
        }
        let offers = Frontiers::default().offers(&Known::of_floor(g), pose(2.0, 2.0, 0.0), 0.4);
        assert_eq!(offers.len(), 1, "{offers:?}");
        let goal = offers[0].goal;
        assert!((goal.x_m - 2.0).hypot(goal.y_m - 2.0) > 0.5, "{goal:?}");
    }

    #[test]
    fn a_goal_to_be_dropped_at_once_is_not_offered() {
        // Seen 3 m round (5, 5): the middle of that edge is where nothing is left to see.
        let mut g = Grid::new(0.0, 0.0, 0.05, 200, 200, GRID_UNKNOWN);
        for i in 0..g.data.len() {
            let (x, y) = g.center(i % 200, i / 200);
            if (x - 5.0).hypot(y - 5.0) < 3.0 {
                g.data[i] = SEEN_FREE;
            }
        }
        let known = Known::of_floor(g);
        for (drop_seen, goals) in [(false, 2), (true, 1)] {
            let mut s = Frontiers {
                drop_seen,
                ..Frontiers::default()
            };
            let offers = s.offers(&known, pose(6.0, 5.0, 0.0), 0.5);
            assert_eq!(offers.len(), goals, "{offers:?}");
            assert!(offers.iter().all(|o| s.still_shows(&known, o.goal)));
        }
    }

    #[test]
    fn a_neighbouring_heading_is_another_view() {
        for half_angle_rad in [0.2, 0.7, 3.0] {
            let cone = Cone {
                half_angle_rad,
                ..CONE
            };
            let v: Box<dyn Strategy> = Box::new(Views::new(cone).unwrap());
            let apart = TAU / (TAU / half_angle_rad).ceil();
            assert!(v.same_rad() < apart, "{half_angle_rad}");
        }
    }

    #[test]
    fn toward_a_place_refuses_and_tells_views_apart_as_its_inner_strategy_does() {
        let inner = Views::new(Cone {
            half_angle_rad: 0.2,
            ..CONE
        });
        let toward = |targets: &[(f64, f64)]| Toward {
            inner: inner.clone().unwrap(),
            targets: targets.iter().copied().collect(),
        };
        assert_eq!(toward(&[]).same_rad(), 0.1);
        assert!(toward(&[(-9.0, 9.0)]).validate().is_ok());
        for bad in [(f64::NAN, 0.0), (0.0, f64::INFINITY)] {
            assert!(toward(&[(1.0, 1.0), bad]).validate().is_err(), "{bad:?}");
        }
        let inner = Frontiers {
            reached_m: f64::NAN,
            ..Frontiers::default()
        };
        let targets = VecDeque::new();
        assert!(Toward { inner, targets }.validate().is_err());
    }

    #[test]
    fn a_cone_that_sees_nothing_is_refused() {
        for bad in [
            Cone { far_m: 0.8, ..CONE },
            Cone {
                near_m: -0.1,
                ..CONE
            },
            Cone {
                half_angle_rad: 4.0,
                ..CONE
            },
            Cone {
                ahead_m: f64::NAN,
                ..CONE
            },
        ] {
            assert!(Views::new(bad).is_err(), "{bad:?}");
        }
    }
}
