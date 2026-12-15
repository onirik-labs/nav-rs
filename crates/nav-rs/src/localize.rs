//! Refining a pose that is roughly right against a reference map: a correlative scan matcher, a
//! gate that refuses the matches it cannot trust, and agreement across motion before a correction
//! is adopted.
//!
//! The correction is `map <- odom`: `pose_in_map = correction.compose(pose_in_odom)`. Nothing here
//! finds a pose from nothing: the search is a window around the pose the prior gives.
//!
//! - [`Reference`]: a map prepared for matching. Scan points score against wall *faces* only
//!   (occupied cells with observed free floor beside them). A thick wall's inside and its unseen
//!   back are not faces, so a scan cannot sink into a wall and still score well.
//! - [`Reference::locate`]: a coarse lattice over the base's map pose (moved along the map's axes,
//!   turned about the base), a fine round around the best, the other basins refined the same way
//!   for the ratio, then the gate of [`MatchRefused`] in its order.
//! - [`Consensus`]: consecutive matches must put the base in the same place, judged at the newest
//!   odometry pose, and the base must have moved between the first and the last: from one spot a
//!   scan repeats the same view, which proves nothing new.
//! - [`Localizer`]: the two with the correction in force and a [`Quality`].

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::cells::GRID_UNKNOWN;

use crate::{Grid, Pose2, wrap};

/// How the matcher searches, gates and agrees. See the [module](self).
///
/// The defaults are scaled to a planar scan of a room-sized space: 5 cm cells, a few hundred
/// rays (the simulator's [`RangeSensor`](crate::sim::RangeSensor) casts 180 over a full turn, one
/// every 2 deg) and ranges up to about 6 m. In those units:
///
/// - Points: `max_points` (300) keeps such a scan whole and bounds the cost of a denser one;
///   `min_points` (60) is a third of it. `tangent_radius_m` (four cells) holds the neighbours
///   `tangent_min_neighbours` needs on a wall a few metres off, where rays land about 0.1 m apart.
/// - Directions: `direction_bin_rad` (15 deg) is wider than the scatter of a fitted wall
///   direction; `min_direction_gap_rad` is two bins, so two walls are told apart only when they
///   are clearly not parallel.
/// - Search: `coarse_xy_m` is two cells; `coarse_yaw_rad` (1.5 deg) moves a point 4 m off by about
///   the same 0.1 m. `fine_div` (3) puts the fine step under one cell. `tol_m` (0.30) covers one
///   coarse step plus one yaw step at the 6 m range, so the true pose scores from its nearest
///   lattice point.
/// - Gate: basins are apart beyond one coarse step (`basin_sep_m` three cells, `basin_sep_rad`
///   above `coarse_yaw_rad`); a plateau wider than three cells (`max_plateau_m`) does not pin the
///   pose. A point scores at most `1 + on_wall_bonus`; `min_score` is a quarter of a point's
///   distance score on average, and `min_basin_ratio` and `plateau_frac` compare whole scores.
/// - Agreement: matches agree within two cells and 2 deg; the odometry moves at least
///   `agree_min_motion_m` (about one second at the default 0.3 m/s top speed) or turns
///   `agree_min_motion_rad` between the first and the newest.
///
/// A sensor, a resolution or a space far from these wants its own values.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct LocalizeParams {
    /// Fewer points: not matched.
    pub min_points: usize,
    /// More are thinned evenly to this.
    pub max_points: usize,
    /// The neighbourhood a point's local direction is fitted over, m.
    pub tangent_radius_m: f64,
    /// Neighbours (the point included) a direction needs; fewer: the point has none.
    pub tangent_min_neighbours: usize,
    /// The direction histogram's bin over `[0, pi)`, rad.
    pub direction_bin_rad: f64,
    /// A second surface is at least this far from the main direction, rad.
    pub min_direction_gap_rad: f64,
    /// Points on a second surface direction; fewer: one wall, and a match slides along it.
    pub min_second_points: usize,
    /// A point this far from a wall face still counts, falling off linearly, m.
    pub tol_m: f64,
    /// Added for a point on a face cell.
    pub on_wall_bonus: f64,
    /// The coarse lattice's step, m.
    pub coarse_xy_m: f64,
    /// The coarse lattice's turn step, rad.
    pub coarse_yaw_rad: f64,
    /// The fine round's step is the coarse step over this.
    pub fine_div: u32,
    /// Other basins refined for the ratio.
    pub runners_up: usize,
    /// The best score per point; under it: no overlap.
    pub min_score: f64,
    /// A candidate farther than this from the best ...
    pub basin_sep_m: f64,
    /// ... or turned more than this, rad, is another basin.
    pub basin_sep_rad: f64,
    /// The best over the best other basin must reach this.
    pub min_basin_ratio: f64,
    /// A candidate scoring this share of the best is on its plateau.
    pub plateau_frac: f64,
    /// The plateau may be this wide, m.
    pub max_plateau_m: f64,
    /// The winner must be this far inside the window along x and y, m ...
    pub edge_margin_m: f64,
    /// ... and this far inside it in heading, rad.
    pub edge_margin_rad: f64,
    /// A reference needs this many occupied cells ...
    pub min_map_occupied: usize,
    /// ... and this many observed free ones.
    pub min_map_free: usize,
    /// Gated matches in a row before one is adopted.
    pub agree_n: usize,
    /// Each placing the base within this of the first, m ...
    pub agree_m: f64,
    /// ... and this, rad.
    pub agree_rad: f64,
    /// The odometry must have moved this far from the first to the newest, m ...
    pub agree_min_motion_m: f64,
    /// ... or turned this much, rad.
    pub agree_min_motion_rad: f64,
    /// Updates between the first and the newest.
    pub agree_min_span: u64,
    /// Updates with neither an adoption nor a confirming match: [`Quality::Uncertain`].
    pub stale_after: u64,
    /// The same: [`Quality::Lost`].
    pub lost_after: u64,
}

impl Default for LocalizeParams {
    fn default() -> Self {
        Self {
            min_points: 60,
            max_points: 300,
            tangent_radius_m: 0.20,
            tangent_min_neighbours: 3,
            direction_bin_rad: 15f64.to_radians(),
            min_direction_gap_rad: 30f64.to_radians(),
            min_second_points: 12,
            tol_m: 0.30,
            on_wall_bonus: 0.25,
            coarse_xy_m: 0.10,
            coarse_yaw_rad: 1.5f64.to_radians(),
            fine_div: 3,
            runners_up: 3,
            min_score: 0.25,
            basin_sep_m: 0.15,
            basin_sep_rad: 2.5f64.to_radians(),
            min_basin_ratio: 1.03,
            plateau_frac: 0.98,
            max_plateau_m: 0.15,
            edge_margin_m: 0.10,
            edge_margin_rad: 1.5f64.to_radians(),
            min_map_occupied: 200,
            min_map_free: 2000,
            agree_n: 3,
            agree_m: 0.10,
            agree_rad: 2f64.to_radians(),
            agree_min_motion_m: 0.30,
            agree_min_motion_rad: 10f64.to_radians(),
            agree_min_span: 2,
            stale_after: 30,
            lost_after: 120,
        }
    }
}

impl LocalizeParams {
    /// Refuse a set the matcher cannot run with.
    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("tangent_radius_m", self.tangent_radius_m),
            ("direction_bin_rad", self.direction_bin_rad),
            ("tol_m", self.tol_m),
            ("coarse_xy_m", self.coarse_xy_m),
            ("coarse_yaw_rad", self.coarse_yaw_rad),
        ];
        for (name, v) in positive {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("{name} {v} must be finite and > 0"));
            }
        }
        let non_negative = [
            ("min_direction_gap_rad", self.min_direction_gap_rad),
            ("on_wall_bonus", self.on_wall_bonus),
            ("min_score", self.min_score),
            ("basin_sep_m", self.basin_sep_m),
            ("basin_sep_rad", self.basin_sep_rad),
            ("min_basin_ratio", self.min_basin_ratio),
            ("max_plateau_m", self.max_plateau_m),
            ("edge_margin_m", self.edge_margin_m),
            ("edge_margin_rad", self.edge_margin_rad),
            ("agree_m", self.agree_m),
            ("agree_rad", self.agree_rad),
            ("agree_min_motion_m", self.agree_min_motion_m),
            ("agree_min_motion_rad", self.agree_min_motion_rad),
        ];
        for (name, v) in non_negative {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("{name} {v} must be finite and >= 0"));
            }
        }
        if self.direction_bin_rad > PI {
            return Err(format!(
                "direction_bin_rad {} must be at most pi",
                self.direction_bin_rad
            ));
        }
        if !(self.plateau_frac > 0.0 && self.plateau_frac <= 1.0) {
            return Err(format!(
                "plateau_frac {} must be in (0, 1]",
                self.plateau_frac
            ));
        }
        if self.min_points == 0 || self.max_points < self.min_points {
            return Err(format!(
                "min_points {} must be >= 1 and at most max_points {}",
                self.min_points, self.max_points
            ));
        }
        if !(1..=64).contains(&self.fine_div) {
            return Err(format!("fine_div {} must be in 1..=64", self.fine_div));
        }
        if self.agree_n == 0 {
            return Err("agree_n must be >= 1".into());
        }
        if self.stale_after == 0 || self.lost_after < self.stale_after {
            return Err(format!(
                "stale_after {} must be >= 1 and at most lost_after {}",
                self.stale_after, self.lost_after
            ));
        }
        Ok(())
    }

    /// The poses the matcher scores for `w`: the coarse lattice, then a fine one round the best
    /// and round each runner-up. Counted as the matcher counts them, in floating point so no
    /// window can overflow the count; a caller can refuse a window too large to search.
    pub fn search_poses(&self, w: &SearchWindow) -> f64 {
        let (nx, nyaw) = self.coarse_steps(w);
        let coarse = (2.0 * nx + 1.0).powi(2) * (2.0 * nyaw + 1.0);
        let fine = (2.0 * f64::from(self.fine_div) + 1.0).powi(3);
        coarse + fine * (1.0 + (self.runners_up as f64).min(coarse))
    }

    /// Coarse steps each way across `w`, in position and in heading; capped so the lattice
    /// bounds fit an `i32`.
    fn coarse_steps(&self, w: &SearchWindow) -> (f64, f64) {
        (
            (w.xy_m / self.coarse_xy_m).ceil().min(1e4),
            (w.yaw_rad / self.coarse_yaw_rad).ceil().min(1e4),
        )
    }
}

/// How far from the prior the search looks: along each of the map's axes, and in heading.
///
/// The default (0.75 m, 8 deg) is several coarse steps of [`LocalizeParams`] each way: room for
/// the odometry to drift between two adopted corrections, at a cost the matcher bears every update.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct SearchWindow {
    pub xy_m: f64,
    pub yaw_rad: f64,
}

impl Default for SearchWindow {
    fn default() -> Self {
        Self {
            xy_m: 0.75,
            yaw_rad: 8f64.to_radians(),
        }
    }
}

impl SearchWindow {
    /// Refuse a window the matcher cannot search. `xy_m` must also exceed
    /// [`LocalizeParams::edge_margin_m`], or a match off the prior's position is refused as at
    /// the window's edge.
    pub fn validate(&self) -> Result<(), String> {
        for (name, v) in [("xy_m", self.xy_m), ("yaw_rad", self.yaw_rad)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("{name} {v} must be finite and > 0"));
            }
        }
        if self.yaw_rad > PI {
            return Err(format!("yaw_rad {} must be at most pi", self.yaw_rad));
        }
        Ok(())
    }
}

/// Why a map cannot be a [`Reference`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum MapRefused {
    /// No cells, a bad resolution, or nothing occupied.
    Empty,
    /// Fewer occupied cells than [`LocalizeParams::min_map_occupied`].
    TooFewOccupied { occupied: usize },
    /// Fewer observed free cells than [`LocalizeParams::min_map_free`]: one view of a base at
    /// rest is not a map.
    TooLittleFree { free: usize },
}

impl std::fmt::Display for MapRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "the map has no cells or nothing occupied"),
            Self::TooFewOccupied { occupied } => {
                write!(f, "the map has only {occupied} occupied cells")
            }
            Self::TooLittleFree { free } => write!(f, "the map has only {free} free cells"),
        }
    }
}

impl std::error::Error for MapRefused {}

/// Why a scan was not matched, in gate order, cheapest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MatchRefused {
    /// Fewer points than [`LocalizeParams::min_points`].
    TooFewPoints,
    /// One wall or a corridor: a match slides along it.
    OneDirection,
    /// The best scores under [`LocalizeParams::min_score`]; also a window or a parameter set
    /// that `validate` refuses, as no search runs.
    NoOverlap,
    /// The best lies near the window's edge: the truth may lie outside it.
    WindowEdge,
    /// Another basin scores as well.
    Ambiguous,
    /// The best is not a point: a wide plateau scores as well.
    Plateau,
}

impl MatchRefused {
    /// Every reason, in gate order: [`LocalizeStatus::refused`] is indexed this way.
    pub const ALL: [MatchRefused; 6] = [
        Self::TooFewPoints,
        Self::OneDirection,
        Self::NoOverlap,
        Self::WindowEdge,
        Self::Ambiguous,
        Self::Plateau,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::TooFewPoints => "too_few_points",
            Self::OneDirection => "one_direction",
            Self::NoOverlap => "no_overlap",
            Self::WindowEdge => "window_edge",
            Self::Ambiguous => "ambiguous",
            Self::Plateau => "plateau",
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|&r| r == self).unwrap_or(0)
    }
}

impl std::fmt::Display for MatchRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TooFewPoints => "too few points to match",
            Self::OneDirection => {
                "the scan sees one direction of wall, a match would slide along it"
            }
            Self::NoOverlap => "the scan does not overlap the map's walls",
            Self::WindowEdge => "the best match lies at the edge of the search window",
            Self::Ambiguous => "another placement scores as well",
            Self::Plateau => "the best placement is not a point but a plateau",
        })
    }
}

impl std::error::Error for MatchRefused {}

/// A gated match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Match {
    /// `map <- odom`.
    pub correction: Pose2,
    /// The base in the map under it.
    pub pose: Pose2,
    pub points: usize,
    /// Best score per point: 0 with none near a wall, 1 with every point on a wall face's
    /// distance zero, plus [`LocalizeParams::on_wall_bonus`] for those on a face cell.
    pub score: f64,
    /// Best over the best other basin; infinite with no other basin.
    pub ratio: f64,
    /// How far the candidates within [`LocalizeParams::plateau_frac`] of the best spread, m.
    pub plateau_m: f64,
}

/// A map prepared for matching: its wall faces (occupied cells beside an observed free cell) and
/// the distance from every cell to the nearest face.
#[derive(Clone, Debug)]
pub struct Reference {
    width: usize,
    height: usize,
    res: f64,
    origin_x: f64,
    origin_y: f64,
    dist_m: Vec<f32>,
    face: Vec<bool>,
}

/// What the search found, before the gate.
struct Searched {
    best: f64,
    pose: Pose2,
    points: usize,
    /// The winner's offset from the prior's base pose: x, y, heading.
    off: (f64, f64, f64),
    ratio: f64,
    plateau_m: f64,
}

impl Searched {
    /// The rules that need the search, in gate order.
    fn gate(&self, window: SearchWindow, p: &LocalizeParams) -> Result<(), MatchRefused> {
        if self.points == 0 || self.best < p.min_score * self.points as f64 {
            return Err(MatchRefused::NoOverlap);
        }
        // A candidate exactly on the margin is inside: rounding in the lattice sums must not
        // push a whole number of steps over it.
        let (lim_m, lim_rad) = (
            window.xy_m - p.edge_margin_m,
            window.yaw_rad - p.edge_margin_rad,
        );
        if self.off.0.abs() > lim_m + 1e-9
            || self.off.1.abs() > lim_m + 1e-9
            || self.off.2.abs() > lim_rad + 1e-9
        {
            return Err(MatchRefused::WindowEdge);
        }
        if self.ratio < p.min_basin_ratio {
            return Err(MatchRefused::Ambiguous);
        }
        if self.plateau_m > p.max_plateau_m {
            return Err(MatchRefused::Plateau);
        }
        Ok(())
    }
}

impl Reference {
    /// From a grid in the [`crate::cells`] encoding: a positive logit is occupied, a negative
    /// one other than [`GRID_UNKNOWN`] observed free.
    pub fn new(map: &Grid<i8>, p: &LocalizeParams) -> Result<Self, MapRefused> {
        let (width, height) = (map.width, map.height);
        if width == 0
            || height == 0
            || map.data.len() != width * height
            || !(map.res.is_finite() && map.res > 0.0)
            || !(map.origin_x.is_finite() && map.origin_y.is_finite())
        {
            return Err(MapRefused::Empty);
        }
        let occupied = map.data.iter().filter(|&&c| c > 0).count();
        if occupied == 0 {
            return Err(MapRefused::Empty);
        }
        if occupied < p.min_map_occupied {
            return Err(MapRefused::TooFewOccupied { occupied });
        }
        let free = map.data.iter().filter(|&&c| is_free(c)).count();
        if free < p.min_map_free {
            return Err(MapRefused::TooLittleFree { free });
        }
        let face = faces(&map.data, width, height);
        let dist_m = chamfer_m(&face, width, height, map.res);
        Ok(Self {
            width,
            height,
            res: map.res,
            origin_x: map.origin_x,
            origin_y: map.origin_y,
            dist_m,
            face,
        })
    }

    /// Whether `(x, y)` is on the map, its edges pushed out by `margin_m`. False for NaN.
    pub fn covers(&self, x: f64, y: f64, margin_m: f64) -> bool {
        let x1 = self.origin_x + self.width as f64 * self.res;
        let y1 = self.origin_y + self.height as f64 * self.res;
        x >= self.origin_x - margin_m
            && x <= x1 + margin_m
            && y >= self.origin_y - margin_m
            && y <= y1 + margin_m
    }

    /// Match `points` (in the odometry frame) from `prior` (`map <- odom`) with the base at
    /// `base_odom`. The search is over the base's pose in the map: each candidate moves it along
    /// the map's axes and turns it about itself. On a refusal, keep the prior: nothing better
    /// was shown.
    pub fn locate(
        &self,
        points: &[[f64; 2]],
        prior: Pose2,
        base_odom: Pose2,
        window: SearchWindow,
        p: &LocalizeParams,
    ) -> Result<Match, MatchRefused> {
        if p.validate().is_err() || window.validate().is_err() {
            return Err(MatchRefused::NoOverlap);
        }
        let finite: Vec<[f64; 2]> = points
            .iter()
            .copied()
            .filter(|q| q[0].is_finite() && q[1].is_finite())
            .collect();
        if finite.len() < p.min_points.max(1) {
            return Err(MatchRefused::TooFewPoints);
        }
        if second_direction_points(&finite, p) < p.min_second_points {
            return Err(MatchRefused::OneDirection);
        }
        let finite_pose =
            |q: Pose2| q.x_m.is_finite() && q.y_m.is_finite() && q.theta_rad.is_finite();
        if !(finite_pose(prior) && finite_pose(base_odom)) {
            return Err(MatchRefused::NoOverlap);
        }
        let stride = finite.len().div_ceil(p.max_points.max(1)).max(1);
        let live: Vec<[f64; 2]> = finite.iter().step_by(stride).copied().collect();
        let s = self.search(&live, prior, base_odom, window, p);
        s.gate(window, p)?;
        Ok(Match {
            correction: s.pose.compose(base_odom.inverse()),
            pose: s.pose,
            points: s.points,
            score: s.best / s.points as f64,
            ratio: s.ratio,
            plateau_m: s.plateau_m,
        })
    }

    /// The index of the cell holding `(x, y)`; `None` past the grid's edge.
    fn cell(&self, x: f64, y: f64) -> Option<usize> {
        let cx = (x - self.origin_x) / self.res;
        let cy = (y - self.origin_y) / self.res;
        if !(cx >= 0.0 && cy >= 0.0) {
            return None;
        }
        let (cx, cy) = (cx as usize, cy as usize);
        (cx < self.width && cy < self.height).then_some(cy * self.width + cx)
    }

    /// The sum over `live` (odometry frame), each point put in the map by `correction`: 1 at
    /// distance 0 from a face down to 0 at [`LocalizeParams::tol_m`], the bonus added when the
    /// point's own cell is a face. A point past the grid's edge adds 0.
    fn score(&self, live: &[[f64; 2]], correction: Pose2, p: &LocalizeParams) -> f64 {
        let mut sum = 0.0;
        for q in live {
            let (x, y) = correction.apply(q[0], q[1]);
            let Some(i) = self.cell(x, y) else {
                continue;
            };
            let d = f64::from(self.dist_m[i]);
            let bonus = if self.face[i] { p.on_wall_bonus } else { 0.0 };
            sum += (1.0 - d / p.tol_m).max(0.0) + bonus;
        }
        sum
    }

    /// Search the base's map pose, coarse then fine, and collect what [`Searched::gate`] reads.
    fn search(
        &self,
        live: &[[f64; 2]],
        prior: Pose2,
        base_odom: Pose2,
        window: SearchWindow,
        p: &LocalizeParams,
    ) -> Searched {
        let to_odom = base_odom.inverse();
        let score_at = |r: Pose2| self.score(live, r.compose(to_odom), p);
        let r0 = prior.compose(base_odom);
        let (sxy, syaw) = (p.coarse_xy_m, p.coarse_yaw_rad);
        let (nx, nyaw) = p.coarse_steps(&window);
        let (nx, nyaw) = (nx as i32, nyaw as i32);
        let fine = p.fine_div as i32;
        let (fxy, fyaw) = (sxy / f64::from(p.fine_div), syaw / f64::from(p.fine_div));

        let mut scored: Vec<(f64, Pose2)> = Vec::new();
        let s0 = score_at(r0);
        scored.push((s0, r0));
        // Ties keep the prior: only a strictly better score moves the best.
        let (mut best, mut best_r) = (s0, r0);
        let coarse_from = scored.len();
        lattice(r0, nx, nyaw, sxy, syaw, |r| {
            let s = score_at(r);
            scored.push((s, r));
            if s > best {
                (best, best_r) = (s, r);
            }
        });
        let coarse_to = scored.len();
        lattice(best_r, fine, fine, fxy, fyaw, |r| {
            let s = score_at(r);
            scored.push((s, r));
            if s > best {
                (best, best_r) = (s, r);
            }
        });

        let separate = |a: Pose2, b: Pose2| {
            (a.x_m - b.x_m).hypot(a.y_m - b.y_m) > p.basin_sep_m
                || wrap(a.theta_rad - b.theta_rad).abs() > p.basin_sep_rad
        };
        // The ratio compares refined scores on both sides: a runner-up left at the coarse step
        // would score low on step rounding alone in a sharp scene that repeats. Up to
        // `runners_up` coarse candidates outside the best's basin, highest first and each in a
        // basin of its own, get the same fine round; only fine candidates that stay out of the
        // best's basin count.
        let mut others: Vec<(f64, Pose2)> = scored[coarse_from..coarse_to]
            .iter()
            .copied()
            .filter(|&(_, r)| separate(r, best_r))
            .collect();
        others.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut runners: Vec<(f64, Pose2)> = Vec::with_capacity(p.runners_up.min(others.len()));
        for (s, r) in others {
            if runners.len() == p.runners_up {
                break;
            }
            if runners.iter().all(|&(_, t)| separate(r, t)) {
                runners.push((s, r));
            }
        }
        let mut second = 0.0_f64;
        for (s2, c2) in runners {
            second = second.max(s2);
            lattice(c2, fine, fine, fxy, fyaw, |r| {
                if separate(r, best_r) {
                    second = second.max(score_at(r));
                }
            });
        }
        let plateau_m = scored
            .iter()
            .filter(|(s, _)| *s >= p.plateau_frac * best)
            .map(|(_, r)| (r.x_m - best_r.x_m).hypot(r.y_m - best_r.y_m))
            .fold(0.0_f64, f64::max);
        Searched {
            best,
            pose: best_r,
            points: live.len(),
            off: (
                best_r.x_m - r0.x_m,
                best_r.y_m - r0.y_m,
                wrap(best_r.theta_rad - r0.theta_rad),
            ),
            ratio: if second > 0.0 {
                best / second
            } else {
                f64::INFINITY
            },
            plateau_m,
        }
    }
}

/// Visit `centre + (ix, iy) * sxy` along the map's axes, turned `k * syaw` about the base, in scan
/// order (turn outer, then x, then y).
fn lattice(centre: Pose2, nxy: i32, nyaw: i32, sxy: f64, syaw: f64, mut visit: impl FnMut(Pose2)) {
    for k in -nyaw..=nyaw {
        let theta_rad = wrap(centre.theta_rad + f64::from(k) * syaw);
        for ix in -nxy..=nxy {
            for iy in -nxy..=nxy {
                visit(Pose2 {
                    x_m: centre.x_m + f64::from(ix) * sxy,
                    y_m: centre.y_m + f64::from(iy) * sxy,
                    theta_rad,
                });
            }
        }
    }
}

fn is_free(c: i8) -> bool {
    c < 0 && c != GRID_UNKNOWN
}

/// The points whose local direction is at least [`LocalizeParams::min_direction_gap_rad`] from the
/// main one.
///
/// Each point gets the direction of the line best fitted (by its covariance) to the points within
/// [`LocalizeParams::tangent_radius_m`] of it, itself counted; with fewer than
/// [`LocalizeParams::tangent_min_neighbours`] there it gets no direction. Directions are taken
/// modulo `pi` and counted in bins of [`LocalizeParams::direction_bin_rad`]. The main direction is the fullest bin's centre (the
/// lowest bin on a tie); the gap is measured modulo `pi`.
fn second_direction_points(points: &[[f64; 2]], p: &LocalizeParams) -> usize {
    let r = p.tangent_radius_m;
    let key = |q: &[f64; 2]| ((q[0] / r).floor() as i64, (q[1] / r).floor() as i64);
    let mut buckets: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    for (i, q) in points.iter().enumerate() {
        buckets.entry(key(q)).or_default().push(i);
    }
    let r2 = r * r * (1.0 + 1e-9);
    let mut angles = Vec::with_capacity(points.len());
    let mut near: Vec<[f64; 2]> = Vec::new();
    for q in points {
        near.clear();
        let (kx, ky) = key(q);
        for dx in -1..=1 {
            for dy in -1..=1 {
                let Some(b) = buckets.get(&(kx + dx, ky + dy)) else {
                    continue;
                };
                for &j in b {
                    let o = points[j];
                    if (o[0] - q[0]).powi(2) + (o[1] - q[1]).powi(2) <= r2 {
                        near.push(o);
                    }
                }
            }
        }
        if near.len() < p.tangent_min_neighbours.max(2) {
            continue;
        }
        let n = near.len() as f64;
        let mx = near.iter().map(|o| o[0]).sum::<f64>() / n;
        let my = near.iter().map(|o| o[1]).sum::<f64>() / n;
        let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
        for o in &near {
            let (dx, dy) = (o[0] - mx, o[1] - my);
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        let th = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        angles.push(th.rem_euclid(PI));
    }
    if angles.is_empty() {
        return 0;
    }
    let bins = ((PI / p.direction_bin_rad).round() as usize).max(1);
    let mut hist = vec![0usize; bins];
    for a in &angles {
        hist[((a / p.direction_bin_rad) as usize).min(bins - 1)] += 1;
    }
    // On equal counts the lowest bin wins (`max_by_key` returns the last maximum, hence `rev`).
    let main = (0..bins).rev().max_by_key(|&k| hist[k]).unwrap_or(0);
    let centre = (main as f64 + 0.5) * p.direction_bin_rad;
    angles
        .iter()
        .filter(|&&a| {
            ((a - centre + PI / 2.0).rem_euclid(PI) - PI / 2.0).abs() >= p.min_direction_gap_rad
        })
        .count()
}

/// Per cell: occupied, with a left, right, lower or upper neighbour (on the grid) seen free.
fn faces(cells: &[i8], width: usize, height: usize) -> Vec<bool> {
    let mut face = vec![false; cells.len()];
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            if cells[i] <= 0 {
                continue;
            }
            face[i] = (x > 0 && is_free(cells[i - 1]))
                || (x + 1 < width && is_free(cells[i + 1]))
                || (y > 0 && is_free(cells[i - width]))
                || (y + 1 < height && is_free(cells[i + width]));
        }
    }
    face
}

/// Distance in metres from each cell to the nearest `seed` cell, approximated by two raster sweeps
/// (one forward, one back) with a step cost of 1 along an axis and sqrt 2 on a diagonal. Without
/// a seed every cell reads far past any tolerance.
fn chamfer_m(seed: &[bool], width: usize, height: usize, res: f64) -> Vec<f32> {
    const FAR: f32 = 1.0e6;
    let diag = std::f32::consts::SQRT_2;
    let mut d: Vec<f32> = seed.iter().map(|&s| if s { 0.0 } else { FAR }).collect();
    let at = |x: usize, y: usize| y * width + x;
    for y in 0..height {
        for x in 0..width {
            let mut v = d[at(x, y)];
            if x > 0 {
                v = v.min(d[at(x - 1, y)] + 1.0);
            }
            if y > 0 {
                v = v.min(d[at(x, y - 1)] + 1.0);
                if x > 0 {
                    v = v.min(d[at(x - 1, y - 1)] + diag);
                }
                if x + 1 < width {
                    v = v.min(d[at(x + 1, y - 1)] + diag);
                }
            }
            d[at(x, y)] = v;
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let mut v = d[at(x, y)];
            if x + 1 < width {
                v = v.min(d[at(x + 1, y)] + 1.0);
            }
            if y + 1 < height {
                v = v.min(d[at(x, y + 1)] + 1.0);
                if x + 1 < width {
                    v = v.min(d[at(x + 1, y + 1)] + diag);
                }
                if x > 0 {
                    v = v.min(d[at(x - 1, y + 1)] + diag);
                }
            }
            d[at(x, y)] = v;
        }
    }
    let res = res as f32;
    d.iter()
        .map(|&c| if c >= FAR { FAR } else { c * res })
        .collect()
}

/// What one more match does to the streak.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Agreement {
    /// The match joins or opens the streak, which is still short of adoption.
    Building { count: usize },
    /// The match puts the base somewhere else than the streak's first did; it opens a new streak.
    Disagree,
    /// Enough matches, enough apart, across enough motion: adopt this correction. The streak
    /// starts over empty.
    Adopt(Pose2),
}

/// Matches in a row that place the base in one spot, across motion.
///
/// Two corrections are compared by where each puts the base now, not term by term: far from the
/// odometry origin, a small heading difference between two corrections moves their translations
/// a lot while placing the base almost the same.
#[derive(Clone, Copy, Debug, Default)]
pub struct Consensus {
    /// The first match's correction, its update and the base's odometry pose then.
    first: Option<(Pose2, u64, Pose2)>,
    count: usize,
}

impl Consensus {
    /// Offer a gated match taken with the base at `base_odom` on update `seq`.
    pub fn offer(
        &mut self,
        m: &Match,
        base_odom: Pose2,
        seq: u64,
        p: &LocalizeParams,
    ) -> Agreement {
        let Some((correction, since, odom_then)) = self.first else {
            self.restart(m, base_odom, seq);
            return self.building();
        };
        let then = correction.compose(base_odom);
        let d_m = (then.x_m - m.pose.x_m).hypot(then.y_m - m.pose.y_m);
        let d_rad = wrap(then.theta_rad - m.pose.theta_rad).abs();
        if !(d_m <= p.agree_m && d_rad <= p.agree_rad) {
            self.restart(m, base_odom, seq);
            return Agreement::Disagree;
        }
        self.count += 1;
        let moved = (base_odom.x_m - odom_then.x_m).hypot(base_odom.y_m - odom_then.y_m)
            >= p.agree_min_motion_m
            || wrap(base_odom.theta_rad - odom_then.theta_rad).abs() >= p.agree_min_motion_rad;
        if self.count >= p.agree_n && seq.saturating_sub(since) >= p.agree_min_span && moved {
            *self = Self::default();
            return Agreement::Adopt(m.correction);
        }
        self.building()
    }

    /// Empty the streak.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Matches in the streak.
    pub fn count(&self) -> usize {
        self.count
    }

    fn building(&self) -> Agreement {
        Agreement::Building { count: self.count }
    }

    fn restart(&mut self, m: &Match, base_odom: Pose2, seq: u64) {
        *self = Self {
            first: Some((m.correction, seq, base_odom)),
            count: 1,
        };
    }
}

/// How well the base knows where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Quality {
    Tracking,
    Uncertain,
    Lost,
}

impl Quality {
    pub fn name(self) -> &'static str {
        match self {
            Self::Tracking => "tracking",
            Self::Uncertain => "uncertain",
            Self::Lost => "lost",
        }
    }
}

/// What a [`Localizer`] reports after an update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalizeStatus {
    pub quality: Quality,
    pub correction: Pose2,
    /// The last update: a gated match's score, or why there was none.
    pub last: Option<Result<f64, MatchRefused>>,
    /// Matches in the streak.
    pub agreeing: usize,
    pub updates: u64,
    pub adopted: u64,
    /// Updates since a correction was adopted or a gated match confirmed the one in force.
    pub since_confirmed: u64,
    /// Refusals so far, indexed as [`MatchRefused::ALL`].
    pub refused: [u64; 6],
}

/// A [`Reference`], a [`Consensus`] and the correction in force.
///
/// `Lost` once [`LocalizeStatus::since_confirmed`] reaches [`LocalizeParams::lost_after`], else
/// `Uncertain` once it reaches [`LocalizeParams::stale_after`], else `Tracking`. It goes back to
/// zero when a correction is adopted, or when a gated match places the base within
/// [`LocalizeParams::agree_m`] and [`LocalizeParams::agree_rad`] of where the correction in force
/// puts it: a base at rest that still sees its walls stays `Tracking`. A refused update never
/// changes the correction, and breaks the streak. When a host also maps, match against the map
/// so far, then integrate the scan.
#[derive(Clone, Debug)]
pub struct Localizer {
    reference: Reference,
    params: LocalizeParams,
    consensus: Consensus,
    correction: Pose2,
    last: Option<Result<f64, MatchRefused>>,
    updates: u64,
    adopted: u64,
    since_confirmed: u64,
    refused: [u64; 6],
}

impl Localizer {
    pub fn new(
        reference: Reference,
        params: LocalizeParams,
        correction: Pose2,
    ) -> Result<Self, String> {
        params.validate()?;
        if !(correction.x_m.is_finite()
            && correction.y_m.is_finite()
            && correction.theta_rad.is_finite())
        {
            return Err("the correction must be finite".into());
        }
        Ok(Self {
            reference,
            params,
            consensus: Consensus::default(),
            correction,
            last: None,
            updates: 0,
            adopted: 0,
            since_confirmed: 0,
            refused: [0; 6],
        })
    }

    pub fn reference(&self) -> &Reference {
        &self.reference
    }

    /// Replace the reference (the map grew). The correction and the counters stay.
    pub fn set_reference(&mut self, reference: Reference) {
        self.reference = reference;
    }

    pub fn params(&self) -> &LocalizeParams {
        &self.params
    }

    /// One scan: `points` in the BASE frame, taken with the base at `base_odom`. Matches from the
    /// correction in force, offers the match to the consensus, adopts on agreement.
    pub fn update(
        &mut self,
        points: &[[f64; 2]],
        base_odom: Pose2,
        window: SearchWindow,
    ) -> LocalizeStatus {
        self.updates += 1;
        self.since_confirmed = self.since_confirmed.saturating_add(1);
        let in_odom: Vec<[f64; 2]> = points
            .iter()
            .map(|q| {
                let (x, y) = base_odom.apply(q[0], q[1]);
                [x, y]
            })
            .collect();
        let p = self.params;
        match self
            .reference
            .locate(&in_odom, self.correction, base_odom, window, &p)
        {
            Err(why) => {
                self.refused[why.index()] += 1;
                self.last = Some(Err(why));
                self.consensus.reset();
            }
            Ok(m) => {
                self.last = Some(Ok(m.score));
                let held = self.correction.compose(base_odom);
                if (held.x_m - m.pose.x_m).hypot(held.y_m - m.pose.y_m) <= p.agree_m
                    && wrap(held.theta_rad - m.pose.theta_rad).abs() <= p.agree_rad
                {
                    self.since_confirmed = 0;
                }
                if let Agreement::Adopt(c) = self.consensus.offer(&m, base_odom, self.updates, &p) {
                    self.correction = c;
                    self.adopted += 1;
                    self.since_confirmed = 0;
                }
            }
        }
        self.status()
    }

    pub fn correction(&self) -> Pose2 {
        self.correction
    }

    /// The base in the map: `correction.compose(base_odom)`.
    pub fn pose(&self, base_odom: Pose2) -> Pose2 {
        self.correction.compose(base_odom)
    }

    pub fn status(&self) -> LocalizeStatus {
        let p = &self.params;
        let quality = if self.since_confirmed >= p.lost_after {
            Quality::Lost
        } else if self.since_confirmed >= p.stale_after {
            Quality::Uncertain
        } else {
            Quality::Tracking
        };
        LocalizeStatus {
            quality,
            correction: self.correction,
            last: self.last,
            agreeing: self.consensus.count(),
            updates: self.updates,
            adopted: self.adopted,
            since_confirmed: self.since_confirmed,
            refused: self.refused,
        }
    }
}

#[cfg(test)]
mod tests;
