//! An occupancy grid built from range scans: each ray clears the cells it crosses and marks the
//! cell it ends in, as log-odds in the [`crate::cells`] encoding the rest of the stack reads.
//!
//! A cell is updated once per scan, a hit winning over a miss, so the many rays that cross the
//! cells near the sensor do not clear them faster than the cells far out. Cells walked by a ray
//! are every cell the segment crosses (a grid traversal, not samples). Rays, cells and ends off
//! the grid are ignored. With [`MapperParams::rolling`] the window follows the sensor.

use crate::cells::{GRID_LOGIT_CLAMP, GRID_UNKNOWN};

use crate::{Grid, Pose2};

/// Ranges from one point, counter-clockwise from `angle_min_rad`.
#[derive(Clone, Debug, PartialEq)]
pub struct RangeScan {
    pub angle_min_rad: f64,
    pub angle_step_rad: f64,
    /// Metres. `+inf` or `>= max_range_m`: nothing was hit (no return). NaN or negative
    /// (`-inf` included): an invalid reading, which neither marks nor clears (REP 117).
    pub ranges_m: Vec<f64>,
    pub max_range_m: f64,
}

impl RangeScan {
    /// The bearing of ray `i`, in the sensor's frame.
    pub fn angle(&self, i: usize) -> f64 {
        self.angle_min_rad + i as f64 * self.angle_step_rad
    }

    /// Whether `r` is a return: finite and short of the range.
    fn hit(&self, r: f64) -> bool {
        r.is_finite() && r < self.max_range_m && r >= 0.0
    }

    /// Whether `r` is an invalid reading: NaN or negative. Neither a return nor "no return".
    fn invalid(r: f64) -> bool {
        r.is_nan() || r < 0.0
    }

    /// The hits, in the sensor's frame.
    pub fn points(&self) -> Vec<[f64; 2]> {
        self.points_in(Pose2::IDENTITY)
    }

    /// The hits, through `frame` (the sensor's pose in the frame wanted).
    pub fn points_in(&self, frame: Pose2) -> Vec<[f64; 2]> {
        self.ranges_m
            .iter()
            .enumerate()
            .filter(|&(_, &r)| self.hit(r))
            .map(|(i, &r)| {
                let (s, c) = self.angle(i).sin_cos();
                let (x, y) = frame.apply(r * c, r * s);
                [x, y]
            })
            .collect()
    }
}

/// How a scan moves the cells.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct MapperParams {
    /// Added to the cell a ray ends in. Larger: one return is believed sooner.
    pub hit_logit: i8,
    /// Added to every cell a ray crosses. Smaller than the hit: a thin obstacle seen once is not
    /// erased by the rays that just miss it.
    pub miss_logit: i8,
    /// Cells stay within `+-clamp_logit`: lower, the map changes its mind sooner.
    pub clamp_logit: i8,
    /// A ray that hit nothing (`+inf` or past the range) clears the cells out to the range.
    /// An invalid ray (NaN, negative) never does.
    pub clear_no_return: bool,
    /// Keep the sensor inside the middle half of the grid, moving the window in whole cells.
    pub rolling: bool,
}

impl Default for MapperParams {
    fn default() -> Self {
        Self {
            hit_logit: 20,
            miss_logit: -4,
            clamp_logit: 100,
            clear_no_return: true,
            rolling: false,
        }
    }
}

impl MapperParams {
    /// Refuse a set that cannot build a map.
    pub fn validate(&self) -> Result<(), String> {
        if self.hit_logit <= 0 {
            return Err(format!("hit_logit {} must be > 0", self.hit_logit));
        }
        if self.miss_logit >= 0 {
            return Err(format!("miss_logit {} must be < 0", self.miss_logit));
        }
        if !(1..=GRID_LOGIT_CLAMP).contains(&self.clamp_logit) {
            return Err(format!(
                "clamp_logit {} must be in 1..={GRID_LOGIT_CLAMP}",
                self.clamp_logit
            ));
        }
        Ok(())
    }
}

/// The map being built. See the [module](self).
#[derive(Clone, Debug)]
pub struct Mapper {
    grid: Grid<i8>,
    params: MapperParams,
    /// Per cell, what this scan does to it: 0 nothing, 1 a miss, 2 a hit.
    marks: Vec<u8>,
    touched: Vec<usize>,
}

impl Mapper {
    /// An all-unknown grid.
    pub fn new(
        origin_x: f64,
        origin_y: f64,
        res: f64,
        width: usize,
        height: usize,
        params: MapperParams,
    ) -> Result<Self, String> {
        Self::from_grid(
            Grid::new(origin_x, origin_y, res, width, height, GRID_UNKNOWN),
            params,
        )
    }

    /// Start from a grid already held.
    pub fn from_grid(grid: Grid<i8>, params: MapperParams) -> Result<Self, String> {
        params.validate()?;
        if !(grid.res.is_finite() && grid.res > 0.0) {
            return Err(format!("resolution {} must be finite and > 0", grid.res));
        }
        if grid.width == 0 || grid.height == 0 || grid.data.len() != grid.width * grid.height {
            return Err(format!(
                "a {}x{} grid with {} cells",
                grid.width,
                grid.height,
                grid.data.len()
            ));
        }
        if !(grid.origin_x.is_finite() && grid.origin_y.is_finite()) {
            return Err("the origin must be finite".into());
        }
        let n = grid.data.len();
        Ok(Self {
            grid,
            params,
            marks: vec![0; n],
            touched: Vec::new(),
        })
    }

    pub fn map(&self) -> &Grid<i8> {
        &self.grid
    }

    pub fn into_map(self) -> Grid<i8> {
        self.grid
    }

    pub fn params(&self) -> &MapperParams {
        &self.params
    }

    /// Ray-cast `scan` from `sensor` (the sensor's pose in the map's frame). The cells that went
    /// from unknown to seen. A scan whose `max_range_m` is not above zero sees nothing: it has
    /// no return, and its no-return rays would clear backwards.
    pub fn integrate(&mut self, sensor: Pose2, scan: &RangeScan) -> usize {
        if !(sensor.x_m.is_finite() && sensor.y_m.is_finite() && sensor.theta_rad.is_finite()) {
            return 0;
        }
        if scan.max_range_m.is_nan() || scan.max_range_m <= 0.0 {
            return 0;
        }
        if self.params.rolling && !self.in_middle(sensor.x_m, sensor.y_m) {
            self.recentre(sensor.x_m, sensor.y_m);
        }
        // Past the grid's farthest corner a ray marks nothing more: one cell beyond it the end
        // is off the grid however long the ray, so a longer one is cut there and the walk stays
        // bounded.
        let far = {
            let g = &self.grid;
            let (x1, y1) = (
                g.origin_x + g.width as f64 * g.res,
                g.origin_y + g.height as f64 * g.res,
            );
            let dx = (sensor.x_m - g.origin_x).abs().max((sensor.x_m - x1).abs());
            let dy = (sensor.y_m - g.origin_y).abs().max((sensor.y_m - y1).abs());
            dx.hypot(dy) + g.res
        };
        for (i, &r) in scan.ranges_m.iter().enumerate() {
            if RangeScan::invalid(r) {
                continue;
            }
            let hit = scan.hit(r);
            if !hit && !self.params.clear_no_return {
                continue;
            }
            let reach = if hit { r } else { scan.max_range_m };
            if !reach.is_finite() {
                continue;
            }
            let reach = reach.min(far);
            let (s, c) = (sensor.theta_rad + scan.angle(i)).sin_cos();
            let end = (sensor.x_m + reach * c, sensor.y_m + reach * s);
            self.cast((sensor.x_m, sensor.y_m), end, hit);
        }
        let p = self.params;
        let mut seen = 0;
        for &i in &self.touched {
            let old = self.grid.data[i];
            let delta = if self.marks[i] == 2 {
                p.hit_logit
            } else {
                p.miss_logit
            };
            let from = if old == GRID_UNKNOWN {
                seen += 1;
                0
            } else {
                i16::from(old)
            };
            let clamp = i16::from(p.clamp_logit);
            self.grid.data[i] = (from + i16::from(delta)).clamp(-clamp, clamp) as i8;
            self.marks[i] = 0;
        }
        self.touched.clear();
        seen
    }

    /// Shift the window in whole cells so `(x, y)` is in its centre cell: what is still inside
    /// keeps its value, what comes in is unknown.
    pub fn recentre(&mut self, x: f64, y: f64) {
        if !(x.is_finite() && y.is_finite()) {
            return;
        }
        let g = &self.grid;
        let (w, h) = (g.width as i64, g.height as i64);
        let fx = ((x - g.origin_x) / g.res).floor();
        let fy = ((y - g.origin_y) / g.res).floor();
        // A shift past the grid's size clears it (every cell is new). One past `i32::MAX` cells
        // has no cell index to shift by, and an origin that far cannot sit on the cell lattice:
        // the window stays as it is.
        let limit = f64::from(i32::MAX);
        if fx.abs() > limit || fy.abs() > limit {
            return;
        }
        let (cx, cy) = (fx as i64, fy as i64);
        let (sx, sy) = (cx - w / 2, cy - h / 2);
        if sx == 0 && sy == 0 {
            return;
        }
        let mut data = vec![GRID_UNKNOWN; g.data.len()];
        for iy in 0..h {
            for ix in 0..w {
                let (ox, oy) = (ix + sx, iy + sy);
                if (0..w).contains(&ox) && (0..h).contains(&oy) {
                    data[(iy * w + ix) as usize] = g.data[(oy * w + ox) as usize];
                }
            }
        }
        let grid = &mut self.grid;
        grid.origin_x += sx as f64 * grid.res;
        grid.origin_y += sy as f64 * grid.res;
        grid.data = data;
    }

    /// Whether `(x, y)` is inside the middle half of the window.
    fn in_middle(&self, x: f64, y: f64) -> bool {
        let g = &self.grid;
        let (wx, wy) = (g.width as f64 * g.res, g.height as f64 * g.res);
        let (u, v) = (x - g.origin_x, y - g.origin_y);
        (wx / 4.0..=3.0 * wx / 4.0).contains(&u) && (wy / 4.0..=3.0 * wy / 4.0).contains(&v)
    }

    /// Mark the cells from `a` to `b`: misses on the way, a hit in `b`'s cell when `hit`.
    fn cast(&mut self, a: (f64, f64), b: (f64, f64), hit: bool) {
        let g = &self.grid;
        let (w, h) = (g.width as f64, g.height as f64);
        let (mut gx0, mut gy0) = ((a.0 - g.origin_x) / g.res, (a.1 - g.origin_y) / g.res);
        let (mut gx1, mut gy1) = ((b.0 - g.origin_x) / g.res, (b.1 - g.origin_y) / g.res);
        let mut hit = hit;
        // From off the grid the ray is cut to its part on the grid first, so the walk crosses
        // at most `width + height` cells however far away the sensor is. From on it, `far`
        // already bounds the walk.
        if !((0.0..w).contains(&gx0) && (0.0..h).contains(&gy0)) {
            let (dx, dy) = (gx1 - gx0, gy1 - gy0);
            let Some((t0, t1)) = clip(gx0, gy0, dx, dy, w, h) else {
                return;
            };
            // The clamp only absorbs rounding: the cut points are on the grid's edge or inside.
            if t1 < 1.0 {
                hit = false;
                (gx1, gy1) = ((gx0 + t1 * dx).clamp(0.0, w), (gy0 + t1 * dy).clamp(0.0, h));
            }
            (gx0, gy0) = ((gx0 + t0 * dx).clamp(0.0, w), (gy0 + t0 * dy).clamp(0.0, h));
        }
        let (mut ix, mut iy) = (gx0.floor() as i64, gy0.floor() as i64);
        let (ex, ey) = (gx1.floor() as i64, gy1.floor() as i64);
        let (dx, dy) = (gx1 - gx0, gy1 - gy0);
        let step = |d: f64| if d > 0.0 { 1 } else { -1 };
        let first = |i: i64, g0: f64, d: f64| {
            if d == 0.0 {
                f64::INFINITY
            } else {
                let edge = if d > 0.0 { (i + 1) as f64 } else { i as f64 };
                (edge - g0) / d
            }
        };
        let (mut tx, mut ty) = (first(ix, gx0, dx), first(iy, gy0, dy));
        let (tdx, tdy) = (
            if dx == 0.0 {
                f64::INFINITY
            } else {
                1.0 / dx.abs()
            },
            if dy == 0.0 {
                f64::INFINITY
            } else {
                1.0 / dy.abs()
            },
        );
        // Exactly the cells between the two: one step per cell boundary crossed.
        let n = (ex - ix).abs() + (ey - iy).abs();
        for _ in 0..n {
            self.mark(ix, iy, false);
            if tx < ty {
                ix += step(dx);
                tx += tdx;
            } else {
                iy += step(dy);
                ty += tdy;
            }
        }
        self.mark(ex, ey, hit);
    }

    fn mark(&mut self, ix: i64, iy: i64, hit: bool) {
        let g = &self.grid;
        if ix < 0 || iy < 0 || ix as usize >= g.width || iy as usize >= g.height {
            return;
        }
        let i = iy as usize * g.width + ix as usize;
        let m = if hit { 2 } else { 1 };
        if self.marks[i] == 0 {
            self.touched.push(i);
        }
        self.marks[i] = self.marks[i].max(m);
    }
}

/// The part of the segment from `(x, y)` along `(dx, dy)` inside `[0, w] x [0, h]`, as the
/// fractions `t0 <= t1` of it where it enters and leaves (Liang-Barsky). `None`: it misses.
fn clip(x: f64, y: f64, dx: f64, dy: f64, w: f64, h: f64) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [(-dx, x), (dx, w - x), (-dy, y), (dy, h - y)] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else {
            t1 = t1.min(q / p);
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cells::is_occupied;
    use crate::sim::{Noise, RangeSensor, room};

    fn ring(n: usize, r: f64, max: f64) -> RangeScan {
        RangeScan {
            angle_min_rad: 0.0,
            angle_step_rad: std::f64::consts::TAU / n as f64,
            ranges_m: vec![r; n],
            max_range_m: max,
        }
    }

    #[test]
    fn one_scan_in_a_closed_room_clears_marks_and_leaves_the_rest_unknown() {
        let truth = room(
            6.0,
            0.05,
            &[
                (-2.0, -2.0, 2.0, -1.9),
                (-2.0, 1.9, 2.0, 2.0),
                (-2.0, -2.0, -1.9, 2.0),
                (1.9, -2.0, 2.0, 2.0),
            ],
        );
        let sensor = RangeSensor {
            rays: 720,
            noise_m: 0.0,
            ..RangeSensor::default()
        };
        let at = Pose2 {
            x_m: 0.3,
            y_m: -0.2,
            theta_rad: 0.4,
        };
        let scan = sensor.scan(&truth, at, &mut Noise::new(1));
        let mut m = Mapper::new(-3.0, -3.0, 0.05, 120, 120, MapperParams::default()).unwrap();
        let seen = m.integrate(at, &scan);
        assert!(seen > 0);
        let g = m.map();
        for iy in 0..120 {
            for ix in 0..120 {
                let (x, y) = g.center(ix, iy);
                let c = g.at(ix, iy);
                if x.abs() > 2.05 || y.abs() > 2.05 {
                    assert_eq!(c, GRID_UNKNOWN, "behind the walls ({x:.2}, {y:.2})");
                }
                if x.abs() < 1.8 && y.abs() < 1.8 {
                    assert_eq!(c, -4, "inside ({x:.2}, {y:.2})");
                }
                if c > 0 {
                    assert!(
                        is_occupied(truth.at(ix, iy)),
                        "a hit off the wall at ({x:.2}, {y:.2})"
                    );
                }
            }
        }
    }

    #[test]
    fn a_cell_is_updated_once_per_scan() {
        let mut m = Mapper::new(-3.0, -3.0, 0.05, 120, 120, MapperParams::default()).unwrap();
        let scan = ring(50, 1.0, 6.0);
        let at = Pose2::IDENTITY;
        m.integrate(at, &scan);
        // The sensor's own cell is crossed by all 50 rays.
        let (ix, iy) = m.map().cell_of(0.01, 0.01).unwrap();
        assert_eq!(m.map().at(ix, iy), -4);
        // A hit wins over a miss on the same scan.
        let both = RangeScan {
            ranges_m: vec![1.01, 2.0],
            angle_step_rad: 0.0,
            ..scan
        };
        let mut m = Mapper::new(-3.0, -3.0, 0.05, 120, 120, MapperParams::default()).unwrap();
        m.integrate(at, &both);
        let (ix, iy) = m.map().cell_of(1.01, 0.0).unwrap();
        assert_eq!(m.map().at(ix, iy), 20);
    }

    #[test]
    fn the_clamp_holds_and_a_seen_cell_never_reads_unknown() {
        let mut m = Mapper::new(-3.0, -3.0, 0.05, 120, 120, MapperParams::default()).unwrap();
        let scan = ring(90, 1.0, 6.0);
        let mut seen_before = vec![false; 120 * 120];
        for _ in 0..1000 {
            m.integrate(Pose2::IDENTITY, &scan);
            for (i, &c) in m.map().data.iter().enumerate() {
                if seen_before[i] {
                    assert_ne!(c, GRID_UNKNOWN);
                }
                assert!((-100..=100).contains(&c) || c == GRID_UNKNOWN);
                seen_before[i] |= c != GRID_UNKNOWN;
            }
        }
        let (ix, iy) = m.map().cell_of(1.0, 0.0).unwrap();
        assert_eq!(m.map().at(ix, iy), 100);
        let (ix, iy) = m.map().cell_of(0.5, 0.0).unwrap();
        assert_eq!(m.map().at(ix, iy), -100);
    }

    #[test]
    fn no_return_rays_clear_to_the_range_only_when_asked() {
        let empty = ring(8, f64::INFINITY, 2.0);
        let mut m = Mapper::new(-3.0, -3.0, 0.05, 120, 120, MapperParams::default()).unwrap();
        m.integrate(Pose2::IDENTITY, &empty);
        let g = m.map();
        assert_eq!(g.at_xy(1.9, 0.01), Some(-4));
        assert_eq!(g.at_xy(2.2, 0.01), Some(GRID_UNKNOWN));
        assert!(g.data.iter().all(|&c| c == GRID_UNKNOWN || c == -4));
        let p = MapperParams {
            clear_no_return: false,
            ..MapperParams::default()
        };
        let mut m = Mapper::new(-3.0, -3.0, 0.05, 120, 120, p).unwrap();
        assert_eq!(m.integrate(Pose2::IDENTITY, &empty), 0);
        assert!(m.map().data.iter().all(|&c| c == GRID_UNKNOWN));
    }

    #[test]
    fn an_invalid_ray_clears_nothing() {
        // REP 117: NaN is an invalid reading, -inf (or any negative range) too close to measure;
        // only +inf or a range at or past the maximum is "no return". An invalid ray cleared out
        // to the range as if nothing were there, through the wall it should have hit.
        for bad in [f64::NAN, f64::NEG_INFINITY, -1.0] {
            let mut m = Mapper::new(-3.0, -3.0, 0.05, 120, 120, MapperParams::default()).unwrap();
            assert_eq!(m.integrate(Pose2::IDENTITY, &ring(8, bad, 2.0)), 0, "{bad}");
            assert!(m.map().data.iter().all(|&c| c == GRID_UNKNOWN), "{bad}");
        }
        // A seen wall stays seen through invalid readings at it.
        let mut m = Mapper::new(-3.0, -3.0, 0.05, 120, 120, MapperParams::default()).unwrap();
        m.integrate(Pose2::IDENTITY, &ring(8, 1.0, 2.0));
        let wall = m.map().at_xy(1.0, 0.01);
        for _ in 0..50 {
            m.integrate(Pose2::IDENTITY, &ring(8, f64::NAN, 2.0));
        }
        assert_eq!(m.map().at_xy(1.0, 0.01), wall);
    }

    #[test]
    fn a_range_that_is_not_positive_or_past_the_grid_stays_bounded() {
        // A negative range has no return and cleared backwards from the sensor; one of -1e300
        // overflowed the cell walk. It sees nothing now.
        let mut m = Mapper::new(-3.0, -3.0, 0.05, 120, 120, MapperParams::default()).unwrap();
        for max in [-2.0, -1e300, 0.0, f64::NAN] {
            assert_eq!(
                m.integrate(Pose2::IDENTITY, &ring(8, f64::INFINITY, max)),
                0
            );
        }
        assert!(m.map().data.iter().all(|&c| c == GRID_UNKNOWN));
        // A range far past the grid clears what one just past its farthest corner (4.24 m from
        // the sensor) does, at once.
        let mut near = Mapper::new(-3.0, -3.0, 0.05, 120, 120, MapperParams::default()).unwrap();
        near.integrate(Pose2::IDENTITY, &ring(15, f64::INFINITY, 4.25));
        m.integrate(Pose2::IDENTITY, &ring(15, f64::INFINITY, 1e300));
        assert!(near.map().data.contains(&-4));
        assert_eq!(m.map().data, near.map().data);
        // A sensor far off the grid walks only the cells on it: a hit 1e12 m back lands in the
        // origin's cell, the cells on the way to it are misses.
        let mut m = Mapper::new(-3.0, -3.0, 0.05, 120, 120, MapperParams::default()).unwrap();
        let far = Pose2 {
            x_m: 1e12,
            y_m: 0.0,
            theta_rad: std::f64::consts::PI,
        };
        let one = RangeScan {
            angle_min_rad: 0.0,
            angle_step_rad: 0.0,
            ranges_m: vec![1e12],
            max_range_m: 2e12,
        };
        assert!(m.integrate(far, &one) > 0);
        assert_eq!(m.map().at_xy(0.01, 0.01), Some(20));
        assert_eq!(m.map().at_xy(2.0, 0.01), Some(-4));
    }

    #[test]
    fn rays_from_anywhere_never_panic() {
        let mut x = 0x0dd_ba11_0300u64;
        let mut draw = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut m = Mapper::new(-1.0, -1.0, 0.05, 40, 40, MapperParams::default()).unwrap();
        for _ in 0..300 {
            let at = Pose2 {
                x_m: draw() * 10.0 - 5.0,
                y_m: draw() * 10.0 - 5.0,
                theta_rad: draw() * 7.0,
            };
            let scan = ring(36, draw() * 8.0, 6.0);
            m.integrate(at, &scan);
        }
        m.integrate(
            Pose2 {
                x_m: f64::NAN,
                ..Pose2::IDENTITY
            },
            &ring(4, 1.0, 6.0),
        );
    }

    #[test]
    fn recentre_keeps_the_overlap_and_unknowns_the_rest() {
        let mut g = Grid::new(0.0, 0.0, 0.1, 10, 10, 0i8);
        for (i, c) in g.data.iter_mut().enumerate() {
            *c = (i % 100) as i8;
        }
        let before = g.clone();
        let mut m = Mapper::from_grid(g, MapperParams::default()).unwrap();
        // (0.73, 0.52) is in cell (7, 5): centre (5, 5), a shift of 2 cells in x.
        m.recentre(0.73, 0.52);
        let after = m.map();
        assert!((after.origin_x - 0.2).abs() < 1e-12 && after.origin_y == 0.0);
        for iy in 0..10 {
            for ix in 0..10 {
                let want = if ix + 2 < 10 {
                    before.at(ix + 2, iy)
                } else {
                    GRID_UNKNOWN
                };
                assert_eq!(after.at(ix, iy), want);
            }
        }
        // A centre too far for a cell index leaves the window as it is.
        let kept = m.map().clone();
        m.recentre(1e300, 0.0);
        assert_eq!(m.map(), &kept);
        // Rolling: a sensor out of the middle half moves the window under it.
        let p = MapperParams {
            rolling: true,
            ..MapperParams::default()
        };
        let mut m = Mapper::new(0.0, 0.0, 0.1, 40, 40, p).unwrap();
        m.integrate(
            Pose2 {
                x_m: 3.5,
                y_m: 2.0,
                theta_rad: 0.0,
            },
            &ring(8, 1.0, 6.0),
        );
        assert!(
            (m.map().origin_x - 1.5).abs() < 1e-9,
            "{}",
            m.map().origin_x
        );
    }

    #[test]
    fn points_in_agree_with_the_pose_algebra() {
        let scan = RangeScan {
            angle_min_rad: -1.0,
            angle_step_rad: 0.25,
            ranges_m: vec![1.0, f64::NAN, 2.5, 7.0, 0.3],
            max_range_m: 6.0,
        };
        let frame = Pose2 {
            x_m: 1.0,
            y_m: -2.0,
            theta_rad: 2.0,
        };
        let local = scan.points();
        let world = scan.points_in(frame);
        assert_eq!(local.len(), 3);
        for (l, w) in local.iter().zip(&world) {
            let (x, y) = frame.apply(l[0], l[1]);
            assert!((x - w[0]).abs() < 1e-12 && (y - w[1]).abs() < 1e-12);
        }
        assert!(
            MapperParams {
                miss_logit: 1,
                ..MapperParams::default()
            }
            .validate()
            .is_err()
        );
    }
}
