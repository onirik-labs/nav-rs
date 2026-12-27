//! What a rollout is scored against, and its score: the path window, the target, the box
//! footprint's rules, the detour field and each lane's cost.

use std::sync::Arc;

use crate::controller::Mover;
use crate::costmap::{INSCRIBED, MAX_NON_INSCRIBED};
use crate::follow::DiffTwist;
use crate::footprint::{Footprint, Pressed};
use crate::guard::SPIN_V_EPS;
use crate::{Grid, Pose2};

use super::rollout::{Job, Lanes, wrap_near};

/// A point of the path ahead, resampled: position, arc length from the robot's foot, direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowPoint {
    pub x: f64,
    pub y: f64,
    pub s: f64,
    pub yaw: f64,
}

/// The path from the foot `(seg, t)` onward, every `spacing_m`, out to `length_m` or the path's
/// end (always included). Whether it reached the end is the second value.
pub fn path_window(
    path: &[(f64, f64)],
    seg: usize,
    t: f64,
    length_m: f64,
    spacing_m: f64,
) -> (Vec<WindowPoint>, bool) {
    let mut out = Vec::new();
    if path.len() < 2 {
        if let Some(&(x, y)) = path.first() {
            out.push(WindowPoint {
                x,
                y,
                s: 0.0,
                yaw: 0.0,
            });
        }
        return (out, true);
    }
    let seg = seg.min(path.len() - 2);
    let mut s = 0.0;
    // Distance into the current segment of the next point to emit.
    let mut next = 0.0;
    let mut start_frac = t;
    for i in seg..path.len() - 1 {
        let (a, b) = (path[i], path[i + 1]);
        let l = (b.0 - a.0).hypot(b.1 - a.1);
        let yaw = (b.1 - a.1).atan2(b.0 - a.0);
        let from = start_frac * l;
        start_frac = 0.0;
        let mut d = from + next;
        while d <= l {
            let f = if l > 0.0 { d / l } else { 0.0 };
            out.push(WindowPoint {
                x: a.0 + f * (b.0 - a.0),
                y: a.1 + f * (b.1 - a.1),
                s: s + (d - from),
                yaw,
            });
            if s + (d - from) >= length_m {
                return (out, false);
            }
            d += spacing_m;
        }
        next = d - l;
        s += l - from;
    }
    let (a, b) = (path[path.len() - 2], path[path.len() - 1]);
    let end = WindowPoint {
        x: b.0,
        y: b.1,
        s,
        yaw: (b.1 - a.1).atan2(b.0 - a.0),
    };
    if out.last().is_none_or(|p| p.s < s - 1e-9) {
        out.push(end);
    }
    (out, true)
}

/// What the path and the goal ask of a rollout.
#[derive(Clone, Copy, Debug)]
pub struct Target<'a> {
    pub window: &'a [WindowPoint],
    /// `(x, y, yaw)`, when the window reaches the path's end.
    pub goal: Option<(f64, f64, f64)>,
    /// When the path ahead crosses the inscribed ring: metres round obstacles to where it comes
    /// clear again (a cost-to-go field over the crop). Progress is then measured on it, and the
    /// path is no guide.
    pub detour: Option<&'a Grid<f32>>,
    /// The RPP follower's commands over the horizon, one per step; empty when not used.
    pub warm: &'a [DiffTwist],
    /// People a rollout must not close on inside their disc.
    pub movers: &'a [Mover],
    /// A box footprint's rules, applied at each state as the guard applies them at its samples;
    /// `None` for a circle. The guard also judges between its samples.
    pub body: Option<&'a BoxRules>,
}

/// The guard's box rules for one solve, applied at each state: no state may bring an occupied
/// cell under the outline except as the start allows ([`Footprint::keeps_off`]), and no turn in
/// place may start where an occupied cell is inside the corner circle. Exact checks run only on
/// cells near an obstacle. The guard also judges the outline between its samples, which these
/// rules do not.
#[derive(Clone, Debug)]
pub struct BoxRules {
    fp: Footprint,
    pressed: Pressed,
    cells: Arc<BoxCells>,
    /// The box's sides (x min, x max, y min, y max); a circle never builds these rules.
    sides: [f64; 4],
}

/// What a crop's box checks share, whatever the pose: built once a crop.
#[derive(Debug)]
pub(super) struct BoxCells {
    /// Per crop cell: an occupied cell is within the circumscribed radius (plus half a cell's
    /// diagonal) of its centre, so a state in it may touch something.
    near: Vec<bool>,
    /// Per crop cell `i`, entries `start[i]..start[i + 1]` of `xs` and `ys`: the centres of the
    /// occupied cells on an obstacle's edge within that radius of its centre. A cell inside the
    /// box at `q` is within the circumscribed radius of `q`, and `q` within half a diagonal of its
    /// cell's centre, so these are every edge cell a state in `i` can hold: the per-state test
    /// runs on them alone (a wall beside the path put ~200 in reach of every state).
    start: Vec<u32>,
    xs: Vec<f64>,
    ys: Vec<f64>,
    /// The same centres from the crop's origin, in f32 (within 3e-7 m of the f64 values on an
    /// 80-cell crop), cell `i`'s at `rstart[i]..rstart[i + 1]`: each list padded to whole
    /// [`F32_LANES`] with [`FAR_M`], so the test runs on fixed-width chunks the compiler vectorises.
    rstart: Vec<u32>,
    rx: Vec<f32>,
    ry: Vec<f32>,
    origin: (f64, f64),
    /// Edge cells in the crop's cells `[0, x) x [0, y)`, at `y * (width + 1) + x`: how many
    /// centres an axis-aligned rectangle holds, in four reads.
    sat: Vec<u32>,
    inv_res: f64,
    size: (usize, usize),
}

impl BoxCells {
    pub(super) fn new(fp: &Footprint, crop: &Grid<u8>) -> Self {
        // The box that [`BoxRules::on`] judges.
        let reach = fp.boxed().circumscribed_m() + crop.res * std::f64::consts::FRAC_1_SQRT_2;
        let (w, h) = (crop.width, crop.height);
        let lethal = |x: usize, y: usize| crop.data[y * w + x] == crate::costmap::LETHAL;
        // Only cells on an obstacle's edge (a 4-neighbour free or off the crop). The outline and
        // the corner circle are convex and many cells wide, so the centres inside them are
        // 4-connected: one that holds an inner cell and a free one holds an edge cell between
        // them, and one that holds inner cells only has the base's own cell lethal, which the
        // centre rule refuses first.
        let edges: Vec<usize> = (0..crop.data.len())
            .filter(|&i| {
                let (cx, cy) = (i % w, i / w);
                let inner = cx > 0
                    && cy > 0
                    && cx + 1 < w
                    && cy + 1 < h
                    && lethal(cx - 1, cy)
                    && lethal(cx + 1, cy)
                    && lethal(cx, cy - 1)
                    && lethal(cx, cy + 1);
                lethal(cx, cy) && !inner
            })
            .collect();
        // `near_occupied`'s disc, so a listed cell is always a near one.
        let n = (reach / crop.res).ceil() as isize;
        let r2 = (reach / crop.res) * (reach / crop.res) + 1e-9;
        let disc: Vec<(isize, isize)> = (-n..=n)
            .flat_map(|dy| (-n..=n).map(move |dx| (dx, dy)))
            .filter(|&(dx, dy)| ((dx * dx + dy * dy) as f64) <= r2)
            .collect();
        let around = |e: usize| {
            let (ex, ey) = ((e % w) as isize, (e / w) as isize);
            disc.iter().filter_map(move |&(dx, dy)| {
                let (x, y) = (ex + dx, ey + dy);
                (x >= 0 && y >= 0 && x < w as isize && y < h as isize)
                    .then(|| y as usize * w + x as usize)
            })
        };
        let mut start = vec![0u32; crop.data.len() + 1];
        for &e in &edges {
            for c in around(e) {
                start[c + 1] += 1;
            }
        }
        for i in 0..crop.data.len() {
            start[i + 1] += start[i];
        }
        let mut rstart = vec![0u32; crop.data.len() + 1];
        for i in 0..crop.data.len() {
            let n = (start[i + 1] - start[i]) as usize;
            rstart[i + 1] = rstart[i] + n.next_multiple_of(F32_LANES) as u32;
        }
        let total = start[crop.data.len()] as usize;
        let (mut xs, mut ys) = (vec![0.0; total], vec![0.0; total]);
        let padded = rstart[crop.data.len()] as usize;
        let (mut rx, mut ry) = (vec![FAR_M; padded], vec![FAR_M; padded]);
        let mut fill = start.clone();
        for &e in &edges {
            let (x, y) = crop.center(e % w, e / w);
            for c in around(e) {
                let k = fill[c] as usize;
                (xs[k], ys[k]) = (x, y);
                fill[c] += 1;
            }
        }
        for i in 0..crop.data.len() {
            let (a, b, r) = (start[i] as usize, start[i + 1] as usize, rstart[i] as usize);
            for (k, j) in (a..b).zip(r..) {
                rx[j] = (xs[k] - crop.origin_x) as f32;
                ry[j] = (ys[k] - crop.origin_y) as f32;
            }
        }
        let mut sat = vec![0u32; (w + 1) * (h + 1)];
        let mut is_edge = vec![false; crop.data.len()];
        edges.iter().for_each(|&e| is_edge[e] = true);
        for y in 0..h {
            for x in 0..w {
                sat[(y + 1) * (w + 1) + x + 1] = u32::from(is_edge[y * w + x])
                    + sat[y * (w + 1) + x + 1]
                    + sat[(y + 1) * (w + 1) + x]
                    - sat[y * (w + 1) + x];
            }
        }
        Self {
            near: crate::planner::near_occupied(crop, reach),
            start,
            xs,
            ys,
            rstart,
            rx,
            ry,
            origin: (crop.origin_x, crop.origin_y),
            sat,
            inv_res: 1.0 / crop.res,
            size: (w, h),
        }
    }

    /// Whether any edge cell's centre lies in `[x0, x1] x [y0, y1]` (world metres).
    fn any_edge_in(&self, [x0, x1, y0, y1]: [f64; 4]) -> bool {
        let (w, h) = self.size;
        // Centre `k` is at `origin + (k + 0.5) res`: the first one at or past `lo`, the last at
        // or before `hi`, clamped to the crop.
        // By the reciprocal: it moves an index by ulps, far inside the bounds' slack.
        let span = |lo: f64, hi: f64, o: f64, n: usize| {
            let a = ((lo - o) * self.inv_res - 0.5).ceil().max(0.0);
            let b = ((hi - o) * self.inv_res - 0.5).floor().min(n as f64 - 1.0);
            (a <= b).then_some((a as usize, b as usize + 1))
        };
        let (Some((ax, bx)), Some((ay, by))) = (
            span(x0, x1, self.origin.0, w),
            span(y0, y1, self.origin.1, h),
        ) else {
            return false;
        };
        let at = |x: usize, y: usize| self.sat[y * (w + 1) + x];
        at(bx, by) + at(ax, ay) != at(ax, by) + at(bx, ay)
    }

    /// [`BoxCells::of`]'s centres from the crop's origin, f32.
    fn rel(&self, i: usize) -> (&[f32], &[f32]) {
        let r = self.rstart[i] as usize..self.rstart[i + 1] as usize;
        (&self.rx[r.clone()], &self.ry[r])
    }

    /// The edge cells a state in crop cell `i` can hold.
    fn of(&self, i: usize) -> (&[f64], &[f64]) {
        let r = self.start[i] as usize..self.start[i + 1] as usize;
        (&self.xs[r.clone()], &self.ys[r])
    }
}

/// Past f32's error on the box test's sub-metre offsets (~1e-6 m), with margin: inside it the
/// f64 test decides.
const F32_SLACK_M: f32 = 1e-5;

/// Past the box's bounds by more than the carried heading's error moves a corner (1e-11 m).
const AABB_SLACK_M: f64 = 1e-6;

/// The box test's chunk: one NEON register of f32.
const F32_LANES: usize = 4;

/// A padding centre, so far from any state that it is never inside the box nor near it.
const FAR_M: f32 = 1e6;

#[cfg(not(target_arch = "aarch64"))]
use sure_close_scalar as sure_close;

/// Whether any centre `(rx, ry)` (a padded list) is inside the box `[x0, x1, y0, y1]` at `q`
/// heading `(s, c)` by more than `e`, and whether any is inside it grown by `e`: one pass, no exit
/// (a list is a few dozen cells). `sure_close` itself off aarch64, its reference in tests on it.
#[cfg(any(test, not(target_arch = "aarch64")))]
fn sure_close_scalar(
    rx: &[f32],
    ry: &[f32],
    (qx, qy): (f32, f32),
    (s, c): (f32, f32),
    [x0, x1, y0, y1]: [f32; 4],
    e: f32,
) -> (bool, bool) {
    let (mut sure, mut close) = (false, false);
    for (&px, &py) in rx.iter().zip(ry) {
        let (dx, dy) = (px - qx, py - qy);
        let (u, v) = (c * dx + s * dy, -s * dx + c * dy);
        sure |= (u >= x0 + e) & (u <= x1 - e) & (v >= y0 + e) & (v <= y1 - e);
        close |= (u >= x0 - e) & (u <= x1 + e) & (v >= y0 - e) & (v <= y1 + e);
    }
    (sure, close)
}

/// [`sure_close`] in NEON, four centres a register, the same products and sums (no fused
/// multiply-add) so every lane's offsets are the scalar ones to the bit. The compiler's own
/// vectorisation of the scalar loop was half the corridor's solve.
#[cfg(target_arch = "aarch64")]
#[inline]
fn sure_close(
    rx: &[f32],
    ry: &[f32],
    (qx, qy): (f32, f32),
    (s, c): (f32, f32),
    [x0, x1, y0, y1]: [f32; 4],
    e: f32,
) -> (bool, bool) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is part of the aarch64 baseline, and each load reads one exact chunk of four.
    // The lists are padded to whole chunks, so `chunks_exact` leaves no remainder.
    unsafe {
        let (vqx, vqy, vs, vc) = (
            vdupq_n_f32(qx),
            vdupq_n_f32(qy),
            vdupq_n_f32(s),
            vdupq_n_f32(c),
        );
        let vns = vdupq_n_f32(-s);
        let (sx0, sx1, sy0, sy1) = (
            vdupq_n_f32(x0 + e),
            vdupq_n_f32(x1 - e),
            vdupq_n_f32(y0 + e),
            vdupq_n_f32(y1 - e),
        );
        let (cx0, cx1, cy0, cy1) = (
            vdupq_n_f32(x0 - e),
            vdupq_n_f32(x1 + e),
            vdupq_n_f32(y0 - e),
            vdupq_n_f32(y1 + e),
        );
        let (mut sure, mut close) = (vdupq_n_u32(0), vdupq_n_u32(0));
        for (px, py) in rx.chunks_exact(F32_LANES).zip(ry.chunks_exact(F32_LANES)) {
            let dx = vsubq_f32(vld1q_f32(px.as_ptr()), vqx);
            let dy = vsubq_f32(vld1q_f32(py.as_ptr()), vqy);
            let u = vaddq_f32(vmulq_f32(vc, dx), vmulq_f32(vs, dy));
            let v = vaddq_f32(vmulq_f32(vns, dx), vmulq_f32(vc, dy));
            let su = vandq_u32(vcgeq_f32(u, sx0), vcleq_f32(u, sx1));
            let sv = vandq_u32(vcgeq_f32(v, sy0), vcleq_f32(v, sy1));
            sure = vorrq_u32(sure, vandq_u32(su, sv));
            let cu = vandq_u32(vcgeq_f32(u, cx0), vcleq_f32(u, cx1));
            let cv = vandq_u32(vcgeq_f32(v, cy0), vcleq_f32(v, cy1));
            close = vorrq_u32(close, vandq_u32(cu, cv));
        }
        (vmaxvq_u32(sure) != 0, vmaxvq_u32(close) != 0)
    }
}

impl BoxRules {
    /// The rules for a solve from `pose` on `crop`; `None` for a circle.
    pub fn new(fp: Footprint, crop: &Grid<u8>, pose: Pose2) -> Option<Self> {
        (!fp.is_circle()).then(|| Self::on(Arc::new(BoxCells::new(&fp, crop)), fp, crop, pose))
    }

    /// The rules from `pose` with `crop`'s shared cells, built for `fp`.
    pub(super) fn on(cells: Arc<BoxCells>, fp: Footprint, crop: &Grid<u8>, pose: Pose2) -> Self {
        let fp = fp.boxed();
        Self {
            fp,
            pressed: fp.pressed(crop, pose.x_m, pose.y_m, pose.theta_rad),
            cells,
            sides: fp.bounds().unwrap_or_default(),
        }
    }

    /// Whether any edge cell a state in crop cell `i` can hold is inside the box at `q`, whose
    /// heading's sine and cosine are `(s, c)`: `contains_local`'s test.
    fn any_inside(&self, i: usize, q: Pose2, trig: (f64, f64)) -> bool {
        // No edge centre in the box's axis-aligned bounds is none inside it, in f64 or f32: most
        // states in a corridor, whose walls lie beside the box. Cheaper than even an 8-cell list.
        if !self.aabb_holds_edges(q, trig) {
            return false;
        }
        self.list_inside(i, q, trig)
    }

    /// Whether the box at `q` heading `(s, c)` has an edge cell's centre in its axis-aligned
    /// bounds, widened by [`AABB_SLACK_M`].
    fn aabb_holds_edges(&self, q: Pose2, (s, c): (f64, f64)) -> bool {
        let [x0, x1, y0, y1] = self.sides;
        let lo_hi = |a: f64, b: f64| (a.min(b), a.max(b));
        let (ux, uy) = (lo_hi(c * x0, c * x1), lo_hi(-s * y0, -s * y1));
        let (vx, vy) = (lo_hi(s * x0, s * x1), lo_hi(c * y0, c * y1));
        let e = AABB_SLACK_M;
        self.cells.any_edge_in([
            q.x_m + ux.0 + uy.0 - e,
            q.x_m + ux.1 + uy.1 + e,
            q.y_m + vx.0 + vy.0 - e,
            q.y_m + vx.1 + vy.1 + e,
        ])
    }

    /// [`BoxRules::any_inside`] on cell `i`'s whole list, no bounds first.
    fn list_inside(&self, i: usize, q: Pose2, (s, c): (f64, f64)) -> bool {
        // In f32 from the crop's origin first: a cell inside the box by more than F32_SLACK_M is
        // inside, one outside the box grown by it is outside, and only a cell between the two (a
        // state within 10 um of touching it) takes the f64 test. The answer is the f64 test's,
        // always (a corridor's walls made the box test half a solve).
        let (rx, ry) = self.cells.rel(i);
        let [x0, x1, y0, y1] = self.sides.map(|v| v as f32);
        let e = F32_SLACK_M;
        let (ox, oy) = self.cells.origin;
        let (qx, qy) = ((q.x_m - ox) as f32, (q.y_m - oy) as f32);
        let (s32, c32) = (s as f32, c as f32);
        let (sure, close) = sure_close(rx, ry, (qx, qy), (s32, c32), [x0, x1, y0, y1], e);
        sure || (close && self.any_inside_f64(i, q, (s, c)))
    }

    /// [`BoxRules::any_inside`] in f64 throughout.
    fn any_inside_f64(&self, i: usize, q: Pose2, (s, c): (f64, f64)) -> bool {
        let [x0, x1, y0, y1] = self.sides;
        let (lx, ly) = self.cells.of(i);
        lx.chunks(8).zip(ly.chunks(8)).any(|(xs, ys)| {
            xs.iter().zip(ys).fold(false, |hit, (&px, &py)| {
                let (dx, dy) = (px - q.x_m, py - q.y_m);
                let (u, v) = (c * dx + s * dy, -s * dx + c * dy);
                hit | ((u >= x0) & (u <= x1) & (v >= y0) & (v <= y1))
            })
        })
    }

    /// Whether any of crop cell `i`'s edge cells is within `r` of `q`, branch-free as
    /// [`BoxRules::any_inside`]; `r` at most the circumscribed radius.
    fn any_within(&self, i: usize, q: Pose2, r: f64) -> bool {
        let r2 = r * r;
        let (lx, ly) = self.cells.of(i);
        lx.chunks(8).zip(ly.chunks(8)).any(|(xs, ys)| {
            xs.iter().zip(ys).fold(false, |hit, (&px, &py)| {
                let (dx, dy) = (px - q.x_m, py - q.y_m);
                hit | (dx * dx + dy * dy <= r2)
            })
        })
    }

    /// The outline at `q`, in crop cell `i`, keeps off what it may not touch; a base on nothing
    /// needs no per-cell list (the common case, and allocation-free).
    fn off(&self, crop: &Grid<u8>, i: usize, q: Pose2, trig: (f64, f64)) -> bool {
        if self.pressed.is_empty() {
            !self.any_inside(i, q, trig)
        } else {
            self.fp
                .keeps_off(&self.pressed, crop, q.x_m, q.y_m, q.theta_rad)
        }
    }

    /// Whether step `u` from state `from` to `to` breaks the guard's box rules; the cells are the
    /// states' indices into `crop` (`None` off it), looked up once a state, and `trig` the sine
    /// and cosine of `to`'s heading the rollout carries (within 1e-11 of libm's, the rollout's own).
    #[inline]
    fn breaks(
        &self,
        crop: &Grid<u8>,
        (from, from_cell): (Pose2, Option<usize>),
        u: DiffTwist,
        (to, to_cell, trig): (Pose2, Option<usize>, (f64, f64)),
    ) -> bool {
        let near = |c: Option<usize>| c.filter(|&i| self.cells.near[i]);
        let spin = u.v.abs() < SPIN_V_EPS && u.w != 0.0;
        (spin
            && near(from_cell).is_some_and(|i| self.any_within(i, from, self.fp.circumscribed_m())))
            || near(to_cell).is_some_and(|i| !self.off(crop, i, to, trig))
    }
}

/// Metres from every cell of `crop` to `(x, y)`'s cell, 8-connected through the cells `blocked`
/// does not name; infinite where no such route exists. A rollout that runs straight at an
/// obstacle and stops at its ring sees no further progress on it, one that swings wide does.
/// Arc length along a blocked path would favour the first, and MPPI would park at the ring.
pub(super) fn cost_to_go_through(
    crop: &Grid<u8>,
    x: f64,
    y: f64,
    blocked: &dyn Fn(usize) -> bool,
) -> Grid<f32> {
    let mut d = Grid {
        origin_x: crop.origin_x,
        origin_y: crop.origin_y,
        res: crop.res,
        width: crop.width,
        height: crop.height,
        data: vec![f32::INFINITY; crop.data.len()],
    };
    let Some((sx, sy)) = crop.cell_of(x, y) else {
        return d;
    };
    let wall: Vec<bool> = (0..crop.data.len()).map(blocked).collect();
    let (w, h) = (crop.width as isize, crop.height as isize);
    let res = crop.res as f32;
    // A bucket queue one cell wide, not a heap: every edge is at
    // least a cell, so nothing a bucket's nodes relax lands back before it. A node improved
    // after it was queued is skipped as stale and taken again from its new bucket, so the field
    // is the same minimum over the same sums as the heap's, to the bit.
    let bucket = |v: f32| (v / res) as usize;
    let mut buckets: Vec<Vec<(u32, f32)>> = vec![Vec::new(); 1];
    let s0 = sy * crop.width + sx;
    d.data[s0] = 0.0;
    buckets[0].push((s0 as u32, 0.0));
    let mut b = 0;
    while b < buckets.len() {
        while let Some((i, dc)) = buckets[b].pop() {
            let i = i as usize;
            if dc > d.data[i] {
                continue;
            }
            let (cx, cy) = ((i % crop.width) as isize, (i / crop.width) as isize);
            for (dx, dy) in [
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ] {
                let (nx, ny) = (cx + dx, cy + dy);
                if nx < 0 || ny < 0 || nx >= w || ny >= h {
                    continue;
                }
                let k = (ny * w + nx) as usize;
                if wall[k] {
                    continue;
                }
                let nd = dc
                    + if dx != 0 && dy != 0 {
                        res * std::f32::consts::SQRT_2
                    } else {
                        res
                    };
                if nd < d.data[k] {
                    d.data[k] = nd;
                    let nb = bucket(nd).max(b);
                    if nb >= buckets.len() {
                        buckets.resize(nb + 1, Vec::new());
                    }
                    buckets[nb].push((k as u32, nd));
                }
            }
        }
        b += 1;
    }
    d
}

/// The centre of the first clear cell past the window's first stretch through the inscribed ring,
/// if it comes clear. The cell, not the first clear sample: the samples are spaced from wherever
/// the foot is, so a sample's cell flipped with the foot and the field was rebuilt every second
/// tick; the cell where the path itself comes clear stays put.
pub(super) fn rejoin(
    window: &[WindowPoint],
    crop: &Grid<u8>,
    cell_blocked: &dyn Fn(usize) -> bool,
) -> Option<(f64, f64)> {
    let cell = |x: f64, y: f64| {
        crop.cell_of(x, y)
            .map(|(cx, cy)| (cx, cy, cy * crop.width + cx))
    };
    let blocked = |p: &WindowPoint| cell(p.x, p.y).is_some_and(|c| cell_blocked(c.2));
    let clear = |x: f64, y: f64| cell(x, y).is_some_and(|c| !cell_blocked(c.2));
    let first = window.iter().position(blocked)?;
    let j = first + window[first..].iter().position(|p| clear(p.x, p.y))?;
    let (a, b) = (window[j - 1], window[j]);
    let at = |f: f64| (a.x + f * (b.x - a.x), a.y + f * (b.y - a.y));
    // Bisect the 5 cm between the last sample short of it and the first clear one: `hi` stays
    // clear, and lands in the first clear cell along the chord.
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..16 {
        let m = 0.5 * (lo + hi);
        let (x, y) = at(m);
        if clear(x, y) { hi = m } else { lo = m }
    }
    let (x, y) = at(hi);
    cell(x, y).map(|(cx, cy, _)| crop.center(cx, cy))
}

impl Lanes {
    /// Lane `l`'s cost in `job`, its controls `seq`, its states rolled from `job.pose`: infinite
    /// when a state lands on an inscribed or lethal cell, or closes on a mover inside its disc at
    /// that step's predicted centre. Off the crop is free, as the guard reads it: what the crop
    /// cannot see is not an obstacle it knows of.
    #[inline]
    pub(super) fn cost(&self, l: usize, seq: &[DiffTwist], job: &Job) -> f64 {
        let Job {
            pose,
            current,
            target,
            crop,
            p,
            ..
        } = *job;
        let w = &p.weights;
        let n = seq.len() as f64;
        let (mut path, mut heading, mut goal_yaw, mut obstacle) = (0.0, 0.0, 0.0, 0.0);
        let (mut smooth, mut reverse) = (0.0, 0.0);
        let mut prev = current;
        let mut q = pose;
        let mut s_end = 0.0;
        let walk = if p.predict_people { p.dt_s } else { 0.0 };
        let goal_r2 = w.goal_yaw_radius_m * w.goal_yaw_radius_m;
        // The rollout starts at the window's foot.
        let mut near_j = 0;
        let mut cell0 = crop.and_then(|g| g.cell_of(q.x_m, q.y_m).map(|(x, y)| y * g.width + x));
        for (k, u) in seq.iter().enumerate() {
            let (from, from_cell) = (q, cell0);
            q = Pose2 {
                x_m: self.x[k][l],
                y_m: self.y[k][l],
                theta_rad: self.th[k][l],
            };
            let cell = (self.cell[k][l] != u32::MAX).then_some(self.cell[k][l] as usize);
            let c = cell.zip(crop).map_or(0, |(i, g)| g.data[i]);
            if c >= INSCRIBED || cuts_off(target.movers, pose, q, (k + 1) as f64 * walk) {
                return f64::INFINITY;
            }
            if let (Some(b), Some(g)) = (target.body, crop)
                && b.breaks(
                    g,
                    (from, from_cell),
                    *u,
                    (q, cell, (self.sn[k][l], self.cs[k][l])),
                )
            {
                return f64::INFINITY;
            }
            cell0 = cell;
            obstacle += f64::from(c) / f64::from(MAX_NON_INSCRIBED);
            if target.detour.is_none() && !target.window.is_empty() {
                let (j, d2) = nearest_from(target.window, near_j, q.x_m, q.y_m);
                near_j = j;
                let wp = target.window[j];
                path += d2.sqrt();
                heading += wrap_near(q.theta_rad - wp.yaw).abs();
                s_end = wp.s;
            }
            if let Some((gx, gy, gyaw)) = target.goal
                && (q.x_m - gx).powi(2) + (q.y_m - gy).powi(2) < goal_r2
            {
                goal_yaw += wrap_near(gyaw - q.theta_rad).abs();
            }
            smooth += w.dv * (u.v - prev.v).powi(2) + w.dw * (u.w - prev.w).powi(2);
            reverse += (-u.v).max(0.0) * p.dt_s;
            prev = *u;
        }
        if let Some(field) = target.detour {
            // A rollout that ends where no route reaches gains nothing; one that starts there (the
            // start inside the ring) collided at its first state already.
            let at = |q: Pose2| field.at_xy(q.x_m, q.y_m).unwrap_or(f32::INFINITY);
            let (d0, d1) = (at(pose), at(q));
            s_end = if d1.is_finite() && d0.is_finite() {
                f64::from(d0 - d1)
            } else {
                0.0
            };
        }
        let mut cost = (w.path * path + w.heading * heading + w.goal_yaw * goal_yaw) / n
            + w.obstacle * obstacle / n
            + smooth
            + w.reverse * reverse
            - w.progress * s_end;
        if let Some((gx, gy, _)) = target.goal {
            cost += w.goal * (q.x_m - gx).hypot(q.y_m - gy);
        }
        cost
    }
}

/// The nearest window point to `(x, y)` and its squared distance, by a walk from `from`, the
/// previous state's: a rollout moves a few centimetres a step along a window resampled every 5 cm, so its nearest point moves a few indices, not the
/// whole window (the scan was most of a solve). A path doubling back inside the
/// window can stop the walk at a local nearest; the window is the path ahead, so that is rare.
#[inline]
fn nearest_from(window: &[WindowPoint], from: usize, x: f64, y: f64) -> (usize, f64) {
    let d2 = |j: usize| (window[j].x - x).powi(2) + (window[j].y - y).powi(2);
    let mut j = from.min(window.len() - 1);
    let mut best = d2(j);
    loop {
        if j + 1 < window.len() {
            let u = d2(j + 1);
            if u < best {
                (j, best) = (j + 1, u);
                continue;
            }
        }
        if j > 0 {
            let d = d2(j - 1);
            if d < best {
                (j, best) = (j - 1, d);
                continue;
            }
        }
        return (j, best);
    }
}

/// A state `q` inside a mover's disc, `t` seconds on, and closer to its centre than `pose` is to
/// where it stands now. The guard's rule: inside a disc, leaving is allowed, and so is staying
/// put, or a person walking at a resting base leaves no free rollout.
fn cuts_off(movers: &[Mover], pose: Pose2, q: Pose2, t: f64) -> bool {
    if movers.is_empty() {
        return false;
    }
    let moved = (q.x_m - pose.x_m).hypot(q.y_m - pose.y_m) > 1e-6;
    moved
        && movers.iter().any(|m| {
            let d = (q.x_m - (m.x + m.vx * t)).hypot(q.y_m - (m.y + m.vy * t));
            d < m.r && d < (pose.x_m - m.x).hypot(pose.y_m - m.y) - 1e-3
        })
}

#[cfg(test)]
mod tests {
    use super::super::fixtures::*;
    use super::super::rollout::{Draw, XorShift, sample};
    use super::*;

    use crate::costmap::{CostParams, costmap};
    use crate::follow::{Base, Limits};
    use crate::footprint::{REFERENCE_BOX, TEST_HULL};
    use crate::test_support::base;

    /// A batch draws each sample as `sample` draws it alone, rolls each as the base steps it,
    /// and costs each as `rollout_cost` does alone: a lane is its own whatever its neighbours,
    /// the short last batch's padding included.
    #[test]
    fn a_batch_scores_every_sample_as_it_scores_alone() {
        let p = exact();
        let (k, h) = (21, p.steps);
        let lim = Limits::default();
        let mean: Vec<DiffTwist> = (0..h)
            .map(|t| DiffTwist {
                v: 0.15,
                w: 0.4 * (t as f64 * 0.3).sin(),
            })
            .collect();
        let current = DiffTwist { v: 0.1, w: 0.2 };
        let crop = crop_with(&[(0.7, -0.1, 0.9, 0.3)]);
        let rules = BoxRules::new(crate::footprint::REFERENCE_BOX, &crop, Pose2::default());
        let window = path_window(&[(0.0, 0.0), (2.0, 0.0)], 0, 0.0, 1.6, 0.05).0;
        let target = Target {
            window: &window,
            goal: None,
            detour: None,
            warm: &[],
            movers: &[],
            body: rules.as_ref(),
        };
        let pose = Pose2 {
            x_m: 0.05,
            y_m: -0.02,
            theta_rad: 0.3,
        };
        let job = Job {
            solve: 5,
            p: &p,
            lim: &lim,
            pose,
            current,
            mean: &mean,
            target: &target,
            crop: Some(&crop),
        };
        let (mut ctl, mut costs) = (vec![DiffTwist::ZERO; k * h], vec![0.0; k]);
        job.score(0, &mut ctl, &mut costs, &mut Lanes::default());
        let b = base();
        let mut finite = 0;
        for i in 0..k {
            let mut alone = vec![DiffTwist::ZERO; h];
            sample(i, 5, &p, &lim, current, Draw::of(i, &mean, &[]), &mut alone);
            assert_eq!(ctl[i * h..(i + 1) * h], alone[..], "sample {i}");
            let c = rollout_cost(pose, current, &alone, &target, Some(&crop), &p);
            assert_eq!(costs[i].to_bits(), c.to_bits(), "sample {i}");
            finite += usize::from(c.is_finite());
            let mut lanes = Lanes::default();
            lanes.propagate(pose, |_, t| alone[t], h, p.dt_s, Some(&crop));
            let mut q = pose;
            for (t, u) in alone.iter().enumerate() {
                q = b.step(q, *u, p.dt_s);
                let d = (lanes.x[t][0] - q.x_m).hypot(lanes.y[t][0] - q.y_m);
                assert!(d < 1e-9, "sample {i} step {t}: {d}");
                assert!(
                    (lanes.th[t][0] - q.theta_rad).abs() < 1e-9,
                    "sample {i} step {t}"
                );
            }
        }
        assert!(finite > 3 && finite < k, "{finite} of {k} free");
    }

    /// The rejoin is where the path itself comes clear: the same cell whatever the foot's phase
    /// against the 5 cm samples, on a diagonal path too.
    #[test]
    fn the_rejoin_does_not_move_with_the_foot() {
        let crop = crop_with(&[(0.9, 0.2, 1.1, 0.5)]);
        let path = [(0.0, 0.0), (3.0, 1.1)];
        let blocked = |i: usize| crop.data[i] >= INSCRIBED;
        let mut seen: Vec<(f64, f64)> = (0..25)
            .filter_map(|k| {
                let (w, _) = path_window(&path, 0, k as f64 * 0.002 / 3.2, 2.5, 0.05);
                rejoin(&w, &crop, &blocked)
            })
            .collect();
        assert_eq!(seen.len(), 25);
        seen.dedup();
        assert_eq!(seen.len(), 1, "{seen:?}");
    }

    #[test]
    fn the_window_resamples_the_path_ahead_of_the_foot() {
        let path = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)];
        // Foot half-way along the first segment, 0.8 m of window at 0.25 m.
        let (w, ends) = path_window(&path, 0, 0.5, 0.8, 0.25);
        assert!(!ends);
        let xy: Vec<(f64, f64, f64)> = w.iter().map(|p| (p.x, p.y, p.s)).collect();
        let want = [
            (0.5, 0.0, 0.0),
            (0.75, 0.0, 0.25),
            (1.0, 0.0, 0.5),
            (1.0, 0.25, 0.75),
            (1.0, 0.5, 1.0),
        ];
        assert_eq!(xy.len(), want.len(), "{xy:?}");
        for (a, b) in xy.iter().zip(want) {
            assert!(
                (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9 && (a.2 - b.2).abs() < 1e-9,
                "{xy:?}"
            );
        }
        assert!((w[3].yaw - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        // Long enough to reach the end: the end itself is the last point.
        let (w, ends) = path_window(&path, 0, 0.5, 5.0, 0.3);
        assert!(ends);
        let last = w.last().unwrap();
        assert!(
            (last.x - 1.0).abs() < 1e-12
                && (last.y - 1.0).abs() < 1e-12
                && (last.s - 1.5).abs() < 1e-12
        );
    }

    /// A wall 0.425 m ahead: past the box's 0.3507 m nose, inside its 0.4714 m corner circle. A
    /// slow turn in place (0.1 rad in all) keeps the box itself off the wall, but the guard
    /// refuses any turn in place there, so for a box the rollout is never free; for a circle the
    /// same turn sweeps nothing new.
    #[test]
    fn a_turn_in_place_by_a_wall_is_no_free_rollout_for_the_box() {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        let (ix, _) = g.cell_of(0.43, 0.0).unwrap();
        for iy in 20..60 {
            g.data[iy * 80 + ix] = 54;
        }
        let crop = costmap(
            &g,
            &CostParams {
                footprint: crate::footprint::REFERENCE_BOX,
                ..CostParams::default()
            },
        );
        let pose = Pose2::default();
        let spin = vec![DiffTwist { v: 0.0, w: 0.05 }; exact().steps];
        let window = [WindowPoint {
            x: 0.0,
            y: 0.0,
            s: 0.0,
            yaw: 0.0,
        }];
        let rules = BoxRules::new(crate::footprint::REFERENCE_BOX, &crop, pose);
        let target = |body| Target {
            window: &window,
            goal: None,
            detour: None,
            warm: &[],
            movers: &[],
            body,
        };
        let c = |body| {
            rollout_cost(
                pose,
                DiffTwist::ZERO,
                &spin,
                &target(body),
                Some(&crop),
                &exact(),
            )
        };
        assert!(c(rules.as_ref()).is_infinite());
        assert!(c(None).is_finite());
    }

    /// Every state's per-cell list judges as the full check over every occupied cell does, box
    /// and corner circle, over a block, a wall and a diagonal line, at many headings: the lists
    /// lose no cell a state in the cell can reach, nor one in the corners of the box round a hull.
    #[test]
    fn the_per_cell_lists_judge_as_the_full_check() {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        for iy in 0..80 {
            for ix in 0..80 {
                let block = (45..55).contains(&ix) && (30..45).contains(&iy);
                let wall = iy == 52 || iy == 53;
                if block || wall || ix + 10 == iy {
                    g.data[iy * 80 + ix] = 54;
                }
            }
        }
        for fp in [REFERENCE_BOX, TEST_HULL] {
            let crop = costmap(
                &g,
                &CostParams {
                    footprint: fp,
                    ..CostParams::default()
                },
            );
            let r = BoxRules::new(fp, &crop, Pose2::default()).unwrap();
            // What it judges by.
            let fp = fp.boxed();
            let mut checked = 0;
            for k in 0..13_000 {
                let q = Pose2 {
                    x_m: -0.5 + (k % 113) as f64 * 0.0137,
                    y_m: -0.4 + (k / 113) as f64 * 0.0131,
                    theta_rad: k as f64 * 0.37,
                };
                let Some(i) = crop.cell_of(q.x_m, q.y_m).map(|(x, y)| y * 80 + x) else {
                    continue;
                };
                if crop.data[i] >= INSCRIBED {
                    continue;
                }
                let near = r.cells.near[i];
                let full = fp.first_hit(&crop, q.x_m, q.y_m, q.theta_rad).is_some();
                assert_eq!(
                    near && r.any_inside(i, q, q.theta_rad.sin_cos()),
                    full,
                    "{q:?}"
                );
                let turn = fp.turn_hit(&crop, q.x_m, q.y_m).is_some();
                assert_eq!(
                    near && r.any_within(i, q, fp.circumscribed_m()),
                    turn,
                    "{q:?}"
                );
                checked += usize::from(full) + usize::from(turn);
            }
            assert!(checked > 1000, "{checked}");
        }
    }

    /// Inside a solid block only its edge cells are listed, and the box test says the same for a
    /// box straddling the block's edge as it would over every cell.
    #[test]
    fn the_box_rules_list_only_edge_cells_and_judge_the_same() {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        for iy in 30..50 {
            for ix in 45..65 {
                g.data[iy * 80 + ix] = 54;
            }
        }
        let crop = costmap(
            &g,
            &CostParams {
                footprint: crate::footprint::REFERENCE_BOX,
                ..CostParams::default()
            },
        );
        let r = BoxRules::new(crate::footprint::REFERENCE_BOX, &crop, Pose2::default()).unwrap();
        // The 20 x 20 block's edge is 76 cells; its 324 inner ones are not listed.
        let mut listed: Vec<(u64, u64)> = (r.cells.xs.iter().zip(&r.cells.ys))
            .map(|(x, y)| (x.to_bits(), y.to_bits()))
            .collect();
        listed.sort_unstable();
        listed.dedup();
        assert_eq!(listed.len(), 76);
        for k in 0..40 {
            let q = Pose2 {
                x_m: 0.05 + k as f64 * 0.01,
                y_m: -0.4 + k as f64 * 0.02,
                theta_rad: k as f64 * 0.15,
            };
            let full = crate::footprint::REFERENCE_BOX
                .first_hit(&crop, q.x_m, q.y_m, q.theta_rad)
                .is_some();
            let centre_in = crop.at_xy(q.x_m, q.y_m).is_some_and(|c| c >= INSCRIBED);
            let i = crop.cell_of(q.x_m, q.y_m).map(|(x, y)| y * 80 + x).unwrap();
            let trig = q.theta_rad.sin_cos();
            assert_eq!(
                r.any_inside(i, q, trig) || centre_in,
                full || centre_in,
                "{q:?}"
            );
        }
    }

    /// The bounds never refuse a state the list finds inside, and they do refuse most corridor
    /// states (what they are for).
    #[test]
    fn the_box_bounds_skip_only_what_the_list_clears() {
        let mut g = Grid::new(-2.0, -2.0, 0.05, 80, 80, -10i8);
        for iy in 0..80 {
            for ix in 0..80 {
                let (_, y) = g.center(ix, iy);
                if y.abs() >= 0.35 || (ix == 60 && iy % 3 == 0) {
                    g.data[iy * 80 + ix] = 54;
                }
            }
        }
        let fp = crate::footprint::REFERENCE_BOX;
        let crop = costmap(
            &g,
            &CostParams {
                footprint: fp,
                ..CostParams::default()
            },
        );
        let r = BoxRules::new(fp, &crop, Pose2::default()).unwrap();
        let (mut inside, mut skipped) = (0, 0);
        for k in 0..20_000 {
            let q = Pose2 {
                x_m: -1.5 + (k % 151) as f64 * 0.0199,
                y_m: -0.07 + (k / 151) as f64 * 0.0011,
                theta_rad: (k as f64 * 0.731).sin() * 0.25,
            };
            let i = crop.cell_of(q.x_m, q.y_m).map(|(x, y)| y * 80 + x).unwrap();
            let trig = q.theta_rad.sin_cos();
            let listed = r.list_inside(i, q, trig);
            assert!(!listed || r.aabb_holds_edges(q, trig), "{q:?}");
            assert_eq!(r.any_inside(i, q, trig), listed, "{q:?}");
            inside += usize::from(listed);
            skipped += usize::from(!r.aabb_holds_edges(q, trig));
        }
        assert!(inside > 1000 && skipped > 5000, "{inside} {skipped}");
    }

    /// The NEON box test answers as the scalar one, on centres spread round the box and on its
    /// sides grown and shrunk by the slack, where the two masks part.
    #[test]
    fn the_vector_box_test_is_the_scalar_one() {
        let sides = [-0.111f32, 0.351, -0.315, 0.315];
        let e = F32_SLACK_M;
        let mut rng = XorShift::new(7);
        let mut parts = [0usize; 4];
        for k in 0..20_000 {
            let n = 4 * (1 + k % 9);
            let th = rng.uniform() as f32 * 6.3;
            let (s, c) = th.sin_cos();
            let q = (rng.uniform() as f32 * 4.0, rng.uniform() as f32 * 4.0);
            let (mut rx, mut ry) = (vec![FAR_M; n], vec![FAR_M; n]);
            for j in 0..n - (k % 4) {
                // A local point, on a slack boundary one time in four, mapped to the crop.
                let mut u = sides[0] - 0.2 + rng.uniform() as f32 * 0.86;
                let mut v = sides[2] - 0.2 + rng.uniform() as f32 * 1.03;
                if rng.uniform() < 0.25 {
                    u = [sides[0] - e, sides[0] + e, sides[1] - e, sides[1] + e][j % 4];
                }
                if rng.uniform() < 0.25 {
                    v = [sides[2] - e, sides[2] + e, sides[3] - e, sides[3] + e][j % 4];
                }
                (rx[j], ry[j]) = (q.0 + c * u - s * v, q.1 + s * u + c * v);
            }
            let want = sure_close_scalar(&rx, &ry, q, (s, c), sides, e);
            assert_eq!(sure_close(&rx, &ry, q, (s, c), sides, e), want, "{k}");
            parts[usize::from(want.0) * 2 + usize::from(want.1)] += 1;
        }
        // Sure and close, close only, and neither all occur (sure implies close).
        assert!(
            parts[3] > 100 && parts[1] > 100 && parts[0] > 100,
            "{parts:?}"
        );
    }

    /// A list's padding is no cell: at the crop's origin, where a pad at zero offset would sit
    /// under the box, the one real cell ahead of the bumper leaves the box clear.
    #[test]
    fn a_padded_list_holds_no_phantom_cell() {
        let mut g = Grid::new(0.0, 0.0, 0.05, 80, 80, -10i8);
        g.data[9] = 54;
        let crop = costmap(&g, &CostParams::default());
        let fp = crate::footprint::REFERENCE_BOX;
        let r = BoxRules::new(fp, &crop, Pose2::default()).unwrap();
        let q = Pose2 {
            x_m: 0.01,
            y_m: 0.01,
            theta_rad: 0.0,
        };
        assert_eq!(r.cells.of(0).0.len(), 1);
        assert_eq!(r.cells.rel(0).0.len(), F32_LANES);
        assert!(!r.list_inside(0, q, (0.0, 1.0)));
        assert!(fp.first_hit(&crop, q.x_m, q.y_m, 0.0).is_none());
    }
}
