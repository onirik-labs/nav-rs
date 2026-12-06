//! MPPI, sampling-based MPC beside the regulated pure pursuit: `samples` control sequences drawn
//! around the last solution, rolled out through [`Base::step`], scored against the path and the
//! crop, averaged with softmin weights. [`MppiFollower`] hands the RPP [`Follower`] the opening
//! turn, the final turn onto the goal's heading and the turns in place `MppiFollower::hands_over`
//! names (what the planner judges on an arc), and falls back to it when no rollout is free.
//! Deterministic: a seeded xorshift, one stream per sample and solve; the clock enters only when
//! [`MppiParams::budget`] cuts a solve short.

#[cfg(feature = "parallel")]
use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::controller::{ControlInput, ControlStep, Controller, Mover};
use crate::costmap::{INSCRIBED, MAX_NON_INSCRIBED};
use crate::follow::{Base, DiffTwist, FollowParams, Follower, Limits, Phase};
use crate::footprint::{Footprint, Pressed};
use crate::guard::turn_clear;
use crate::{Grid, Pose2, wrap};

/// Rollouts scored between two looks at the clock.
const CHUNK: usize = 32;

/// What a rollout pays. Distances are metres, angles radians; every term is a mean over the
/// rollout's states unless it says otherwise, so a weight does not change meaning with `steps`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct MppiWeights {
    /// Per metre from the path.
    pub path: f64,
    /// Per metre of progress along the path at the rollout's end: a reward.
    pub progress: f64,
    /// Per radian off the path's direction.
    pub heading: f64,
    /// Per metre from the goal at the rollout's end, once the goal is in the path window.
    pub goal: f64,
    /// Per radian off the goal's heading, over the states within `goal_yaw_radius_m` of it.
    pub goal_yaw: f64,
    pub goal_yaw_radius_m: f64,
    /// Per unit of crop cost (`cost / 252`). An inscribed or lethal cell is a collision: the
    /// rollout's weight is zero, whatever this says.
    pub obstacle: f64,
    /// Per (m/s)^2 and (rad/s)^2 of change between steps, summed, the first against the current.
    pub dv: f64,
    pub dw: f64,
    /// Per metre driven backwards, summed.
    pub reverse: f64,
}

impl Default for MppiWeights {
    fn default() -> Self {
        Self {
            path: 4.0,
            progress: 12.0,
            heading: 0.5,
            goal: 8.0,
            goal_yaw: 0.5,
            goal_yaw_radius_m: 0.3,
            obstacle: 4.0,
            dv: 2.5,
            dw: 1.5,
            reverse: 20.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct MppiParams {
    /// Rollouts per solve.
    pub samples: usize,
    /// Rollout length in steps of `dt_s`.
    pub steps: usize,
    pub dt_s: f64,
    /// Sampling noise, one standard deviation: m/s and rad/s.
    pub sigma_v: f64,
    pub sigma_w: f64,
    /// Softmin temperature, in cost units: smaller follows the best rollout more greedily.
    pub lambda: f64,
    pub weights: MppiWeights,
    pub seed: u64,
    /// Sample 2 is the RPP follower's own command sequence over the horizon.
    pub warm_rpp: bool,
    /// Wall-clock cap on a solve's scoring, looked at every 32 rollouts; the first 32 always run.
    /// A cut makes the step wall-clock dependent: scenarios assert `budget_cuts == 0`.
    pub budget: Duration,
    /// Movers walk on at constant velocity over the horizon; off, they stand where they are.
    pub predict_people: bool,
    /// The share of the way from the current command to the solve's first step taken per
    /// control step, before the ramp: 1 is no filter. The softmin mean jitters solve to solve.
    pub cmd_filter: f64,
    /// Threads scoring rollouts, the caller's included: the helpers take what the caller has not
    /// started, and the commands are the same at any count. Without the `parallel` feature there
    /// are no helpers: any count solves on the caller's thread.
    pub threads: usize,
}

impl Default for MppiParams {
    fn default() -> Self {
        Self {
            samples: 500,
            steps: 20,
            dt_s: 0.1,
            sigma_v: 0.12,
            sigma_w: 0.5,
            lambda: 0.3,
            weights: MppiWeights::default(),
            seed: 0x5eed,
            warm_rpp: true,
            budget: Duration::from_millis(20),
            predict_people: true,
            // Smooths the command between solves. A solve's own braking lags; the guard's does not.
            cmd_filter: 0.2,
            threads: 1,
        }
    }
}

impl MppiParams {
    /// Refuse a set the solver cannot honour.
    pub fn validate(&self) -> Result<(), String> {
        if self.threads == 0 {
            return Err("threads must be >= 1".into());
        }
        if self.samples == 0 || self.steps == 0 {
            return Err(format!(
                "samples {} and steps {} must be >= 1",
                self.samples, self.steps
            ));
        }
        let pos = |v: f64| v > 0.0 && v.is_finite();
        let nonneg = |v: f64| v >= 0.0 && v.is_finite();
        if !(self.cmd_filter > 0.0 && self.cmd_filter <= 1.0) {
            return Err(format!("cmd_filter {} must be in (0, 1]", self.cmd_filter));
        }
        if !pos(self.dt_s) || !pos(self.lambda) {
            return Err(format!(
                "dt_s {} and lambda {} must be > 0",
                self.dt_s, self.lambda
            ));
        }
        let w = &self.weights;
        let all = [
            self.sigma_v,
            self.sigma_w,
            w.path,
            w.progress,
            w.heading,
            w.goal,
            w.goal_yaw,
            w.goal_yaw_radius_m,
            w.obstacle,
            w.dv,
            w.dw,
            w.reverse,
        ];
        if !all.into_iter().all(nonneg) {
            return Err("sigmas and weights must be finite and >= 0".into());
        }
        Ok(())
    }
}

/// splitmix64: decorrelates the per-sample seeds.
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// xorshift64: one stream per (solve, sample), so the draw does not depend on evaluation order
/// and the rollouts can be split across threads without changing a bit.
#[derive(Clone, Copy, Debug)]
struct XorShift(u64);

impl XorShift {
    fn new(seed: u64) -> Self {
        Self(splitmix64(seed) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform on `(0, 1]`.
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    /// Two independent standard normals (Box-Muller).
    fn gauss2(&mut self) -> (f64, f64) {
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let a = std::f64::consts::TAU * self.uniform();
        (r * a.cos(), r * a.sin())
    }

    /// Two standard normals drawn from [`noise_table`] with one step of the stream: Box-Muller's
    /// `ln`, `sqrt`, `sin` and `cos` per draw would be a large share of a solve.
    fn table2(&mut self, table: &[f64; NOISE_TABLE]) -> (f64, f64) {
        let x = self.next_u64();
        let m = NOISE_TABLE as u64 - 1;
        (
            table[((x >> 52) & m) as usize],
            table[((x >> 40) & m) as usize],
        )
    }
}

/// Entries in [`noise_table`]: 32 KiB of f64, inside the core's L1.
const NOISE_TABLE: usize = 4096;

/// Standard normals for the sampler, drawn once by Box-Muller from a fixed seed: every solve's
/// noise is still a pure function of `(seed, solve, sample)`, only cheaper to draw.
fn noise_table() -> &'static [f64; NOISE_TABLE] {
    static TABLE: std::sync::OnceLock<Box<[f64; NOISE_TABLE]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut rng = XorShift::new(0x6e01_5e7a_b1e5);
        let mut t = Box::new([0.0; NOISE_TABLE]);
        for pair in t.chunks_exact_mut(2) {
            let (a, b) = rng.gauss2();
            (pair[0], pair[1]) = (a, b);
        }
        t
    })
}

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
    /// A box footprint's rules, as the guard applies them; `None` for a circle.
    pub body: Option<&'a BoxRules>,
}

/// The guard's box rules for one solve: no state may bring an occupied cell under the outline
/// except as the start allows ([`Footprint::keeps_off`]), and no turn in place may start where an
/// occupied cell is inside the corner circle. Exact checks run only on cells near an obstacle.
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
struct BoxCells {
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
    fn new(fp: &Footprint, crop: &Grid<u8>) -> Self {
        let reach = fp.circumscribed_m() + crop.res * std::f64::consts::FRAC_1_SQRT_2;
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

/// Under this forward speed a step with any turn is a turn in place (the guard's `SPIN_V_EPS`).
const SPIN_V_EPS: f64 = 1e-3;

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
    fn on(cells: Arc<BoxCells>, fp: Footprint, crop: &Grid<u8>, pose: Pose2) -> Self {
        Self {
            fp,
            pressed: fp.pressed(crop, pose.x_m, pose.y_m, pose.theta_rad),
            cells,
            sides: match fp {
                Footprint::Rect {
                    x_min_m,
                    x_max_m,
                    y_min_m,
                    y_max_m,
                } => [x_min_m, x_max_m, y_min_m, y_max_m],
                Footprint::Circle { .. } => [0.0; 4],
            },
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
fn cost_to_go_through(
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
fn rejoin(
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

/// One solve's outcome.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solution {
    /// The first control of the new mean, inside the limits and one control period's ramp from
    /// `current`; `None` when no rollout was collision-free.
    pub cmd: Option<DiffTwist>,
    /// Rollouts scored before the budget ran out, out of `samples`.
    pub evaluated: usize,
    /// Of those, the ones that stayed off inscribed and lethal cells.
    pub free: usize,
    /// The lowest rollout cost (infinite with none free).
    pub min_cost: f64,
}

/// The solver and its warm start. [`Mppi::solve`] once per control tick.
#[derive(Clone, Debug)]
pub struct Mppi {
    pub params: MppiParams,
    /// The previous solution, shifted to start now: the sampling mean.
    mean: Vec<DiffTwist>,
    solves: u64,
    /// Scratch, `samples * steps`: every sampled control.
    controls: Vec<DiffTwist>,
    costs: Vec<f64>,
    best: Vec<Pose2>,
    lanes: Lanes,
    /// `params.threads - 1` helpers, started by the first solve that wants them.
    #[cfg(feature = "parallel")]
    pool: Option<Arc<Pool>>,
    #[cfg(all(test, feature = "parallel"))]
    helper_delay: Duration,
}

impl Mppi {
    pub fn new(params: MppiParams) -> Self {
        Self {
            params,
            mean: vec![DiffTwist::ZERO; params.steps],
            solves: 0,
            controls: Vec::new(),
            costs: Vec::new(),
            best: Vec::new(),
            lanes: Lanes::default(),
            #[cfg(feature = "parallel")]
            pool: None,
            #[cfg(all(test, feature = "parallel"))]
            helper_delay: Duration::ZERO,
        }
    }

    /// Forget the warm start: the base was stopped by someone else.
    pub fn reset(&mut self) {
        self.mean.iter_mut().for_each(|u| *u = DiffTwist::ZERO);
    }

    /// The lowest-cost rollout of the last solve, its states after each step: for debugging.
    pub fn best_rollout(&self) -> &[Pose2] {
        &self.best
    }

    /// `current` is the twist the base is at (the last command), `control_dt` the period to the
    /// next solve: the output's ramp and the warm start's shift.
    pub fn solve(
        &mut self,
        base: &impl Base,
        pose: Pose2,
        current: DiffTwist,
        target: &Target,
        crop: Option<&Grid<u8>>,
        control_dt: f64,
    ) -> Solution {
        let p = self.params;
        let (k, h) = (p.samples, p.steps);
        let lim = base.limits();
        self.controls.resize(k * h, DiffTwist::ZERO);
        self.costs.resize(k, 0.0);
        let solve = self.solves;
        self.solves += 1;
        let start = Instant::now();
        let job = Job {
            solve,
            p: &p,
            lim: &lim,
            pose,
            current,
            mean: &self.mean,
            target,
            crop,
        };
        let chunks = k.div_ceil(CHUNK);
        #[cfg(feature = "parallel")]
        let shared = (p.threads > 1 && chunks > 1).then(|| {
            let sh = Arc::new(Shared {
                solve,
                p,
                lim,
                pose,
                current,
                mean: self.mean.clone(),
                window: target.window.to_vec(),
                goal: target.goal,
                detour: target.detour.cloned(),
                warm: target.warm.to_vec(),
                movers: target.movers.to_vec(),
                body: target.body.cloned(),
                crop: crop.cloned(),
                next: AtomicUsize::new(0),
                done: (0..chunks).map(|_| AtomicBool::new(false)).collect(),
                out: (0..chunks).map(|_| Mutex::default()).collect(),
                #[cfg(test)]
                delay: self.helper_delay,
            });
            self.pool
                .get_or_insert_with(|| Arc::new(Pool::new(p.threads - 1)))
                .post(Arc::clone(&sh));
            sh
        });
        // No helpers to share with: every chunk is this thread's, whatever `threads` says.
        #[cfg(not(feature = "parallel"))]
        let shared: Option<Arc<Shared>> = None;
        let span = |c: usize| (c * CHUNK, ((c + 1) * CHUNK).min(k));
        // Chunks this thread scored; the rest of those taken, a helper took.
        let mut mine = vec![false; chunks];
        let mut local = 0;
        let mut cut = false;
        loop {
            if mine.iter().any(|&m| m) && start.elapsed() >= p.budget {
                cut = true;
                break;
            }
            let c = match &shared {
                Some(sh) => sh.next.fetch_add(1, Ordering::Relaxed),
                None => {
                    local += 1;
                    local - 1
                }
            };
            if c >= chunks {
                break;
            }
            let (i0, i1) = span(c);
            job.score(
                i0,
                &mut self.controls[i0 * h..i1 * h],
                &mut self.costs[i0..i1],
                &mut self.lanes,
            );
            mine[c] = true;
        }
        let taken = match &shared {
            Some(sh) => sh.next.swap(usize::MAX / 2, Ordering::Relaxed).min(chunks),
            None => local.min(chunks),
        };
        // The longest run of scored chunks from the first: a helper's finished ones copied in,
        // an unfinished one scored here (never waited on), a cut solve ending at the first gap.
        let mut scored = 0;
        for (c, &m) in mine.iter().enumerate() {
            let (i0, i1) = span(c);
            if !m {
                let theirs = shared
                    .as_ref()
                    .filter(|sh| sh.done[c].load(Ordering::Acquire));
                let copied = theirs.and_then(|sh| sh.out[c].lock().ok()).map(|out| {
                    self.controls[i0 * h..i1 * h].copy_from_slice(&out.0);
                    self.costs[i0..i1].copy_from_slice(&out.1);
                });
                if copied.is_none() {
                    if (cut || c >= taken) && scored > 0 {
                        break;
                    }
                    job.score(
                        i0,
                        &mut self.controls[i0 * h..i1 * h],
                        &mut self.costs[i0..i1],
                        &mut self.lanes,
                    );
                }
            }
            scored = i1;
        }
        let evaluated = scored;
        let costs = &self.costs[..evaluated];
        let (best_i, min_cost) =
            costs
                .iter()
                .copied()
                .enumerate()
                .fold(
                    (0, f64::INFINITY),
                    |b, (i, c)| if c < b.1 { (i, c) } else { b },
                );
        let free = costs.iter().filter(|c| c.is_finite()).count();
        if free == 0 {
            self.best.clear();
            self.shift(control_dt);
            return Solution {
                cmd: None,
                evaluated,
                free,
                min_cost,
            };
        }
        let mut norm = 0.0;
        let mut acc = vec![(0.0, 0.0); h];
        for i in 0..evaluated {
            let w = (-(self.costs[i] - min_cost) / p.lambda).exp();
            if w == 0.0 {
                continue;
            }
            norm += w;
            for (a, u) in acc.iter_mut().zip(&self.controls[i * h..(i + 1) * h]) {
                a.0 += w * u.v;
                a.1 += w * u.w;
            }
        }
        // Every sampled sequence is inside the box and the per-step ramp, both convex, so their
        // weighted mean is too.
        for (m, a) in self.mean.iter_mut().zip(&acc) {
            *m = DiffTwist {
                v: a.0 / norm,
                w: a.1 / norm,
            };
        }
        self.best.clear();
        let mut q = pose;
        for u in &self.controls[best_i * h..(best_i + 1) * h] {
            q = base.step(q, *u, p.dt_s);
            self.best.push(q);
        }
        let (dv, dw) = (lim.a_lin * control_dt, lim.a_ang * control_dt);
        let (m0, a) = (self.mean[0], p.cmd_filter);
        let cmd = DiffTwist {
            v: (current.v + (a * (m0.v - current.v)).clamp(-dv, dv)).clamp(-lim.v_max, lim.v_max),
            w: (current.w + (a * (m0.w - current.w)).clamp(-dw, dw)).clamp(-lim.w_max, lim.w_max),
        };
        self.shift(control_dt);
        Solution {
            cmd: Some(cmd),
            evaluated,
            free,
            min_cost,
        }
    }

    /// Move the mean `control_dt` on: linear interpolation between steps, the last one held.
    fn shift(&mut self, control_dt: f64) {
        let h = self.mean.len();
        let by = control_dt / self.params.dt_s;
        let old = self.mean.clone();
        for (i, m) in self.mean.iter_mut().enumerate() {
            let x = i as f64 + by;
            let j = (x.floor() as usize).min(h - 1);
            let f = if j + 1 < h { x - j as f64 } else { 0.0 };
            let (a, b) = (old[j], old[(j + 1).min(h - 1)]);
            *m = DiffTwist {
                v: a.v + f.min(1.0) * (b.v - a.v),
                w: a.w + f.min(1.0) * (b.w - a.w),
            };
        }
    }
}

/// A solve's inputs, owned, for helper threads: a helper may still be scoring after the solve
/// returned, so it borrows nothing of the caller's. Never built without the `parallel` feature.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
struct Shared {
    solve: u64,
    p: MppiParams,
    lim: Limits,
    pose: Pose2,
    current: DiffTwist,
    mean: Vec<DiffTwist>,
    window: Vec<WindowPoint>,
    goal: Option<(f64, f64, f64)>,
    detour: Option<Grid<f32>>,
    warm: Vec<DiffTwist>,
    movers: Vec<Mover>,
    body: Option<BoxRules>,
    crop: Option<Grid<u8>>,
    /// The next chunk to take, the caller's and the helpers' alike.
    next: AtomicUsize,
    /// Per chunk: set once a helper's results are in `out`.
    done: Vec<AtomicBool>,
    out: Vec<Mutex<(Vec<DiffTwist>, Vec<f64>)>>,
    /// A helper's pause before each chunk it takes: the late-helper test.
    #[cfg(all(test, feature = "parallel"))]
    delay: Duration,
}

#[cfg(feature = "parallel")]
impl Shared {
    /// Score chunks until none is left, as a helper.
    fn help(&self, lanes: &mut Lanes) {
        let target = Target {
            window: &self.window,
            goal: self.goal,
            detour: self.detour.as_ref(),
            warm: &self.warm,
            movers: &self.movers,
            body: self.body.as_ref(),
        };
        let job = Job {
            solve: self.solve,
            p: &self.p,
            lim: &self.lim,
            pose: self.pose,
            current: self.current,
            mean: &self.mean,
            target: &target,
            crop: self.crop.as_ref(),
        };
        let (k, h) = (self.p.samples, self.p.steps);
        loop {
            let c = self.next.fetch_add(1, Ordering::Relaxed);
            if c >= self.done.len() {
                return;
            }
            let (i0, i1) = (c * CHUNK, ((c + 1) * CHUNK).min(k));
            #[cfg(test)]
            std::thread::sleep(self.delay);
            if let Ok(mut out) = self.out[c].lock() {
                let (ctl, cost) = &mut *out;
                ctl.resize((i1 - i0) * h, DiffTwist::ZERO);
                cost.resize(i1 - i0, 0.0);
                job.score(i0, ctl, cost, lanes);
            }
            self.done[c].store(true, Ordering::Release);
        }
    }
}

/// Helper threads for [`Mppi::solve`], parked between solves. The caller never waits on one: it
/// takes chunks off the same counter, and scores itself any a helper took and has not finished.
/// A woken thread can run milliseconds late on a loaded machine, so a wait would set the tail.
#[cfg(feature = "parallel")]
struct Pool {
    slot: Arc<(Mutex<PoolState>, Condvar)>,
}

#[cfg(feature = "parallel")]
#[derive(Default)]
struct PoolState {
    job: Option<Arc<Shared>>,
    /// Bumped with every job, so a helper takes each once.
    seq: u64,
    quit: bool,
}

#[cfg(feature = "parallel")]
impl Pool {
    fn new(helpers: usize) -> Self {
        let slot = Arc::new((Mutex::new(PoolState::default()), Condvar::new()));
        for _ in 0..helpers {
            let slot = Arc::clone(&slot);
            std::thread::Builder::new()
                .name("mppi-helper".into())
                .spawn(move || {
                    let (mut seen, mut lanes) = (0, Lanes::default());
                    loop {
                        let job = {
                            let (m, cv) = &*slot;
                            let Ok(mut st) = m.lock() else { return };
                            while !st.quit && st.seq == seen {
                                let Ok(g) = cv.wait(st) else { return };
                                st = g;
                            }
                            if st.quit {
                                return;
                            }
                            seen = st.seq;
                            st.job.clone()
                        };
                        if let Some(job) = job {
                            job.help(&mut lanes);
                        }
                    }
                })
                .expect("spawning an MPPI helper thread");
        }
        Self { slot }
    }

    fn post(&self, job: Arc<Shared>) {
        let (m, cv) = &*self.slot;
        if let Ok(mut st) = m.lock() {
            st.job = Some(job);
            st.seq += 1;
            cv.notify_all();
        }
    }
}

#[cfg(feature = "parallel")]
impl Drop for Pool {
    fn drop(&mut self) {
        let (m, cv) = &*self.slot;
        if let Ok(mut st) = m.lock() {
            st.quit = true;
            st.job = None;
        }
        cv.notify_all();
    }
}

#[cfg(feature = "parallel")]
impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Pool")
    }
}

/// What sample `i` is drawn around.
#[derive(Clone, Copy, Debug)]
enum Draw<'a> {
    /// This sequence itself: the mean, or the RPP warm start.
    Exact(&'a [DiffTwist]),
    /// Brake to rest.
    Brake,
    /// The mean plus noise.
    Around(&'a [DiffTwist]),
}

impl<'a> Draw<'a> {
    /// Sample 0 is the mean, 1 brakes to rest, 2 is RPP's sequence when `warm` has one, so a
    /// solve always weighs them; the rest are noise round the mean.
    fn of(i: usize, mean: &'a [DiffTwist], warm: &'a [DiffTwist]) -> Self {
        match i {
            0 => Self::Exact(mean),
            1 => Self::Brake,
            2 if warm.len() >= mean.len() => Self::Exact(warm),
            _ => Self::Around(mean),
        }
    }
}

/// Sample `i` of solve `solve`'s stream: a pure function of the seed, the solve and the sample.
fn stream(p: &MppiParams, solve: u64, i: usize) -> XorShift {
    XorShift::new(p.seed ^ splitmix64(solve) ^ (i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03))
}

/// `want`, inside the speed limits and one `dt_s` ramp (`d`: m/s and rad/s) from `prev`.
fn ramp(prev: DiffTwist, want: DiffTwist, d: (f64, f64), lim: &Limits) -> DiffTwist {
    DiffTwist {
        v: (prev.v + (want.v - prev.v).clamp(-d.0, d.0)).clamp(-lim.v_max, lim.v_max),
        w: (prev.w + (want.w - prev.w).clamp(-d.1, d.1)).clamp(-lim.w_max, lim.w_max),
    }
}

/// Sample `i` of solve `solve` into `seq`, as `draw` says, inside the speed limits and one `dt_s`
/// ramp from the step before (the first from `current`).
fn sample(
    i: usize,
    solve: u64,
    p: &MppiParams,
    lim: &Limits,
    current: DiffTwist,
    draw: Draw,
    seq: &mut [DiffTwist],
) {
    let mut rng = stream(p, solve, i);
    let noise = noise_table();
    let d = (lim.a_lin * p.dt_s, lim.a_ang * p.dt_s);
    let mut prev = current;
    for (t, u) in seq.iter_mut().enumerate() {
        let want = match draw {
            Draw::Exact(s) => s[t],
            Draw::Brake => DiffTwist::ZERO,
            Draw::Around(mean) => {
                let (nv, nw) = rng.table2(noise);
                DiffTwist {
                    v: mean[t].v + p.sigma_v * nv,
                    w: mean[t].w + p.sigma_w * nw,
                }
            }
        };
        *u = ramp(prev, want, d, lim);
        prev = *u;
    }
}

/// Rollouts scored side by side: [`Lanes`] steps this many at once.
const LANES: usize = 8;

/// What one solve's rollouts share, for scoring them a chunk at a time.
struct Job<'a> {
    solve: u64,
    p: &'a MppiParams,
    lim: &'a Limits,
    pose: Pose2,
    current: DiffTwist,
    mean: &'a [DiffTwist],
    target: &'a Target<'a>,
    crop: Option<&'a Grid<u8>>,
}

impl Job<'_> {
    /// Samples `i0..` into `controls` (`steps` each) and their costs into `costs`, [`LANES`] at
    /// a time: each sample's draw and cost are its own, whatever it shares a batch with.
    fn score(&self, i0: usize, controls: &mut [DiffTwist], costs: &mut [f64], lanes: &mut Lanes) {
        let h = self.p.steps;
        for (b, (ctl, cost)) in controls
            .chunks_mut(LANES * h)
            .zip(costs.chunks_mut(LANES))
            .enumerate()
        {
            let first = i0 + b * LANES;
            self.sample_lanes(first, ctl);
            let n = cost.len();
            lanes.propagate(
                self.pose,
                |l, t| ctl[l.min(n - 1) * h + t],
                h,
                self.p.dt_s,
                self.crop,
            );
            for (l, c) in cost.iter_mut().enumerate() {
                *c = lanes.cost(l, &ctl[l * h..(l + 1) * h], self);
            }
        }
    }

    /// Samples `first..` into `ctl`, `steps` each. The noise draws of a batch interleave: one
    /// stream's xorshift and ramp are a serial chain a step long, eight of them are not.
    fn sample_lanes(&self, first: usize, ctl: &mut [DiffTwist]) {
        let (p, h) = (self.p, self.p.steps);
        let n = ctl.len() / h;
        if first < 3 {
            for (l, seq) in ctl.chunks_mut(h).enumerate() {
                let draw = Draw::of(first + l, self.mean, self.target.warm);
                sample(first + l, self.solve, p, self.lim, self.current, draw, seq);
            }
            return;
        }
        let noise = noise_table();
        let d = (self.lim.a_lin * p.dt_s, self.lim.a_ang * p.dt_s);
        let mut rng: [XorShift; LANES] = std::array::from_fn(|l| stream(p, self.solve, first + l));
        let mut prev = [self.current; LANES];
        for (t, m) in self.mean.iter().enumerate() {
            for l in 0..n {
                let (nv, nw) = rng[l].table2(noise);
                let want = DiffTwist {
                    v: m.v + p.sigma_v * nv,
                    w: m.w + p.sigma_w * nw,
                };
                prev[l] = ramp(prev[l], want, d, self.lim);
                ctl[l * h + t] = prev[l];
            }
        }
    }
}

/// The states of [`LANES`] rollouts after each step, by step then lane: the diff drive's exact
/// arc runs on all lanes at once, as no serial chain through one rollout's steps can.
#[derive(Clone, Debug, Default)]
struct Lanes {
    x: Vec<[f64; LANES]>,
    y: Vec<[f64; LANES]>,
    th: Vec<[f64; LANES]>,
    /// The heading's sine and cosine, as carried.
    sn: Vec<[f64; LANES]>,
    cs: Vec<[f64; LANES]>,
    /// The state's index into the crop, `u32::MAX` off it (or with none).
    cell: Vec<[u32; LANES]>,
}

impl Lanes {
    /// Roll every lane `l` from `pose` over its `h` controls `u(l, t)`: [`DiffDriveBase::step`]'s
    /// arc, with the heading's sine and cosine carried and turned by each step's small angle (4
    /// trig calls a state were a third of the open-floor rollout).
    ///
    /// [`DiffDriveBase::step`]: crate::follow::DiffDriveBase
    fn propagate(
        &mut self,
        pose: Pose2,
        u: impl Fn(usize, usize) -> DiffTwist,
        h: usize,
        dt: f64,
        crop: Option<&Grid<u8>>,
    ) {
        for v in [
            &mut self.x,
            &mut self.y,
            &mut self.th,
            &mut self.sn,
            &mut self.cs,
        ] {
            v.resize(h, [0.0; LANES]);
        }
        self.cell.resize(h, [u32::MAX; LANES]);
        let (s0, c0) = pose.theta_rad.sin_cos();
        let (mut sn, mut cs) = ([s0; LANES], [c0; LANES]);
        let (mut x, mut y, mut th) = (
            [pose.x_m; LANES],
            [pose.y_m; LANES],
            [pose.theta_rad; LANES],
        );
        for t in 0..h {
            let (mut v, mut dth) = ([0.0; LANES], [0.0; LANES]);
            let mut w = [0.0; LANES];
            for l in 0..LANES {
                let c = u(l, t);
                (v[l], w[l], dth[l]) = (c.v, c.w, c.w * dt);
            }
            let (mut sd, mut cd) = ([0.0; LANES], [0.0; LANES]);
            for l in 0..LANES {
                (sd[l], cd[l]) = series_sin_cos(dth[l]);
            }
            for l in 0..LANES {
                if dth[l].abs() >= SERIES_MAX_RAD {
                    (sd[l], cd[l]) = dth[l].sin_cos();
                }
            }
            let mut a = [0.0; LANES];
            for l in 0..LANES {
                let (s2, c2) = (sn[l] * cd[l] + cs[l] * sd[l], cs[l] * cd[l] - sn[l] * sd[l]);
                let r = v[l] / w[l];
                let straight = w[l].abs() < 1e-9;
                x[l] = if straight {
                    x[l] + v[l] * dt * cs[l]
                } else {
                    x[l] + r * (s2 - sn[l])
                };
                y[l] = if straight {
                    y[l] + v[l] * dt * sn[l]
                } else {
                    y[l] - r * (c2 - cs[l])
                };
                (sn[l], cs[l]) = (s2, c2);
                a[l] = th[l] + dth[l];
                th[l] = wrap_under_turn(a[l]);
            }
            for l in 0..LANES {
                if a[l].abs() >= std::f64::consts::TAU {
                    th[l] = wrap(a[l]);
                }
            }
            (self.x[t], self.y[t], self.th[t]) = (x, y, th);
            (self.sn[t], self.cs[t]) = (sn, cs);
            match crop {
                // `Grid::cell_of`, branch-free across the lanes, by the reciprocal: it can differ
                // from the quotient only within an ulp of a cell's edge.
                Some(g) => {
                    let (w, hh, inv) = (g.width as f64, g.height as f64, 1.0 / g.res);
                    for l in 0..LANES {
                        let fx = ((x[l] - g.origin_x) * inv).floor();
                        let fy = ((y[l] - g.origin_y) * inv).floor();
                        let on = fx >= 0.0 && fy >= 0.0 && fx < w && fy < hh;
                        let i = (fy * w + fx) as u32;
                        self.cell[t][l] = if on { i } else { u32::MAX };
                    }
                }
                None => self.cell[t] = [u32::MAX; LANES],
            }
        }
    }

    /// Lane `l`'s cost in `job`, its controls `seq`, its states rolled from `job.pose`: infinite
    /// when a state lands on an inscribed or lethal cell, or closes on a mover inside its disc at
    /// that step's predicted centre. Off the crop is free, as the guard reads it: what the crop
    /// cannot see is not an obstacle it knows of.
    fn cost(&self, l: usize, seq: &[DiffTwist], job: &Job) -> f64 {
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

/// The nearest window point to `(x, y)`: its index and squared distance.
/// The nearest window point to `(x, y)` and its squared distance, by a walk from `from`, the previous state's: a rollout moves a few centimetres a
/// step along a window resampled every 5 cm, so its nearest point moves a few indices, not the
/// whole window (the scan was most of a solve). A path doubling back inside the
/// window can stop the walk at a local nearest; the window is the path ahead, so that is rare.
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

/// [`wrap`] for an angle under a turn away, its every rollout use: `a % TAU` is `a` itself
/// there, so the `fmod` (most of `wrap`'s cost) is skipped and the result is the same bits.
fn wrap_near(a: f64) -> f64 {
    if a.abs() >= std::f64::consts::TAU {
        return wrap(a);
    }
    wrap_under_turn(a)
}

/// [`wrap_near`] for `|a|` under a turn, branch-free.
fn wrap_under_turn(a: f64) -> f64 {
    use std::f64::consts::{PI, TAU};
    if a > PI {
        a - TAU
    } else if a <= -PI {
        a + TAU
    } else {
        a
    }
}

/// Up to here a step's turn takes [`series_sin_cos`] (error under 1e-11), past it libm's.
const SERIES_MAX_RAD: f64 = 0.2;

/// `sin` and `cos` of `a`, by their series where `|a|` is a step's turn (under
/// [`SERIES_MAX_RAD`]), else exactly.
#[cfg(test)]
fn small_sin_cos(a: f64) -> (f64, f64) {
    if a.abs() >= SERIES_MAX_RAD {
        return a.sin_cos();
    }
    series_sin_cos(a)
}

/// The series for `sin` and `cos`, good to 1e-11 under [`SERIES_MAX_RAD`]. By reciprocals: the
/// seven divisions were most of a step's arc.
fn series_sin_cos(a: f64) -> (f64, f64) {
    let a2 = a * a;
    (
        a * (1.0 - a2 * (1.0 / 6.0) * (1.0 - a2 * (1.0 / 20.0) * (1.0 - a2 * (1.0 / 42.0)))),
        1.0 - a2
            * 0.5
            * (1.0 - a2 * (1.0 / 12.0) * (1.0 - a2 * (1.0 / 30.0) * (1.0 - a2 * (1.0 / 56.0)))),
    )
}

/// One rollout's cost, alone: [`Lanes::cost`].
#[cfg(test)]
fn rollout_cost(
    pose: Pose2,
    current: DiffTwist,
    seq: &[DiffTwist],
    target: &Target,
    crop: Option<&Grid<u8>>,
    p: &MppiParams,
) -> f64 {
    let mut lanes = Lanes::default();
    lanes.propagate(pose, |_, t| seq[t], seq.len(), p.dt_s, crop);
    let job = Job {
        solve: 0,
        p,
        lim: &Limits::default(),
        pose,
        current,
        mean: &[],
        target,
        crop,
    };
    lanes.cost(0, seq, &job)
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

/// MPPI on a path, with the RPP [`Follower`] for the projection, the turns in place (module doc)
/// and the fallback.
/// The same contract as the follower: [`Controller::new_path`] on a new path,
/// [`Controller::note_stopped`] when someone else stopped the base.
#[derive(Clone, Debug)]
pub struct MppiFollower {
    pub mppi: Mppi,
    rpp: Follower,
    prev: DiffTwist,
    /// Path ahead resampled every this...
    pub window_spacing_m: f64,
    /// ...out to this past what the horizon can reach at top speed.
    pub window_margin_m: f64,
    /// Scratch, `steps`: RPP's commands over the horizon, sample 2's sequence.
    warm: Vec<DiffTwist>,
    /// What the steps on the last crop share; a step on another crop builds it anew.
    prep: Option<CropPrep>,
    /// Crop preparations and detour fields a step built itself, none being ready.
    step_builds: u64,
    /// A path not yet driven on: its opening turn in place, if it needs one, is RPP's.
    opening: bool,
    /// RPP produced the last step's twist: only then is its turn target that twist's.
    rpp_drove: bool,
    /// RPP is making a turn in place mid-path ([`MppiFollower::hands_over`]) until its carrot is
    /// within `aligned_rad`.
    turning: bool,
}

/// What every step on one crop shares: built by [`Controller::prepare`] off the control tick, or
/// by the first step on the crop. The crop typically changes at 10 Hz, the control runs at 20.
#[derive(Clone, Debug)]
struct CropPrep {
    /// The crop and outline it was built for: a step on an equal one reads it.
    crop: Grid<u8>,
    footprint: Footprint,
    /// Per cell, within a box's half-width of an occupied cell; `None` for a circle.
    pass: Option<Vec<bool>>,
    cells: Option<Arc<BoxCells>>,
    /// The detour field and the rejoin point it routes to (`cost_to_go_through`).
    detour: Option<((f64, f64), Grid<f32>)>,
}

impl CropPrep {
    /// `slot`'s preparation for `crop` and `fp`, built there on a miss.
    fn ready<'s>(
        slot: &'s mut Option<CropPrep>,
        crop: &Grid<u8>,
        fp: Footprint,
        builds: &mut u64,
    ) -> &'s mut Self {
        if slot
            .as_ref()
            .is_none_or(|p| p.footprint != fp || p.crop != *crop)
        {
            let pass = match fp {
                Footprint::Circle { .. } => None,
                // A box passes an obstacle no nearer than its half-width.
                Footprint::Rect {
                    y_min_m, y_max_m, ..
                } => Some(crate::planner::near_occupied(crop, (-y_min_m).min(y_max_m))),
            };
            *slot = Some(CropPrep {
                crop: crop.clone(),
                footprint: fp,
                pass,
                cells: (!fp.is_circle()).then(|| Arc::new(BoxCells::new(&fp, crop))),
                detour: None,
            });
            *builds += 1;
        }
        slot.as_mut().expect("just filled")
    }

    /// Cells the detour field does not route through: inscribed, or inside the half-width.
    fn blocked(&self, i: usize) -> bool {
        self.crop.data[i] >= INSCRIBED || self.pass.as_ref().is_some_and(|m| m[i])
    }

    /// Where `window` rejoins after its first blocked stretch, with the field routing there
    /// (built on a miss); `None` when the window is clear.
    fn detour(&mut self, window: &[WindowPoint], builds: &mut u64) -> Option<&Grid<f32>> {
        let at = rejoin(window, &self.crop, &|i| self.blocked(i))?;
        if self.detour.as_ref().is_none_or(|(k, _)| *k != at) {
            let field = cost_to_go_through(&self.crop, at.0, at.1, &|i| self.blocked(i));
            self.detour = Some((at, field));
            *builds += 1;
        }
        self.detour.as_ref().map(|(_, f)| f)
    }
}

impl MppiFollower {
    pub fn new(params: MppiParams, follow: FollowParams) -> Self {
        Self {
            mppi: Mppi::new(params),
            rpp: Follower::new(follow),
            prev: DiffTwist::ZERO,
            window_spacing_m: 0.05,
            window_margin_m: 1.0,
            warm: Vec::new(),
            prep: None,
            step_builds: 0,
            opening: true,
            rpp_drove: false,
            turning: false,
        }
    }

    /// Whether a turn in place at `pose` is RPP's: the carrot swung past `rotate_to_heading_rad`,
    /// where RPP turns in place, with the corner circle blocked, where the guard admits only a
    /// turn that says where it stops (`guard_aimed`) and the planner judged it on its arc
    /// (`plan_turning`), or within `goal_yaw_radius_m` of the path's end; never on a `window` the
    /// crop blocks, where MPPI detours off the path and the carrot is no guide, nor where the
    /// guard would refuse the turn's own arc. On open floor MPPI arcs on through the turn. Then
    /// until the carrot is within `aligned_rad`, as RPP's `Phase::Align`.
    fn hands_over(&mut self, input: &ControlInput, window: &[WindowPoint]) -> bool {
        let ControlInput {
            pose, path, crop, ..
        } = *input;
        self.rpp.set_prev(self.prev);
        let p = self.rpp.params;
        if self.turning {
            self.turning = self.rpp.carrot_bearing(pose, path).abs() > p.aligned_rad;
            return self.turning;
        }
        let blocked =
            crop.is_some_and(|c| input.footprint.turn_hit(c, pose.x_m, pose.y_m).is_some());
        // Past a goal on a bent arrival MPPI's goal-heading term holds it 0.07 m off, creeping
        // under 0.02 m/s and never within `xy_tol_m`.
        let r = self.mppi.params.weights.goal_yaw_radius_m;
        let near_end = path
            .last()
            .is_some_and(|e| (e.0 - pose.x_m).hypot(e.1 - pose.y_m) < r);
        if !blocked && !near_end {
            return false;
        }
        let a = self.rpp.carrot_bearing(pose, path);
        if a.abs() <= p.rotate_to_heading_rad {
            return false;
        }
        // Handed over at a box on the path, RPP would turn back to it and MPPI swerve off again,
        // and the base would make no progress.
        if let Some(c) = crop {
            let prep = CropPrep::ready(&mut self.prep, c, input.footprint, &mut self.step_builds);
            if rejoin(window, &prep.crop, &|i| prep.blocked(i)).is_some() {
                return false;
            }
        }
        // A turn the guard would refuse is not handed over: near the goal the carrot is the goal
        // point, a turn nobody planned, and RPP would sit on it with a wall behind. MPPI's own
        // arcs may still get there.
        self.turning = !blocked || crop.is_none_or(|c| turn_clear(&input.footprint, c, pose, a, a));
        self.turning
    }

    /// Whether the last step was a turn in place `MppiFollower::hands_over` handed to RPP (not
    /// the opening, the final turn or a fallback).
    pub fn handed_over(&self) -> bool {
        self.turning
    }

    /// Crop preparations and detour fields a step built itself because no
    /// [`Controller::prepare`] had: each one a solve that paid for it.
    pub fn step_builds(&self) -> u64 {
        self.step_builds
    }

    /// The path ahead of `pose`, resampled out to the horizon's reach, and whether it ends there.
    fn window(
        &mut self,
        lim: &Limits,
        pose: Pose2,
        path: &[(f64, f64)],
    ) -> (Vec<WindowPoint>, bool) {
        let (seg, t) = self.rpp.track(pose, path);
        let reach = lim.v_max * self.mppi.params.dt_s * self.mppi.params.steps as f64;
        path_window(
            path,
            seg,
            t,
            reach + self.window_margin_m,
            self.window_spacing_m,
        )
    }

    /// Roll a copy of the RPP follower over the horizon from `pose` into `self.warm`.
    fn roll_rpp(&mut self, base: &impl Base, input: &ControlInput) {
        let p = self.mppi.params;
        self.warm.clear();
        if !p.warm_rpp || p.samples < 3 {
            return;
        }
        let lim = base.limits();
        let mut rpp = self.rpp.clone();
        rpp.set_prev(self.prev);
        let mut q = input.pose;
        for _ in 0..p.steps {
            let cost = input.crop.and_then(|c| c.at_xy(q.x_m, q.y_m)).unwrap_or(0);
            let u = rpp.step(q, input.path, input.goal_yaw, cost, &lim, p.dt_s);
            self.warm.push(u);
            q = base.step(q, u, p.dt_s);
        }
    }
}

impl Controller for MppiFollower {
    fn new_path(&mut self) {
        self.rpp.reset();
        self.opening = true;
        self.rpp_drove = false;
        self.turning = false;
    }

    /// The crop's shared state and the detour field for where the path ahead of `input.pose`
    /// rejoins: a step from there on this crop builds neither.
    fn prepare<B: Base>(&mut self, base: &B, input: &ControlInput) {
        let Some(crop) = input.crop else { return };
        // A copy: the projection is the step's to advance.
        let rpp = self.rpp.clone();
        let (window, _) = self.window(&base.limits(), input.pose, input.path);
        self.rpp = rpp;
        CropPrep::ready(&mut self.prep, crop, input.footprint, &mut 0).detour(&window, &mut 0);
    }

    fn note_stopped(&mut self) {
        self.prev = DiffTwist::ZERO;
        self.rpp.note_stopped();
        self.mppi.reset();
        // A handed turn the guard stopped is judged afresh from here: kept on the bearing alone,
        // a refused turn would be retried forever with MPPI never getting another go.
        self.turning = false;
    }

    fn done(&self) -> bool {
        self.rpp.done()
    }

    fn remaining(&self, pose: Pose2, path: &[(f64, f64)]) -> Vec<(f64, f64)> {
        self.rpp.remaining(pose, path)
    }

    /// RPP's target when RPP drove the step (a turn in place it was handed, a fallback); a
    /// rollout's twist has none.
    fn turning_to(&self) -> Option<f64> {
        self.rpp_drove.then(|| self.rpp.turning_to()).flatten()
    }

    /// One control step of `input.dt` seconds.
    fn step<B: Base>(&mut self, base: &B, input: &ControlInput) -> ControlStep {
        let ControlInput {
            pose,
            path,
            goal_yaw,
            crop,
            movers,
            dt,
            footprint,
        } = *input;
        let lim = base.limits();
        let cost_here = crop.and_then(|c| c.at_xy(pose.x_m, pose.y_m)).unwrap_or(0);
        // RPP drives: a turn in place it was handed, or no rollout was free (then `fell_back`,
        // and `solved` the solve's counts).
        let rpp = |me: &mut Self, solved: ControlStep| {
            me.rpp.set_prev(me.prev);
            let cmd = me.rpp.step(pose, path, goal_yaw, cost_here, &lim, dt);
            me.prev = cmd;
            me.rpp_drove = true;
            ControlStep { cmd, ..solved }
        };
        self.rpp_drove = false;
        let Some(&goal) = path.last() else {
            return rpp(self, ControlStep::default());
        };
        let near_goal = (goal.0 - pose.x_m).hypot(goal.1 - pose.y_m) < self.rpp.params.xy_tol_m;
        if path.len() < 2 || near_goal || matches!(self.rpp.phase(), Phase::FinalTurn | Phase::Done)
        {
            // The final turn in place onto the goal's heading, and the end, are RPP's.
            return rpp(self, ControlStep::default());
        }
        if self.opening {
            self.rpp.set_prev(self.prev);
            if self.rpp.would_align(pose, path) {
                // A path that opens with a turn in place: RPP's, where the planner checked it
                // (`plan_turning`), as Nav2's rotation shim hands it over. Driven on, MPPI would
                // carry its speed on towards an obstacle just ahead and wedge there, every arc and
                // the turn refused.
                self.mppi.reset();
                return rpp(self, ControlStep::default());
            }
            self.opening = false;
        }
        let (window, ends) = self.window(&lim, pose, path);
        if self.hands_over(input, &window) {
            // As the opening's. MPPI's own spin carries no target, so the guard would hold it on
            // the circle; RPP's turn is judged on its arc.
            self.mppi.reset();
            return rpp(self, ControlStep::default());
        }
        self.roll_rpp(base, input);
        let builds = &mut self.step_builds;
        let prep = crop.map(|c| CropPrep::ready(&mut self.prep, c, footprint, builds));
        // A box passes an obstacle no nearer than its half-width: the detour field routes round
        // those cells, or it leads every rollout where the box cannot follow and MPPI parks
        // short of the obstacle. A base inside the
        // half-width mask (pressed, or sliding along a wall) has no route out in that field: every
        // rollout would score no progress and MPPI would park. The path terms guide it there
        // instead.
        let (detour, cells) = match prep {
            Some(p) => {
                let cells = p.cells.clone();
                let field = p.detour(&window, builds);
                (
                    field.filter(|f| f.at_xy(pose.x_m, pose.y_m).is_some_and(f32::is_finite)),
                    cells,
                )
            }
            None => (None, None),
        };
        let body = cells
            .zip(crop)
            .map(|(cells, c)| BoxRules::on(cells, footprint, c, pose));
        let target = Target {
            window: &window,
            goal: ends.then_some((goal.0, goal.1, goal_yaw)),
            detour,
            warm: &self.warm,
            movers,
            body: body.as_ref(),
        };
        let sol = self.mppi.solve(base, pose, self.prev, &target, crop, dt);
        let counts = ControlStep {
            cmd: DiffTwist::ZERO,
            fell_back: sol.cmd.is_none(),
            evaluated: sol.evaluated as u32,
            samples: self.mppi.params.samples as u32,
            free: sol.free as u32,
        };
        match sol.cmd {
            Some(cmd) => {
                self.prev = cmd;
                ControlStep { cmd, ..counts }
            }
            None => rpp(self, counts),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::costmap::{Circle, CostParams, costmap};
    use crate::follow::DiffDriveBase;
    use crate::guard::{GuardParams, Verdict, guard};
    use crate::test_support::base;

    const DT: f64 = 0.05;

    /// The defaults with no budget, so a solve scores every sample whatever the machine's load.
    fn exact() -> MppiParams {
        MppiParams {
            budget: Duration::MAX,
            ..MppiParams::default()
        }
    }

    /// A 10 x 10 m seen-free crop at 0.05 m around the origin, with seen-occupied boxes
    /// `(x0, y0, x1, y1)`, inflated at the sim's 0.42 m footprint.
    fn crop_with(boxes: &[(f64, f64, f64, f64)]) -> Grid<u8> {
        let mut g = Grid::new(-5.0, -5.0, 0.05, 200, 200, -10i8);
        for &(x0, y0, x1, y1) in boxes {
            for iy in 0..200 {
                for ix in 0..200 {
                    let (x, y) = g.center(ix, iy);
                    if (x0..=x1).contains(&x) && (y0..=y1).contains(&y) {
                        g.data[iy * 200 + ix] = 54;
                    }
                }
            }
        }
        costmap(&g, &CostParams::default())
    }

    struct Run {
        end: Pose2,
        t: f64,
        done: bool,
        /// What MPPI asked for, before the guard.
        asked: Vec<DiffTwist>,
        /// What the guard let through.
        cmds: Vec<DiffTwist>,
        poses: Vec<Pose2>,
        fallbacks: usize,
        guard_stops: usize,
        /// Every state of every lowest-cost rollout, over the run.
        best_states: Vec<Pose2>,
        /// Rollouts scored, on the steps MPPI solved.
        evaluated: Vec<u32>,
    }

    /// MPPI in a kinematic loop at 20 Hz, the guard on every command as a control loop runs it.
    fn drive(path: &[(f64, f64)], goal_yaw: f64, crop: Option<&Grid<u8>>, p: MppiParams) -> Run {
        let b = base();
        let mut f = MppiFollower::new(p, FollowParams::default());
        let mut run = Run {
            end: Pose2::default(),
            t: 0.0,
            done: false,
            asked: Vec::new(),
            cmds: Vec::new(),
            poses: Vec::new(),
            fallbacks: 0,
            guard_stops: 0,
            best_states: Vec::new(),
            evaluated: Vec::new(),
        };
        let mut pose = Pose2::default();
        while !f.done() && run.t < 60.0 {
            let input = ControlInput {
                pose,
                path,
                goal_yaw,
                crop,
                movers: &[],
                dt: DT,
                footprint: Default::default(),
            };
            let s = f.step(&b, &input);
            run.fallbacks += usize::from(s.fell_back);
            if s.samples > 0 {
                run.evaluated.push(s.evaluated);
            }
            run.best_states.extend_from_slice(f.mppi.best_rollout());
            run.asked.push(s.cmd);
            let mut cmd = s.cmd;
            if let Some(c) = crop {
                let (out, v) = guard(cmd, pose, Some(c), 0, &[], &b, &GuardParams::default());
                if matches!(v, Verdict::Stopped(_)) {
                    run.guard_stops += 1;
                    f.note_stopped();
                }
                cmd = out;
            }
            run.cmds.push(cmd);
            pose = b.step(pose, cmd, DT);
            run.poses.push(pose);
            run.t += DT;
        }
        run.end = pose;
        run.done = f.done();
        run
    }

    fn ramp_respected(cmds: &[DiffTwist]) {
        let l = Limits::default();
        let mut prev = DiffTwist::ZERO;
        for (k, c) in cmds.iter().enumerate() {
            assert!(
                (c.v - prev.v).abs() <= l.a_lin * DT + 1e-9
                    && (c.w - prev.w).abs() <= l.a_ang * DT + 1e-9,
                "step {k}: {prev:?} -> {c:?}"
            );
            assert!(c.v.abs() <= l.v_max + 1e-12 && c.w.abs() <= l.w_max + 1e-12);
            prev = *c;
        }
    }

    #[test]
    fn a_straight_path_is_driven_to_its_end_and_heading() {
        let path = [(0.0, 0.0), (3.0, 0.0)];
        let r = drive(&path, std::f64::consts::FRAC_PI_2, None, exact());
        assert!(r.done, "not done after {} s at {:?}", r.t, r.end);
        assert!((r.end.x_m - 3.0).hypot(r.end.y_m) < 0.08, "{:?}", r.end);
        assert!(wrap(r.end.theta_rad - std::f64::consts::FRAC_PI_2).abs() < 5f64.to_radians());
        // 3 m at 0.3 m/s is 10 s; RPP's own loop takes under 20 s.
        assert!(r.t < 20.0, "{} s", r.t);
        let off = r.poses.iter().map(|p| p.y_m.abs()).fold(0.0, f64::max);
        assert!(off < 0.05, "strayed {off} m off a straight line");
        assert_eq!(r.fallbacks, 0);
        ramp_respected(&r.asked);
    }

    #[test]
    fn an_l_shaped_path_is_driven_round_its_corner() {
        let path = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)];
        let r = drive(&path, std::f64::consts::FRAC_PI_2, None, exact());
        assert!(r.done, "not done after {} s at {:?}", r.t, r.end);
        assert!(
            (r.end.x_m - 2.0).hypot(r.end.y_m - 2.0) < 0.08,
            "{:?}",
            r.end
        );
        assert!(r.t < 25.0, "{} s", r.t);
        // MPPI rounds the corner on an arc where RPP turns in place: 0.29 m inside it against
        // RPP's 0.08 (path weight 15 still 0.26). Ignoring the path cuts 0.71.
        let l_off = |p: Pose2| {
            let a = if p.x_m <= 2.0 {
                p.y_m.abs()
            } else {
                f64::INFINITY
            };
            let b = if p.y_m >= 0.0 {
                (p.x_m - 2.0).abs()
            } else {
                f64::INFINITY
            };
            a.min(b).min((p.x_m - 2.0).hypot(p.y_m))
        };
        let off = r.poses.iter().map(|p| l_off(*p)).fold(0.0, f64::max);
        assert!(off < 0.35, "strayed {off} m off the L");
        ramp_respected(&r.asked);
    }

    /// A 0.4 x 0.6 m box on the straight path, 2 m out. RPP drives into the guard and stops for
    /// good; MPPI goes round with no rollout it chose touching the inscribed ring.
    #[test]
    fn an_obstacle_on_the_path_is_swerved_round_where_rpp_stops() {
        let path = [(0.0, 0.0), (4.0, 0.0)];
        let crop = crop_with(&[(2.0, -0.3, 2.4, 0.3)]);
        let r = drive(&path, 0.0, Some(&crop), exact());
        assert!(r.done, "not done after {} s at {:?}", r.t, r.end);
        assert!((r.end.x_m - 4.0).hypot(r.end.y_m) < 0.08, "{:?}", r.end);
        for q in r.best_states.iter().chain(&r.poses) {
            let c = crop.at_xy(q.x_m, q.y_m).unwrap();
            assert!(c < INSCRIBED, "{q:?} on cost {c}");
        }
        assert_eq!((r.fallbacks, r.guard_stops), (0, 0));
        // It kept moving: past the first second, never slower than a crawl until the goal.
        let past = r
            .poses
            .iter()
            .position(|p| p.x_m > 2.6)
            .expect("passed the box");
        let slowest = r.cmds[20..past]
            .iter()
            .map(|c| c.v)
            .fold(f64::MAX, f64::min);
        assert!(slowest > 0.1, "slowed to {slowest} m/s going round");
        ramp_respected(&r.asked);

        // RPP on the same path: the guard stops it short of the box and it never gets past.
        let b = base();
        let mut f = Follower::new(FollowParams::default());
        let mut pose = Pose2::default();
        let mut stops = 0;
        for _ in 0..600 {
            let cost_here = crop.at_xy(pose.x_m, pose.y_m).unwrap();
            let cmd = f.step(pose, &path, 0.0, cost_here, &b.limits, DT);
            let (out, v) = guard(cmd, pose, Some(&crop), 0, &[], &b, &GuardParams::default());
            if matches!(v, Verdict::Stopped(_)) {
                stops += 1;
                f.note_stopped();
            }
            pose = b.step(pose, out, DT);
        }
        assert!(stops > 100 && pose.x_m < 1.65, "{stops} stops, at {pose:?}");
    }

    /// Σ|Δv| and Σ|Δw| of what the guard let through.
    fn changes(cmds: &[DiffTwist]) -> (f64, f64) {
        let mut prev = DiffTwist::ZERO;
        cmds.iter().fold((0.0, 0.0), |(v, w), c| {
            let d = ((c.v - prev.v).abs(), (c.w - prev.w).abs());
            prev = *c;
            (v + d.0, w + d.1)
        })
    }

    /// The defaults' summed command changes, pinned per path. 0.6 is a ramp up and down.
    #[test]
    fn the_defaults_drive_the_straight_l_and_swerve_paths_smoothly() {
        let up = std::f64::consts::FRAC_PI_2;
        let crop = crop_with(&[(2.0, -0.3, 2.4, 0.3)]);
        for (path, yaw, crop, dv_max, dw_max) in [
            (&[(0.0, 0.0), (3.0, 0.0)][..], up, None, 0.63, 2.0),
            (
                &[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)][..],
                up,
                None,
                0.85,
                2.2,
            ),
            (&[(0.0, 0.0), (4.0, 0.0)][..], 0.0, Some(&crop), 1.40, 5.0),
        ] {
            let r = drive(path, yaw, crop, exact());
            assert!(r.done, "{path:?}: not done after {} s", r.t);
            let (dv, dw) = changes(&r.cmds);
            assert!(dv < dv_max && dw < dw_max, "{path:?}: {dv} m/s, {dw} rad/s");
            ramp_respected(&r.asked);
        }
        // Clear of the box by what it had unfiltered (0.414 m).
        let r = drive(&[(0.0, 0.0), (4.0, 0.0)], 0.0, Some(&crop), exact());
        let clear = r
            .poses
            .iter()
            .map(|q| {
                let dx = (2.0 - q.x_m).max(q.x_m - 2.4).max(0.0);
                let dy = (-0.3 - q.y_m).max(q.y_m - 0.3).max(0.0);
                dx.hypot(dy)
            })
            .fold(f64::MAX, f64::min);
        assert!(clear > 0.414, "{clear} m");
        assert!(
            MppiParams {
                cmd_filter: 0.0,
                ..exact()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn the_same_seed_gives_the_same_commands_and_another_does_not() {
        let path = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)];
        let crop = crop_with(&[(1.0, 0.5, 1.4, 1.0)]);
        let a = drive(&path, 0.0, Some(&crop), exact());
        let b = drive(&path, 0.0, Some(&crop), exact());
        assert_eq!(a.cmds, b.cmds);
        let c = drive(&path, 0.0, Some(&crop), MppiParams { seed: 7, ..exact() });
        assert_ne!(a.cmds, c.cmds);
    }

    #[test]
    fn a_one_step_horizon_and_a_single_sample_still_drive() {
        let path = [(0.0, 0.0), (1.0, 0.0)];
        for (samples, steps) in [(1, 1), (2, 1), (50, 1), (1, 20)] {
            let p = MppiParams {
                samples,
                steps,
                ..exact()
            };
            p.validate().unwrap();
            let r = drive(&path, 0.0, None, p);
            assert!(r.cmds.iter().all(|c| c.v.is_finite() && c.w.is_finite()));
            ramp_respected(&r.asked);
        }
        assert!(
            MppiParams {
                steps: 0,
                ..exact()
            }
            .validate()
            .is_err()
        );
    }

    /// From inside the inscribed ring every rollout's first state is still in it: no rollout is
    /// free, and the step says RPP drove.
    /// From inside the inscribed ring with the path behind: RPP's opening turn in place, no
    /// solve, then MPPI with no rollout free hands RPP the step and says so.
    #[test]
    fn a_path_behind_from_inside_the_ring_turns_first_then_falls_back() {
        let crop = crop_with(&[(0.35, -0.5, 0.6, 0.5)]);
        assert_eq!(crop.at_xy(0.0, 0.0), Some(INSCRIBED));
        let b = base();
        let mut f = MppiFollower::new(exact(), FollowParams::default());
        let path = [(0.0, 0.0), (-2.0, 0.0)];
        let mut pose = Pose2::default();
        for n in 0..400 {
            let s = f.step(
                &b,
                &ControlInput {
                    pose,
                    path: &path,
                    goal_yaw: 0.0,
                    crop: Some(&crop),
                    movers: &[],
                    dt: DT,
                    footprint: Default::default(),
                },
            );
            if s.samples > 0 {
                assert!(n > 0, "the opening turn was RPP's");
                assert!(s.fell_back, "{s:?}");
                assert_eq!((s.evaluated, s.samples, s.free), (500, 500, 0));
                return;
            }
            assert!(s.cmd.v == 0.0 && s.cmd.w != 0.0, "a turn in place: {s:?}");
            pose = b.step(pose, s.cmd, DT);
        }
        panic!("never aligned");
    }

    /// RPP's opening turn reports its target; once MPPI's own rollouts drive, a turn target
    /// RPP left behind is not theirs, and a new path starts with none.
    #[test]
    fn only_a_step_rpp_drove_reports_a_turn_target() {
        let crop = crop_with(&[]);
        let b = base();
        let mut f = MppiFollower::new(exact(), FollowParams::default());
        let path = [(0.0, 0.0), (0.0, 2.0)];
        let mut pose = Pose2::default();
        let (mut opening, mut solved) = (0, 0);
        for _ in 0..200 {
            let s = f.step(
                &b,
                &ControlInput {
                    pose,
                    path: &path,
                    goal_yaw: std::f64::consts::FRAC_PI_2,
                    crop: Some(&crop),
                    movers: &[],
                    dt: DT,
                    footprint: Default::default(),
                },
            );
            if s.samples == 0 {
                opening += 1;
                assert!(f.turning_to().is_some(), "RPP's opening turn: {s:?}");
            } else if !s.fell_back {
                solved += 1;
                assert_eq!(f.turning_to(), None, "a rollout's twist: {s:?}");
                if solved == 5 {
                    break;
                }
            }
            pose = b.step(pose, s.cmd, DT);
        }
        assert!(opening > 0 && solved == 5, "{opening} {solved}");
        f.new_path();
        assert_eq!(f.turning_to(), None);
    }

    #[test]
    fn with_no_free_rollout_rpp_drives_and_says_so() {
        let crop = crop_with(&[(0.35, -0.5, 0.6, 0.5)]);
        assert_eq!(crop.at_xy(0.0, 0.0), Some(INSCRIBED));
        let b = base();
        let mut f = MppiFollower::new(exact(), FollowParams::default());
        // Ahead: a path behind opens with RPP's turn in place, before any solve.
        let path = [(0.0, 0.0), (2.0, 0.0)];
        let input = ControlInput {
            pose: Pose2::default(),
            path: &path,
            goal_yaw: 0.0,
            crop: Some(&crop),
            movers: &[],
            dt: DT,
            footprint: Default::default(),
        };
        let s = f.step(&b, &input);
        assert!(s.fell_back, "{s:?}");
        assert_eq!((s.evaluated, s.samples, s.free), (500, 500, 0));
        assert!(f.mppi.best_rollout().is_empty());
        let free = crop_with(&[]);
        let s = f.step(
            &b,
            &ControlInput {
                crop: Some(&free),
                ..input
            },
        );
        assert!(!s.fell_back, "{s:?}");
        assert!(s.free > 0 && s.evaluated == 500, "{s:?}");
        assert_eq!(f.mppi.best_rollout().len(), exact().steps);
    }

    /// With two samples, the mean and the brake, a solve from rest never leaves it: both score
    /// the same and the mean stays zero. RPP's sequence as a third drives the path.
    #[test]
    fn three_samples_drive_the_straight_path_where_two_cannot() {
        let path = [(0.0, 0.0), (3.0, 0.0)];
        let two = drive(
            &path,
            0.0,
            None,
            MppiParams {
                samples: 2,
                ..exact()
            },
        );
        assert!(!two.done && two.end.x_m.abs() < 1e-9, "{:?}", two.end);
        let three = drive(
            &path,
            0.0,
            None,
            MppiParams {
                samples: 3,
                ..exact()
            },
        );
        assert!(
            three.done,
            "not done after {} s at {:?}",
            three.t, three.end
        );
        assert!(
            (three.end.x_m - 3.0).hypot(three.end.y_m) < 0.08,
            "{:?}",
            three.end
        );
        assert!(three.t < 20.0, "{} s", three.t);
        let off = three.poses.iter().map(|p| p.y_m.abs()).fold(0.0, f64::max);
        assert!(off < 0.05, "strayed {off} m off a straight line");
        ramp_respected(&three.asked);
    }

    #[test]
    fn a_zero_budget_scores_one_chunk_and_still_drives() {
        let path = [(0.0, 0.0), (3.0, 0.0)];
        let r = drive(
            &path,
            0.0,
            None,
            MppiParams {
                budget: Duration::ZERO,
                ..exact()
            },
        );
        assert!(!r.evaluated.is_empty());
        assert!(r.evaluated.iter().all(|&e| e == 32), "{:?}", r.evaluated);
        assert!(r.cmds.iter().all(|c| c.v.is_finite() && c.w.is_finite()));
        assert!(r.done, "not done after {} s at {:?}", r.t, r.end);
        ramp_respected(&r.asked);
        let few = drive(
            &path,
            0.0,
            None,
            MppiParams {
                samples: 20,
                budget: Duration::ZERO,
                ..exact()
            },
        );
        assert!(
            few.evaluated.iter().all(|&e| e == 20),
            "{:?}",
            few.evaluated
        );
        let all = drive(&path, 0.0, None, exact());
        assert!(
            all.evaluated.iter().all(|&e| e == 500),
            "{:?}",
            all.evaluated
        );
    }

    /// A person walks across the path at 0.3 m/s; MPPI must let them pass, not drive into where
    /// they will be. Their disc is 1 m: size/2 + keep-out, as a caller builds it.
    #[test]
    fn a_crossing_person_is_not_cut_off() {
        let b = base();
        let path = [(0.0, 0.0), (4.0, 0.0)];
        let crop = crop_with(&[]);
        let mut f = MppiFollower::new(exact(), FollowParams::default());
        let mover = |t: f64| Mover {
            x: 1.5,
            y: 1.5 - 0.3 * t,
            vx: 0.0,
            vy: -0.3,
            r: 1.0,
        };
        let mut pose = Pose2::default();
        let (mut t, mut closest, mut stops) = (0.0, f64::INFINITY, 0);
        while !f.done() && t < 40.0 {
            let m = mover(t);
            let input = ControlInput {
                pose,
                path: &path,
                goal_yaw: 0.0,
                crop: Some(&crop),
                movers: &[m],
                dt: DT,
                footprint: Default::default(),
            };
            let s = f.step(&b, &input);
            let keepout = [Circle {
                x: m.x,
                y: m.y,
                r: m.r,
            }];
            let (cmd, v) = guard(
                s.cmd,
                pose,
                Some(&crop),
                0,
                &keepout,
                &b,
                &GuardParams::default(),
            );
            if matches!(v, Verdict::Stopped(_)) {
                f.note_stopped();
                stops += 1;
            }
            pose = b.step(pose, cmd, DT);
            t += DT;
            let m = mover(t);
            closest = closest.min((pose.x_m - m.x).hypot(pose.y_m - m.y));
        }
        // With the movers predicted, the base keeps over 1 m from them with no guard stop. Held
        // still, they let it pass within 0.8 m; ignored, within 0.8 m and with guard stops.
        assert!(f.done(), "not done after {t} s at {pose:?}");
        assert!(
            closest >= 1.0 - 0.05,
            "came within {closest} m of the person"
        );
        assert_eq!(stops, 0, "the guard had to stop it");
    }

    /// A person walking at a resting base: standing still does not close on them, so the brake
    /// stays free and MPPI does not fall back to RPP driving forward into them.
    #[test]
    fn a_person_walking_at_a_resting_base_leaves_the_brake_free() {
        let crop = crop_with(&[]);
        let mut f = MppiFollower::new(exact(), FollowParams::default());
        let path = [(0.0, 0.0), (4.0, 0.0)];
        let person = [Mover {
            x: 1.2,
            y: 0.0,
            vx: -1.0,
            vy: 0.0,
            r: 1.0,
        }];
        let input = ControlInput {
            pose: Pose2::default(),
            path: &path,
            goal_yaw: 0.0,
            crop: Some(&crop),
            movers: &person,
            dt: DT,
            footprint: Default::default(),
        };
        let s = f.step(&base(), &input);
        assert!(!s.fell_back && s.free > 0, "{s:?}");
    }

    /// Every sample's noise is its own stream, keyed by (solve, sample): drawn in any order, or
    /// cut short by the budget, a sample is the same sequence.
    #[test]
    fn a_samples_stream_does_not_depend_on_evaluation_order() {
        let p = exact();
        let lim = Limits::default();
        let (k, h) = (40, p.steps);
        let mean = vec![DiffTwist { v: 0.1, w: 0.0 }; h];
        let current = DiffTwist { v: 0.1, w: 0.0 };
        let draw_all = |order: &mut dyn Iterator<Item = usize>| {
            let mut out = vec![DiffTwist::ZERO; k * h];
            for i in order {
                let seq = &mut out[i * h..(i + 1) * h];
                sample(i, 3, &p, &lim, current, Draw::of(i, &mean, &[]), seq);
            }
            out
        };
        let forward = draw_all(&mut (0..k));
        let backward = draw_all(&mut (0..k).rev());
        assert_eq!(forward, backward);
        // Distinct streams: no two noisy samples alike.
        for i in 2..k {
            for j in i + 1..k {
                assert_ne!(
                    forward[i * h..(i + 1) * h],
                    forward[j * h..(j + 1) * h],
                    "{i} {j}"
                );
            }
        }
    }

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

    /// MPPI round the box on the path at `threads`, a helper pausing `delay` before each chunk:
    /// every command, and the longest solve.
    #[cfg(feature = "parallel")]
    fn drive_threads(threads: usize, delay: Duration) -> (Vec<DiffTwist>, Duration) {
        let b = base();
        let crop = crop_with(&[(1.0, -0.2, 1.3, 0.2)]);
        let path = [(0.0, 0.0), (3.0, 0.0)];
        let mut f = MppiFollower::new(MppiParams { threads, ..exact() }, FollowParams::default());
        f.mppi.helper_delay = delay;
        let (mut pose, mut cmds, mut longest) = (Pose2::default(), Vec::new(), Duration::ZERO);
        for _ in 0..60 {
            let input = ControlInput {
                pose,
                path: &path,
                goal_yaw: 0.0,
                crop: Some(&crop),
                movers: &[],
                dt: DT,
                footprint: crate::footprint::REFERENCE_BOX,
            };
            let t = Instant::now();
            let s = f.step(&b, &input);
            longest = longest.max(t.elapsed());
            cmds.push(s.cmd);
            pose = b.step(pose, s.cmd, DT);
        }
        (cmds, longest)
    }

    /// Helpers change no command: a sample's draw and cost are its own whoever scores it. A
    /// helper that stalls holds nothing up: the caller scores what it took and did not finish.
    #[cfg(feature = "parallel")]
    #[test]
    fn helper_threads_change_no_command_and_a_stalled_one_is_not_waited_on() {
        let (one, _) = drive_threads(1, Duration::ZERO);
        assert!(one.iter().any(|c| c.v > 0.05), "it drives");
        assert_eq!(drive_threads(3, Duration::ZERO).0, one);
        let (late, longest) = drive_threads(2, Duration::from_millis(200));
        assert_eq!(late, one);
        assert!(longest < Duration::from_millis(100), "{longest:?}");
    }

    /// Cut by the budget with a helper, a solve still scores a whole first run of chunks.
    #[test]
    fn a_cut_solve_with_helpers_scores_whole_chunks_from_the_first() {
        let path = [(0.0, 0.0), (3.0, 0.0)];
        let r = drive(
            &path,
            0.0,
            None,
            MppiParams {
                budget: Duration::ZERO,
                threads: 2,
                ..exact()
            },
        );
        assert!(r.done, "not done after {} s at {:?}", r.t, r.end);
        assert!(
            r.evaluated
                .iter()
                .all(|&e| e >= 32 && e % 32 == 0 || e == 500),
            "{:?}",
            r.evaluated
        );
    }

    /// A step on a prepared crop builds nothing, the detour field included; unprepared, the step
    /// builds each crop and its field once (the rejoin is a cell, so moving on keeps it), and the
    /// commands are the same either way.
    #[test]
    fn a_step_on_a_prepared_crop_builds_nothing() {
        let b = base();
        let crop = crop_with(&[(1.0, -0.2, 1.3, 0.2)]);
        let other = crop_with(&[(1.0, -0.2, 1.35, 0.2)]);
        let path = [(0.0, 0.0), (3.0, 0.0)];
        let run = |prepare: bool| {
            let mut f = MppiFollower::new(exact(), FollowParams::default());
            let (mut pose, mut cmds) = (Pose2::default(), Vec::new());
            for n in 0..40 {
                let input = ControlInput {
                    pose,
                    path: &path,
                    goal_yaw: 0.0,
                    crop: Some(if n < 20 { &crop } else { &other }),
                    movers: &[],
                    dt: DT,
                    footprint: crate::footprint::REFERENCE_BOX,
                };
                if prepare {
                    f.prepare(&b, &input);
                }
                let s = f.step(&b, &input);
                cmds.push(s.cmd);
                pose = b.step(pose, s.cmd, DT);
            }
            assert!(
                f.prep.as_ref().is_some_and(|p| p.detour.is_some()),
                "a detour"
            );
            (cmds, f.step_builds())
        };
        let (prepared, none) = run(true);
        assert_eq!(none, 0);
        let (built, builds) = run(false);
        assert_eq!(builds, 4, "two crops, each with one field");
        assert_eq!(prepared, built);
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

    /// A 0.75 m corridor (wall cell centres 0.375 m either side of y = 0) from x 0.5 to 3.5, in
    /// open floor, costed for the base box: its 0.63 m padded width leaves 6 cm a side. Past it,
    /// a post 0.25 m left of the line at x 4.5 (outside the 0.11 m inscribed ring,
    /// inside the box's 0.315 m side).
    fn box_corridor() -> Grid<u8> {
        let mut g = Grid::new(-1.0, -2.0, 0.05, 160, 80, -10i8);
        for iy in (0..33).chain(47..80) {
            for ix in 30..90 {
                g.data[iy * 160 + ix] = 54;
            }
        }
        let (ix, iy) = g.cell_of(4.5, 0.25).unwrap();
        g.data[iy * 160 + ix] = 54;
        costmap(
            &g,
            &CostParams {
                footprint: crate::footprint::REFERENCE_BOX,
                ..CostParams::default()
            },
        )
    }

    /// MPPI with the box down the corridor, the box guard on every command: `(arrived, guard
    /// stops, the first pose whose box was on a wall)`. `rules` off scores it as a circle.
    fn drive_box(rules: bool) -> (bool, usize, Option<Pose2>) {
        let (b, crop) = (base(), box_corridor());
        let fp = crate::footprint::REFERENCE_BOX;
        let gp = GuardParams {
            footprint: fp,
            ..GuardParams::default()
        };
        let path = [(0.0, 0.0), (6.0, 0.0)];
        let mut f = MppiFollower::new(exact(), FollowParams::default());
        let (mut pose, mut stops, mut on_wall) = (Pose2::default(), 0, None);
        for _ in 0..900 {
            let input = ControlInput {
                pose,
                path: &path,
                goal_yaw: 0.0,
                crop: Some(&crop),
                movers: &[],
                dt: DT,
                footprint: if rules { fp } else { Footprint::default() },
            };
            let s = f.step(&b, &input);
            let (out, v) = guard(s.cmd, pose, Some(&crop), 0, &[], &b, &gp);
            if matches!(v, Verdict::Stopped(_)) {
                stops += 1;
                f.note_stopped();
            }
            pose = b.step(pose, out, DT);
            if on_wall.is_none()
                && fp
                    .first_hit(&crop, pose.x_m, pose.y_m, pose.theta_rad)
                    .is_some()
            {
                on_wall = Some(pose);
            }
            if f.done() {
                return (true, stops, on_wall);
            }
        }
        (false, stops, on_wall)
    }

    /// Scored as its inscribed circle, a box's noise swung its sides onto a corridor's walls and
    /// the guard had to stop it. Scored by the
    /// guard's box rules it drives the corridor with no stop.
    #[test]
    fn mppi_scores_the_box_by_the_guards_rules_and_drives_a_tight_corridor() {
        let (arrived, stops, on_wall) = drive_box(true);
        assert!(
            arrived && stops == 0 && on_wall.is_none(),
            "{stops} stops, {on_wall:?}"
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

    /// The rollout's fmod-free wrap is `wrap` to the bit over a turn either way.
    #[test]
    fn wrap_near_is_wrap_bit_for_bit() {
        for k in -1000..=1000 {
            let a = k as f64 * 0.006_283;
            assert_eq!(wrap_near(a).to_bits(), wrap(a).to_bits(), "{a}");
        }
        for a in [std::f64::consts::PI, -std::f64::consts::PI, 7.0, -13.0] {
            assert_eq!(wrap_near(a).to_bits(), wrap(a).to_bits(), "{a}");
        }
    }

    /// The step's series sine and cosine stay within 1e-11 of libm's over a step's turns.
    #[test]
    fn the_series_sin_cos_matches_libm_on_a_steps_turn() {
        for k in -400..=400 {
            let a = k as f64 * 0.001;
            let ((s, c), (s0, c0)) = (small_sin_cos(a), a.sin_cos());
            assert!((s - s0).abs() < 1e-11 && (c - c0).abs() < 1e-11, "{a}");
        }
    }

    /// The table's normals: mean near 0 and variance near 1, and a stream draws the same pairs.
    #[test]
    fn the_noise_table_is_standard_normal_and_deterministic() {
        let t = noise_table();
        let n = t.len() as f64;
        let mean = t.iter().sum::<f64>() / n;
        let var = t.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        assert!(
            mean.abs() < 0.05 && (var - 1.0).abs() < 0.06,
            "{mean} {var}"
        );
        let (mut a, mut b) = (XorShift::new(9), XorShift::new(9));
        assert_eq!(a.table2(t), b.table2(t));
    }

    /// Every state's per-cell list judges as the full check over every occupied cell does, box
    /// and corner circle, over a block, a wall and a diagonal line, at many headings: the lists
    /// lose no cell a state in the cell can reach.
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
        let fp = crate::footprint::REFERENCE_BOX;
        let crop = costmap(
            &g,
            &CostParams {
                footprint: fp,
                ..CostParams::default()
            },
        );
        let r = BoxRules::new(fp, &crop, Pose2::default()).unwrap();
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

    /// `mppi_bench`'s box: a path straight through a 0.4 x 0.6 m box, the crop moving with the
    /// base, no replan. MPPI swerves off the path round it; the carrot behind the box is then
    /// far off the nose with the corner circle blocked, and a hand-over there would turn RPP back
    /// to the box each time. A blocked window hands nothing.
    #[test]
    fn a_detour_round_a_box_on_the_path_is_not_handed_to_rpp() {
        use crate::costmap::crop_costmap;
        let fp = crate::footprint::REFERENCE_BOX;
        let mut g = Grid::new(-5.0, -5.0, 0.05, 200, 200, -10i8);
        for iy in 0..200 {
            for ix in 0..200 {
                let (x, y) = g.center(ix, iy);
                if (1.2..=1.6).contains(&x) && (-0.3..=0.3).contains(&y) {
                    g.data[iy * 200 + ix] = 54;
                }
            }
        }
        let params = CostParams {
            footprint: fp,
            ..CostParams::default()
        };
        let b = DiffDriveBase {
            limits: Limits::default(),
        };
        let path = [(0.0, 0.0), (4.0, 0.0)];
        let mut f = MppiFollower::new(
            MppiParams {
                budget: Duration::MAX,
                ..MppiParams::default()
            },
            FollowParams::default(),
        );
        let mut pose = Pose2::default();
        let mut crop = crop_costmap(&g, 0.0, 0.0, 80, &params);
        for n in 0..400 {
            if n % 2 == 0 {
                crop = crop_costmap(&g, pose.x_m, pose.y_m, 80, &params);
            }
            let input = ControlInput {
                pose,
                path: &path,
                goal_yaw: 0.0,
                crop: Some(&crop),
                movers: &[],
                dt: 0.05,
                footprint: fp,
            };
            f.prepare(&b, &input);
            let s = f.step(&b, &input);
            pose = b.step(pose, s.cmd, 0.05);
            if f.done() {
                break;
            }
        }
        assert!(f.done() && pose.x_m > 3.8, "{pose:?}");
    }
}
