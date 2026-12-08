//! Drawing the controls and rolling them out: the seeded noise, the sample around the mean or the
//! warm start, and the lanes that step eight rollouts at once.

use crate::follow::{DiffTwist, Limits};
use crate::{Grid, Pose2, wrap};

use super::{MppiParams, Target};

/// splitmix64: decorrelates the per-sample seeds.
pub(crate) fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// xorshift64: one stream per (solve, sample), so the draw does not depend on evaluation order
/// and the rollouts can be split across threads without changing a bit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct XorShift(u64);

impl XorShift {
    pub(crate) fn new(seed: u64) -> Self {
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
    pub(crate) fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    /// Two independent standard normals (Box-Muller).
    pub(crate) fn gauss2(&mut self) -> (f64, f64) {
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

/// What sample `i` is drawn around.
#[derive(Clone, Copy, Debug)]
pub(super) enum Draw<'a> {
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
    pub(super) fn of(i: usize, mean: &'a [DiffTwist], warm: &'a [DiffTwist]) -> Self {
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
pub(super) fn sample(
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
pub(super) const LANES: usize = 8;

/// What one solve's rollouts share, for scoring them a chunk at a time.
pub(super) struct Job<'a> {
    pub(super) solve: u64,
    pub(super) p: &'a MppiParams,
    pub(super) lim: &'a Limits,
    pub(super) pose: Pose2,
    pub(super) current: DiffTwist,
    pub(super) mean: &'a [DiffTwist],
    pub(super) target: &'a Target<'a>,
    pub(super) crop: Option<&'a Grid<u8>>,
}

impl Job<'_> {
    /// Samples `i0..` into `controls` (`steps` each) and their costs into `costs`, [`LANES`] at
    /// a time: each sample's draw and cost are its own, whatever it shares a batch with.
    pub(super) fn score(
        &self,
        i0: usize,
        controls: &mut [DiffTwist],
        costs: &mut [f64],
        lanes: &mut Lanes,
    ) {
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
pub(super) struct Lanes {
    pub(super) x: Vec<[f64; LANES]>,
    pub(super) y: Vec<[f64; LANES]>,
    pub(super) th: Vec<[f64; LANES]>,
    /// The heading's sine and cosine, as carried.
    pub(super) sn: Vec<[f64; LANES]>,
    pub(super) cs: Vec<[f64; LANES]>,
    /// The state's index into the crop, `u32::MAX` off it (or with none).
    pub(super) cell: Vec<[u32; LANES]>,
}

impl Lanes {
    /// Roll every lane `l` from `pose` over its `h` controls `u(l, t)`: [`DiffDriveBase::step`]'s
    /// arc, with the heading's sine and cosine carried and turned by each step's small angle (4
    /// trig calls a state were a third of the open-floor rollout).
    ///
    /// [`DiffDriveBase::step`]: crate::follow::DiffDriveBase
    #[inline]
    pub(super) fn propagate(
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
}

/// [`wrap`] for an angle under a turn away, its every rollout use: `a % TAU` is `a` itself
/// there, so the `fmod` (most of `wrap`'s cost) is skipped and the result is the same bits.
#[inline]
pub(super) fn wrap_near(a: f64) -> f64 {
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

/// The series for `sin` and `cos`, good to 1e-11 under [`SERIES_MAX_RAD`]. By reciprocals: the
/// seven divisions were most of a step's arc.
#[inline]
fn series_sin_cos(a: f64) -> (f64, f64) {
    let a2 = a * a;
    (
        a * (1.0 - a2 * (1.0 / 6.0) * (1.0 - a2 * (1.0 / 20.0) * (1.0 - a2 * (1.0 / 42.0)))),
        1.0 - a2
            * 0.5
            * (1.0 - a2 * (1.0 / 12.0) * (1.0 - a2 * (1.0 / 30.0) * (1.0 - a2 * (1.0 / 56.0)))),
    )
}

#[cfg(test)]
mod tests {
    use super::super::fixtures::*;
    use super::*;

    /// `sin` and `cos` of `a`, by their series where `|a|` is a step's turn (under
    /// [`SERIES_MAX_RAD`]), else exactly.
    fn small_sin_cos(a: f64) -> (f64, f64) {
        if a.abs() >= SERIES_MAX_RAD {
            return a.sin_cos();
        }
        series_sin_cos(a)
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
}
