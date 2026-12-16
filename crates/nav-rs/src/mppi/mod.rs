//! MPPI, sampling-based MPC beside the regulated pure pursuit: `samples` control sequences drawn
//! around the last solution, rolled out through [`Base::step`], scored against the path and the
//! crop, averaged with softmin weights. [`MppiFollower`] hands the RPP [`Follower`] the opening
//! turn, the final turn onto the goal's heading and the turns in place `MppiFollower::hands_over`
//! names (what the planner judges on an arc), and falls back to it when no rollout is free.
//! Deterministic: a seeded xorshift, one stream per sample and solve; the clock enters only when
//! [`MppiParams::budget`] cuts a solve short.
//!
//! [`Follower`]: crate::follow::Follower

mod cost;
#[cfg(test)]
mod fixtures;
mod follower;
mod params;
mod pool;
mod rollout;

pub use cost::{BoxRules, Target, WindowPoint, path_window};
pub use follower::MppiFollower;
pub use params::{MppiParams, MppiWeights};
pub(crate) use rollout::XorShift;

#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicBool, AtomicUsize};
#[cfg(feature = "parallel")]
use std::sync::{Arc, Mutex};
#[cfg(all(test, feature = "parallel"))]
use std::time::Duration;
use std::time::Instant;

use crate::follow::{Base, DiffTwist, Limits};
use crate::{Grid, Pose2};
use pool::Claims;
#[cfg(feature = "parallel")]
use pool::{Pool, Shared};
use rollout::{Job, Lanes};

/// Rollouts scored between two looks at the clock.
const CHUNK: usize = 32;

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
    /// How many of `controls` and `costs` the last solve scored, from the first.
    scored: usize,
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
            scored: 0,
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

    /// The rollouts the last solve scored, in sample order: each one's `steps` controls and its
    /// cost, infinite when it was in collision. Empty before the first solve. For drawing and
    /// debugging, beside [`Mppi::best_rollout`]: a sequence stepped through the base at
    /// `params.dt_s` from the solve's pose gives its states, as `best_rollout` does for the first
    /// lowest-cost one. (The solver's own rollout uses a series for small turns: the same states to
    /// rounding.)
    pub fn rollouts(&self) -> impl Iterator<Item = (&[DiffTwist], f64)> + '_ {
        let h = (self.controls.len() / self.costs.len().max(1)).max(1);
        self.controls
            .chunks_exact(h)
            .zip(self.costs.iter().copied())
            .take(self.scored)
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
        if k == 0 || h == 0 {
            self.scored = 0;
            self.best.clear();
            return Solution {
                cmd: None,
                evaluated: 0,
                free: 0,
                min_cost: f64::INFINITY,
            };
        }
        // `params` is public: the horizon may have changed since the warm start was sized.
        if self.mean.len() != h {
            self.mean.resize(h, DiffTwist::ZERO);
        }
        let lim = base.limits();
        let evaluated = self.score_all(lim, pose, current, target, crop);
        self.scored = evaluated;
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
        self.weigh(evaluated, min_cost);
        self.best.clear();
        let mut q = pose;
        for u in &self.controls[best_i * h..(best_i + 1) * h] {
            q = base.step(q, *u, p.dt_s);
            self.best.push(q);
        }
        let cmd = self.first_command(lim, current, control_dt);
        self.shift(control_dt);
        Solution {
            cmd: Some(cmd),
            evaluated,
            free,
            min_cost,
        }
    }

    /// Score the rollouts, chunk by chunk, until all are scored or `params.budget` runs out, with
    /// the helpers when `params.threads` asks for them. Returns how many scored from the first,
    /// never zero. `samples` and `steps` are both non-zero and `mean` is `steps` long.
    fn score_all(
        &mut self,
        lim: Limits,
        pose: Pose2,
        current: DiffTwist,
        target: &Target,
        crop: Option<&Grid<u8>>,
    ) -> usize {
        let p = self.params;
        let (k, h) = (p.samples, p.steps);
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
        let mut claims = if p.threads > 1 && chunks > 1 {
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
            Claims::with(sh)
        } else {
            Claims::alone()
        };
        // No helpers to share with: every chunk is this thread's, whatever `threads` says.
        #[cfg(not(feature = "parallel"))]
        let mut claims = Claims::alone();
        let span = |c: usize| (c * CHUNK, ((c + 1) * CHUNK).min(k));
        // Chunks this thread scored; the rest of those taken, a helper took.
        let mut mine = vec![false; chunks];
        let mut cut = false;
        loop {
            if mine.iter().any(|&m| m) && start.elapsed() >= p.budget {
                cut = true;
                break;
            }
            let c = claims.take();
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
        let taken = claims.close().min(chunks);
        // The longest run of scored chunks from the first: a helper's finished ones copied in,
        // an unfinished one scored here (never waited on), a cut solve ending at the first gap.
        let mut scored = 0;
        for (c, &m) in mine.iter().enumerate() {
            let (i0, i1) = span(c);
            if !m
                && !claims.copy_done(
                    c,
                    &mut self.controls[i0 * h..i1 * h],
                    &mut self.costs[i0..i1],
                )
            {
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
            scored = i1;
        }
        scored
    }

    /// The new mean: the first `evaluated` sequences averaged with softmin weights on their cost
    /// above `min_cost`, the lowest one, which is finite.
    fn weigh(&mut self, evaluated: usize, min_cost: f64) {
        let p = self.params;
        let h = p.steps;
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
    }

    /// The command: the new mean's first control, filtered by `params.cmd_filter` and ramped from
    /// `current` by one control period inside the limits.
    fn first_command(&self, lim: Limits, current: DiffTwist, control_dt: f64) -> DiffTwist {
        let p = self.params;
        let (dv, dw) = (lim.a_lin * control_dt, lim.a_ang * control_dt);
        let (m0, a) = (self.mean[0], p.cmd_filter);
        DiffTwist {
            v: (current.v + (a * (m0.v - current.v)).clamp(-dv, dv)).clamp(-lim.v_max, lim.v_max),
            w: (current.w + (a * (m0.w - current.w)).clamp(-dw, dw)).clamp(-lim.w_max, lim.w_max),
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

#[cfg(test)]
mod tests {
    use super::fixtures::*;
    use super::*;
    use crate::test_support::base;

    /// The rollouts are the solve's scored samples: as many as it evaluated, `steps` controls
    /// each, the free ones finite, and the first cheapest one, stepped through the base, is
    /// [`Mppi::best_rollout`].
    #[test]
    fn the_rollouts_are_the_scored_samples_and_hold_the_best() {
        let b = base();
        let p = exact();
        let mut m = Mppi::new(p);
        assert_eq!(m.rollouts().count(), 0, "none before the first solve");
        let crop = crop_with(&[(0.6, -0.3, 0.9, 0.3)]);
        let (window, _) = path_window(&[(0.0, 0.0), (3.0, 0.0)], 0, 0.0, 2.0, 0.05);
        let target = Target {
            window: &window,
            goal: None,
            detour: None,
            warm: &[],
            movers: &[],
            body: None,
        };
        let pose = Pose2::default();
        let current = DiffTwist { v: 0.2, w: 0.0 };
        let sol = m.solve(&b, pose, current, &target, Some(&crop), DT);
        assert!(sol.free > 0, "a free rollout to compare: {sol:?}");
        assert!(sol.free < sol.evaluated, "the obstacle stops some: {sol:?}");
        let rollouts: Vec<_> = m.rollouts().collect();
        assert_eq!(rollouts.len(), sol.evaluated);
        assert!(rollouts.iter().all(|(u, _)| u.len() == p.steps));
        let finite = rollouts.iter().filter(|(_, c)| c.is_finite()).count();
        assert_eq!(finite, sol.free);
        // The first lowest cost, as the solve picks it (strictly lower replaces).
        let (best, min) = rollouts.iter().fold((None, f64::INFINITY), |b, &(u, c)| {
            if c < b.1 { (Some(u), c) } else { b }
        });
        assert_eq!(min, sol.min_cost);
        let mut q = pose;
        let states: Vec<Pose2> = best
            .expect("a free rollout")
            .iter()
            .map(|u| {
                q = b.step(q, *u, p.dt_s);
                q
            })
            .collect();
        assert_eq!(states, m.best_rollout());
    }

    /// `params` is public, so the horizon can change between solves: the warm start follows it,
    /// every rollout has the new `steps` controls, and a zero horizon is no command.
    #[test]
    fn a_horizon_changed_after_new_is_followed() {
        let b = base();
        let mut m = Mppi::new(exact());
        let crop = crop_with(&[]);
        let (window, _) = path_window(&[(0.0, 0.0), (3.0, 0.0)], 0, 0.0, 2.0, 0.05);
        let target = Target {
            window: &window,
            goal: None,
            detour: None,
            warm: &[],
            movers: &[],
            body: None,
        };
        let current = DiffTwist { v: 0.2, w: 0.0 };
        let solve = |m: &mut Mppi| m.solve(&b, Pose2::default(), current, &target, Some(&crop), DT);
        solve(&mut m);
        let first = m.params.steps;
        for h in [first + 5, first - 5] {
            m.params.steps = h;
            let sol = solve(&mut m);
            assert!(sol.cmd.is_some(), "steps {h}: {sol:?}");
            assert!(
                m.rollouts().all(|(u, _)| u.len() == h),
                "steps {h}: every rollout has {h} controls"
            );
        }
        m.params.steps = 0;
        assert_eq!(solve(&mut m).cmd, None, "steps 0");
    }
}
