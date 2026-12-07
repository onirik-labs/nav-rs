//! The solver's parameters: what a rollout pays, and how many are drawn, how far and how often.

use std::time::Duration;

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
