//! [`MppiFollower`]: MPPI on a path, with the RPP follower for the projection, the turns in place
//! and the fallback.

use std::sync::Arc;

use crate::controller::{ControlInput, ControlStep, Controller};
use crate::costmap::INSCRIBED;
use crate::follow::{Base, DiffTwist, FollowParams, Follower, Limits, Phase};
use crate::footprint::Footprint;
use crate::guard::turn_clear;
use crate::{Grid, Pose2};

use super::cost::{BoxCells, cost_to_go_through, rejoin};
use super::{BoxRules, Mppi, MppiParams, Target, WindowPoint, path_window};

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
            // A box passes an obstacle no nearer than its half-width.
            let pass = fp.bounds().map(|[.., y_min_m, y_max_m]| {
                crate::planner::near_occupied(crop, (-y_min_m).min(y_max_m))
            });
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
    /// Takes both sets as they are: [`MppiParams::validate`] and [`FollowParams::validate`]
    /// check them.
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

    /// Its rollouts are scored on the crop: it steers round a block on its own.
    fn avoids(&self) -> bool {
        true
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
            ..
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
            // As in `hands_over`: a turn the guard would refuse is not handed over. RPP would
            // sit on it, held, for as long as the path stands; MPPI's own arcs may still get out.
            // The guard judges a box's turn only (a circle turning sweeps nothing new).
            let clear = |me: &mut Self| {
                let a = me.rpp.carrot_bearing(pose, path);
                footprint.is_circle() || crop.is_none_or(|c| turn_clear(&footprint, c, pose, a, a))
            };
            if self.rpp.would_align(pose, path) && clear(self) {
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
    use super::super::fixtures::*;
    use super::*;

    use crate::controller::Mover;
    use crate::costmap::{Circle, CostParams, costmap};
    use crate::follow::DiffDriveBase;
    use crate::guard::{GuardParams, Verdict, guard};
    use crate::test_support::base;
    use crate::wrap;

    use std::time::Duration;
    #[cfg(feature = "parallel")]
    use std::time::Instant;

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
                legs: &[],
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
                    legs: &[],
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

    /// A path behind a rectangular base: its opening turn in place is RPP's where the turn sweeps
    /// clear, and MPPI's where a box just off the nose would catch a front corner (the guard
    /// would hold RPP's turn there for as long as the path stands).
    #[test]
    fn an_opening_turn_the_guard_would_refuse_is_not_handed_to_rpp() {
        let b = base();
        let path = [(0.0, 0.0), (-2.0, 0.0)];
        let first = |boxes: &[(f64, f64, f64, f64)]| {
            let crop = crop_with(boxes);
            let mut f = MppiFollower::new(exact(), FollowParams::default());
            f.step(
                &b,
                &ControlInput {
                    pose: Pose2::default(),
                    path: &path,
                    legs: &[],
                    goal_yaw: std::f64::consts::PI,
                    crop: Some(&crop),
                    movers: &[],
                    dt: DT,
                    footprint: crate::footprint::REFERENCE_BOX,
                },
            )
        };
        // Clear of the outline at rest (front edge 0.35 m), inside the corners' 0.47 m sweep.
        let tight = (0.38, -0.1, 0.5, 0.1);
        assert!(
            crate::footprint::REFERENCE_BOX
                .first_hit(&crop_with(&[tight]), 0.0, 0.0, 0.0)
                .is_none()
        );
        let open = first(&[(1.5, -0.1, 1.7, 0.1)]);
        assert_eq!(open.samples, 0, "RPP's opening turn: {open:?}");
        let held = first(&[tight]);
        assert!(
            held.samples > 0,
            "MPPI's, not a turn the guard holds: {held:?}"
        );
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
                    legs: &[],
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
            legs: &[],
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
                legs: &[],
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
            legs: &[],
            goal_yaw: 0.0,
            crop: Some(&crop),
            movers: &person,
            dt: DT,
            footprint: Default::default(),
        };
        let s = f.step(&base(), &input);
        assert!(!s.fell_back && s.free > 0, "{s:?}");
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
                legs: &[],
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

    /// Helpers change no command: a sample's draw and cost are its own whoever scores it, a
    /// stalled helper's included.
    #[cfg(feature = "parallel")]
    #[test]
    fn helper_threads_change_no_command() {
        let (one, _) = drive_threads(1, Duration::ZERO);
        assert!(one.iter().any(|c| c.v > 0.05), "it drives");
        assert_eq!(drive_threads(3, Duration::ZERO).0, one);
        assert_eq!(drive_threads(2, Duration::from_millis(200)).0, one);
    }

    /// A helper that stalls holds nothing up: the caller scores what it took and did not finish.
    /// The helper claims a chunk as a solve starts and sleeps `delay` before scoring it, so a
    /// caller that waited on it, in that solve or the next, would take most of `delay`. The
    /// delay is 1 s and the bound half of it: a debug solve on a loaded machine, seen at 114 ms
    /// with no wait, stays well under it.
    #[cfg(feature = "parallel")]
    #[test]
    fn a_stalled_helper_is_not_waited_on() {
        let delay = Duration::from_secs(1);
        let (_, longest) = drive_threads(2, delay);
        assert!(longest < delay / 2, "{longest:?}");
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
                    legs: &[],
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
    /// stops, the longest run of stopped ticks, the first pose whose box was on a wall)`. `rules`
    /// off scores it as a circle.
    fn drive_box(rules: bool, limits: Limits) -> (bool, usize, usize, Option<Pose2>) {
        let (b, crop) = (DiffDriveBase { limits }, box_corridor());
        let fp = crate::footprint::REFERENCE_BOX;
        let gp = GuardParams {
            footprint: fp,
            ..GuardParams::default()
        };
        let path = [(0.0, 0.0), (6.0, 0.0)];
        let mut f = MppiFollower::new(exact(), FollowParams::default());
        let (mut pose, mut stops, mut on_wall) = (Pose2::default(), 0, None);
        let (mut run, mut hold) = (0, 0);
        for _ in 0..900 {
            let input = ControlInput {
                pose,
                path: &path,
                legs: &[],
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
                run += 1;
                hold = hold.max(run);
                f.note_stopped();
            } else {
                run = 0;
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
                return (true, stops, hold, on_wall);
            }
        }
        (false, stops, hold, on_wall)
    }

    /// Scored as its inscribed circle, a box's noise swung its sides onto a corridor's walls and
    /// the guard had to stop it. Scored by the
    /// guard's box rules it drives the corridor with no stop.
    #[test]
    fn mppi_scores_the_box_by_the_guards_rules_and_drives_a_tight_corridor() {
        let (arrived, stops, _, on_wall) = drive_box(true, Limits::default());
        assert!(
            arrived && stops == 0 && on_wall.is_none(),
            "{stops} stops, {on_wall:?}"
        );
        let limits = Limits {
            v_max: 0.6,
            ..Limits::default()
        };
        let (arrived, stops, hold, on_wall) = drive_box(true, limits);
        assert!(
            arrived && on_wall.is_none() && hold <= 20 && stops == 0,
            "v_max 0.6: {stops} stops, hold {hold}, {on_wall:?}"
        );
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
                legs: &[],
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
