//! The local controller behind one trait: regulated pure pursuit ([`Follower`]), MPPI
//! ([`MppiFollower`]), straight legs with turns on the spot ([`LegFollower`]) or legs that may be
//! arcs and may go back ([`CurveFollower`]), chosen once from config as a [`ControllerSpec`] and held as a
//! [`LocalController`], an enum, so the per-tick call is a match and never a `dyn`.

use crate::follow::{Base, DiffTwist, FollowParams, Follower};
use crate::follow_curve::{CurveFollowParams, CurveFollower};
use crate::follow_legs::LegFollower;
use crate::footprint::Footprint;
use crate::mppi::{MppiFollower, MppiParams};
use crate::planner::Leg;
use crate::{Grid, Pose2};

/// A person the controller should not cut off: a disc of radius `r` at `(x, y)` now, moving at
/// `(vx, vy)` m/s (zero when it stands).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mover {
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub r: f64,
}

/// Everything one control step reads, borrowed for the tick.
#[derive(Clone, Copy, Debug)]
pub struct ControlInput<'a> {
    pub pose: Pose2,
    pub path: &'a [(f64, f64)],
    /// The path as legs, for a controller that [`Controller::follows_legs`]. Empty: the path says
    /// it all.
    pub legs: &'a [Leg],
    /// The heading to turn onto at the path's end.
    pub goal_yaw: f64,
    /// The cost crop around the robot, `None` when there is none.
    pub crop: Option<&'a Grid<u8>>,
    pub movers: &'a [Mover],
    /// Seconds to the next step.
    pub dt: f64,
    /// The outline the guard sweeps: MPPI scores a box's rollouts by the guard's rules.
    pub footprint: Footprint,
}

/// One control step's outcome.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ControlStep {
    pub cmd: DiffTwist,
    /// The controller found nothing it could drive and RPP drove this step instead.
    pub fell_back: bool,
    /// Rollouts scored this step, out of `samples`; 0 for RPP and for a step RPP owns.
    pub evaluated: u32,
    pub samples: u32,
    /// Rollouts that stayed off inscribed and lethal cells.
    pub free: u32,
}

/// A path follower nav can drive. [`Controller::new_path`] on a new path,
/// [`Controller::note_stopped`] when someone else stopped the base.
pub trait Controller {
    fn new_path(&mut self);
    /// The base is at rest and the last step's twist did not run: the next step starts from
    /// standstill. The guard's stop, a pause and a tick the controller was not stepped all call it.
    fn note_stopped(&mut self);
    fn done(&self) -> bool;
    /// The path still ahead of the robot's projection onto it.
    fn remaining(&self, pose: Pose2, path: &[(f64, f64)]) -> Vec<(f64, f64)>;
    #[must_use]
    fn step<B: Base>(&mut self, base: &B, input: &ControlInput) -> ControlStep;
    /// Where the last step's twist stops when it is a turn in place and that is known: the
    /// guard's [`Aimed::turn_to`](crate::guard::Aimed). `None` by default, and for any other twist.
    fn turning_to(&self) -> Option<f64> {
        None
    }
    /// Off the control tick: build what the next steps on `input`'s crop share, so a step only
    /// reads it. A no-op by default; a step on a crop never prepared builds it itself.
    fn prepare<B: Base>(&mut self, _base: &B, _input: &ControlInput) {}
    /// Whether the controller steers round what blocks the path by itself. `false` by default:
    /// the navigator parks such a controller on a confirmed block instead of driving it on.
    fn avoids(&self) -> bool {
        false
    }
    /// Whether the controller drives [`ControlInput::legs`] where there are any. `false` by
    /// default: it drives the path, and that is what a path check must judge.
    fn follows_legs(&self) -> bool {
        false
    }
    /// Of the `legs` followed, what is still ahead of the base: [`Controller::remaining`] for a
    /// controller that follows them. All of them by default.
    fn legs_ahead(&self, _pose: Pose2, legs: &[Leg]) -> Vec<Leg> {
        legs.to_vec()
    }
}

impl Controller for Follower {
    fn new_path(&mut self) {
        self.reset();
    }

    fn note_stopped(&mut self) {
        Follower::note_stopped(self);
    }

    fn done(&self) -> bool {
        Follower::done(self)
    }

    fn remaining(&self, pose: Pose2, path: &[(f64, f64)]) -> Vec<(f64, f64)> {
        Follower::remaining(self, pose, path)
    }

    fn turning_to(&self) -> Option<f64> {
        Follower::turning_to(self)
    }

    fn step<B: Base>(&mut self, base: &B, input: &ControlInput) -> ControlStep {
        let pose = input.pose;
        let cost_here = input
            .crop
            .and_then(|c| c.at_xy(pose.x_m, pose.y_m))
            .unwrap_or(0);
        let limits = base.limits();
        let cmd = Follower::step(
            self,
            pose,
            input.path,
            input.goal_yaw,
            cost_here,
            &limits,
            input.dt,
        );
        ControlStep {
            cmd,
            ..ControlStep::default()
        }
    }
}

/// Which controller to build, and its knobs.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ControllerSpec {
    Rpp(FollowParams),
    /// MPPI keeps an RPP follower for the final turn and the fallback, with `follow`.
    Mppi {
        follow: FollowParams,
        mppi: MppiParams,
    },
    /// Straight legs with turns on the spot, for a path whose corners are where the base turns
    /// ([`SpinAStar`](crate::planner::SpinAStar)'s).
    Legs(FollowParams),
    /// Legs, straight or on an arc, forwards or back ([`ControlInput::legs`]); given a path alone
    /// it drives as `Legs` does.
    Curves {
        follow: FollowParams,
        curve: CurveFollowParams,
    },
}

/// The controller nav holds. What dwarfs the follower is boxed.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum LocalController {
    Rpp(Follower),
    Mppi(Box<MppiFollower>),
    Legs(Box<LegFollower>),
    Curves(Box<CurveFollower>),
}

impl LocalController {
    pub fn new(spec: ControllerSpec) -> Self {
        match spec {
            ControllerSpec::Rpp(follow) => Self::Rpp(Follower::new(follow)),
            ControllerSpec::Mppi { follow, mppi } => {
                Self::Mppi(Box::new(MppiFollower::new(mppi, follow)))
            }
            ControllerSpec::Legs(follow) => Self::Legs(Box::new(LegFollower::new(follow))),
            ControllerSpec::Curves { follow, curve } => {
                Self::Curves(Box::new(CurveFollower::new(follow, curve)))
            }
        }
    }

    /// The config spelling of the controller: `rpp`, `mppi`, `legs` or `curves`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Rpp(_) => "rpp",
            Self::Mppi(_) => "mppi",
            Self::Legs(_) => "legs",
            Self::Curves(_) => "curves",
        }
    }
}

impl Controller for LocalController {
    fn new_path(&mut self) {
        match self {
            Self::Rpp(f) => f.new_path(),
            Self::Mppi(m) => m.new_path(),
            Self::Legs(l) => l.new_path(),
            Self::Curves(c) => c.new_path(),
        }
    }

    fn note_stopped(&mut self) {
        match self {
            Self::Rpp(f) => Controller::note_stopped(f),
            Self::Mppi(m) => m.note_stopped(),
            Self::Legs(l) => l.note_stopped(),
            Self::Curves(c) => c.note_stopped(),
        }
    }

    fn done(&self) -> bool {
        match self {
            Self::Rpp(f) => Controller::done(f),
            Self::Mppi(m) => m.done(),
            Self::Legs(l) => l.done(),
            Self::Curves(c) => c.done(),
        }
    }

    fn remaining(&self, pose: Pose2, path: &[(f64, f64)]) -> Vec<(f64, f64)> {
        match self {
            Self::Rpp(f) => Controller::remaining(f, pose, path),
            Self::Mppi(m) => m.remaining(pose, path),
            Self::Legs(l) => l.remaining(pose, path),
            Self::Curves(c) => c.remaining(pose, path),
        }
    }

    fn turning_to(&self) -> Option<f64> {
        match self {
            Self::Rpp(f) => f.turning_to(),
            Self::Mppi(m) => m.turning_to(),
            Self::Legs(l) => l.turning_to(),
            Self::Curves(c) => c.turning_to(),
        }
    }

    fn step<B: Base>(&mut self, base: &B, input: &ControlInput) -> ControlStep {
        match self {
            Self::Rpp(f) => Controller::step(f, base, input),
            Self::Mppi(m) => m.step(base, input),
            Self::Legs(l) => l.step(base, input),
            Self::Curves(c) => c.step(base, input),
        }
    }

    fn prepare<B: Base>(&mut self, base: &B, input: &ControlInput) {
        if let Self::Mppi(m) = self {
            m.prepare(base, input);
        }
    }

    fn avoids(&self) -> bool {
        match self {
            Self::Rpp(f) => Controller::avoids(f),
            Self::Mppi(m) => m.avoids(),
            Self::Legs(l) => l.avoids(),
            Self::Curves(c) => c.avoids(),
        }
    }

    fn follows_legs(&self) -> bool {
        matches!(self, Self::Curves(_))
    }

    fn legs_ahead(&self, pose: Pose2, legs: &[Leg]) -> Vec<Leg> {
        match self {
            Self::Curves(c) => c.legs_ahead(pose, legs),
            _ => legs.to_vec(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::costmap::{CostParams, costmap};
    use crate::test_support::base;

    const DT: f64 = 0.05;

    /// `follow.rs`'s quarter circle of radius 1.5 m, as a dense polyline.
    fn quarter_circle() -> Vec<(f64, f64)> {
        (0..=60)
            .map(|k| {
                let a = k as f64 / 60.0 * std::f64::consts::FRAC_PI_2;
                (1.5 * a.sin(), 1.5 * (1.0 - a.cos()))
            })
            .collect()
    }

    /// A wall 0.55 m right of the start, so the first metre runs on cost ~150, past
    /// `cost_slow_start` (120): a controller that drops the cost under the robot drives faster.
    fn wall_crop() -> Grid<u8> {
        let mut g = Grid::new(-5.0, -5.0, 0.05, 200, 200, -10i8);
        for iy in 0..200 {
            for ix in 0..200 {
                let (x, y) = g.center(ix, iy);
                if (-0.5..=0.6).contains(&x) && (-0.6..=-0.55).contains(&y) {
                    g.data[iy * 200 + ix] = 54;
                }
            }
        }
        costmap(&g, &CostParams::default())
    }

    /// Every twist of a 20 Hz kinematic loop over the quarter circle, `step` choosing the command.
    fn run(mut step: impl FnMut(Pose2, &Grid<u8>) -> (DiffTwist, bool)) -> Vec<DiffTwist> {
        let b = base();
        let crop = wall_crop();
        let mut pose = Pose2::default();
        let mut cmds = Vec::new();
        for _ in 0..2400 {
            let (cmd, done) = step(pose, &crop);
            cmds.push(cmd);
            if done {
                break;
            }
            pose = b.step(pose, cmd, DT);
        }
        cmds
    }

    #[test]
    fn the_follower_through_the_trait_drives_as_the_bare_follower() {
        let path = quarter_circle();
        let b = base();
        let goal_yaw = std::f64::consts::FRAC_PI_2;
        let mut bare = Follower::new(FollowParams::default());
        let want = run(|pose, crop| {
            let cost_here = crop.at_xy(pose.x_m, pose.y_m).unwrap_or(0);
            let cmd = bare.step(pose, &path, goal_yaw, cost_here, &b.limits, DT);
            (cmd, bare.done())
        });
        assert!(bare.done() && want.len() > 100, "{} steps", want.len());
        let mut f = Follower::new(FollowParams::default());
        let got = run(|pose, crop| {
            let input = ControlInput {
                pose,
                path: &path,
                legs: &[],
                goal_yaw,
                crop: Some(crop),
                movers: &[],
                dt: DT,
                footprint: Default::default(),
            };
            let s = Controller::step(&mut f, &b, &input);
            assert!(!s.fell_back && (s.evaluated, s.samples, s.free) == (0, 0, 0));
            (s.cmd, Controller::done(&f))
        });
        assert_eq!(got, want);
    }

    #[test]
    fn the_rpp_local_controller_is_the_bare_follower() {
        let path = quarter_circle();
        let b = base();
        let goal_yaw = std::f64::consts::FRAC_PI_2;
        let mut bare = Follower::new(FollowParams::default());
        let mut c = LocalController::new(ControllerSpec::Rpp(FollowParams::default()));
        assert_eq!(c.name(), "rpp");
        let crop = wall_crop();
        let mut pose = Pose2::default();
        for k in 0..2400 {
            let input = ControlInput {
                pose,
                path: &path,
                legs: &[],
                goal_yaw,
                crop: Some(&crop),
                movers: &[],
                dt: DT,
                footprint: Default::default(),
            };
            let want = Controller::step(&mut bare, &b, &input);
            assert_eq!(c.step(&b, &input), want, "step {k}");
            assert_eq!(c.remaining(pose, &path), bare.remaining(pose, &path));
            if k == 30 {
                // A guard stop mid-path reaches the follower inside the enum too.
                c.note_stopped();
                Controller::note_stopped(&mut bare);
            }
            assert_eq!(Controller::done(&c), bare.done());
            if bare.done() {
                break;
            }
            pose = b.step(pose, want.cmd, DT);
        }
        assert!(bare.done(), "{pose:?}");
        let m = LocalController::new(ControllerSpec::Mppi {
            follow: FollowParams::default(),
            mppi: MppiParams::default(),
        });
        assert_eq!(m.name(), "mppi");
    }
}
