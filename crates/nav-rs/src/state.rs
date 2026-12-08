//! The goal's life as an explicit state machine with pure transitions. The control loop feeds it
//! events; what each state DOES (drive, stop, wait for a plan) is the control loop's.

use crate::planner::PlanError;

/// Why a goal was given up. The discriminants are stable wire codes: never renumber.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum AbortReason {
    /// Not in nav's configured frame (`odom` or `world`).
    BadFrame = 1,
    /// The planner could not reach the goal.
    NoPath = 2,
    GoalInLethal = 3,
    StartInLethal = 4,
    /// Off the map the planner had.
    OffGrid = 5,
    /// The path stayed blocked with no new plan for too long.
    Blocked = 6,
    /// No plan arrived in time.
    PlanTimeout = 7,
    /// The guard held the base on a clear path, and did again after a fresh plan.
    GuardHeld = 8,
    /// No closer to the goal for a while, and again after a fresh plan.
    NoProgress = 9,
    /// A decision gave the goal up ([`Choice::GiveUp`]): whoever decides judged it unreachable.
    /// Unlike a cancel, a caller running a sequence of goals may count it missed and go on.
    GivenUp = 10,
    /// The plan needs a turn in place (at the start or onto the goal's heading) where the box's
    /// corner circle is not clear, and no lead-out or nearby goal avoids it.
    TurnBlocked = 11,
    /// The goal is inside a keep-out zone inflated by its margin ([`PlanError::GoalInKeepout`]).
    GoalInKeepout = 12,
    /// The base is inside one ([`PlanError::StartInKeepout`]).
    StartInKeepout = 13,
    /// Keep-out zones block every way to the goal ([`PlanError::RouteBlockedByKeepout`]).
    RouteBlockedByKeepout = 14,
}

impl AbortReason {
    pub fn from_code(c: u8) -> Option<Self> {
        Some(match c {
            1 => Self::BadFrame,
            2 => Self::NoPath,
            3 => Self::GoalInLethal,
            4 => Self::StartInLethal,
            5 => Self::OffGrid,
            6 => Self::Blocked,
            7 => Self::PlanTimeout,
            8 => Self::GuardHeld,
            9 => Self::NoProgress,
            10 => Self::GivenUp,
            11 => Self::TurnBlocked,
            12 => Self::GoalInKeepout,
            13 => Self::StartInKeepout,
            14 => Self::RouteBlockedByKeepout,
            _ => return None,
        })
    }

    /// The abort a plan that failed for good with `e` ends in. Exhaustive, so a new planner
    /// failure cannot fall into `NoPath` unnoticed.
    pub fn of_plan(e: PlanError) -> Self {
        match e {
            PlanError::StartOffGrid | PlanError::GoalOffGrid => Self::OffGrid,
            PlanError::StartInLethal => Self::StartInLethal,
            PlanError::GoalInLethal => Self::GoalInLethal,
            PlanError::NoPath => Self::NoPath,
            PlanError::TurnBlocked => Self::TurnBlocked,
            PlanError::GoalInKeepout => Self::GoalInKeepout,
            PlanError::StartInKeepout => Self::StartInKeepout,
            PlanError::RouteBlockedByKeepout => Self::RouteBlockedByKeepout,
        }
    }

    /// A keep-out zone, not an obstacle, ended the goal.
    pub fn is_keepout(self) -> bool {
        matches!(
            self,
            Self::GoalInKeepout | Self::StartInKeepout | Self::RouteBlockedByKeepout
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavState {
    Idle,
    /// Holding still for the goal's first plan.
    Planning,
    Following,
    Succeeded,
    Aborted(AbortReason),
    Canceled,
    /// An operator (teleop or estop) took the base. The goal and its path are kept; only an
    /// explicit resume (or a new goal) moves the base again, never the operator letting go.
    PausedTeleop,
    /// A new obstacle stops the path and the caller is asked what to do: parked, the goal and its
    /// path kept. Waiting on a decision is a sub-mode of the caller, not a state.
    Blocked,
    /// Carrying out one guarded move ([`crate::behaviors::MoveRun`]) a decision asked for while
    /// blocked. The goal, its path and the blocked episode are kept; the move's end reports
    /// again, blocked.
    /// Also a dwell at rest after a goal ([`Event::Deliver`]), which ends idle, and a standalone move
    /// taken with no goal held ([`Event::Move`]), which ends idle too.
    Acting,
}

/// What a decision on a blocked path chose. The discriminants are stable wire codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Choice {
    Reroute = 1,
    Push = 2,
    PickPlace = 3,
    AskHuman = 4,
    Wait = 5,
    /// One guarded move (`act`); its parameters ride beside the decision.
    Act = 6,
    /// Carry on with the goal: the kept path, or a fresh plan.
    ResumeGoal = 7,
    /// The goal is unreachable: abort it ([`AbortReason::GivenUp`]).
    GiveUp = 8,
}

impl Choice {
    pub fn from_code(c: u8) -> Option<Self> {
        Some(match c {
            1 => Self::Reroute,
            2 => Self::Push,
            3 => Self::PickPlace,
            4 => Self::AskHuman,
            5 => Self::Wait,
            6 => Self::Act,
            7 => Self::ResumeGoal,
            8 => Self::GiveUp,
            _ => return None,
        })
    }
}

impl NavState {
    /// `(state, reason)` as stable wire codes: 0 idle .. 5 canceled, 6 paused by an
    /// operator, 7 blocked, 8 acting; reason 0 unless aborted.
    pub fn code(self) -> (u8, u8) {
        match self {
            Self::Idle => (0, 0),
            Self::Planning => (1, 0),
            Self::Following => (2, 0),
            Self::Succeeded => (3, 0),
            Self::Aborted(r) => (4, r as u8),
            Self::Canceled => (5, 0),
            Self::PausedTeleop => (6, 0),
            Self::Blocked => (7, 0),
            Self::Acting => (8, 0),
        }
    }

    pub fn from_code(state: u8, reason: u8) -> Option<Self> {
        Some(match state {
            0 => Self::Idle,
            1 => Self::Planning,
            2 => Self::Following,
            3 => Self::Succeeded,
            4 => Self::Aborted(AbortReason::from_code(reason)?),
            5 => Self::Canceled,
            6 => Self::PausedTeleop,
            7 => Self::Blocked,
            8 => Self::Acting,
            _ => return None,
        })
    }

    /// The goal is being worked on: nav owns the base (blocked holds it parked on a zero).
    pub fn is_active(self) -> bool {
        matches!(
            self,
            Self::Planning | Self::Following | Self::Blocked | Self::Acting
        )
    }

    /// A goal is held: active, or paused with its path kept.
    pub fn holds_goal(self) -> bool {
        self.is_active() || self == Self::PausedTeleop
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A new goal, accepted (its frame already checked). Preempts whatever was running.
    Goal,
    /// A goal the caller refused on sight.
    Rejected(AbortReason),
    Cancel,
    PlanOk,
    PlanFailed(AbortReason),
    Reached,
    /// Blocked or planless for too long.
    GaveUp(AbortReason),
    /// An operator owns the base.
    Pause,
    /// Carry on: following the kept path, or planning if there was none yet.
    Resume {
        has_plan: bool,
    },
    /// The followed path stayed blocked past the confirm time, and the caller asks for a decision.
    Blocked,
    /// A decision on the blocked path was taken.
    Decided(Choice),
    /// The blocked path is clear again on its own.
    PathCleared,
    /// The move in progress ended, whatever its outcome.
    ActEnded,
    /// A decision to carry on: the kept path, or a fresh plan.
    GoalResumed {
        replan: bool,
    },
    /// A dwell at the goal just reached, or at rest: it runs as `Acting`, with no goal pursued.
    Deliver,
    /// The dwell is over, or an operator took the base: idle, the goal it served long done.
    Delivered,
    /// A standalone move with no goal held (idle or ended): no episode, no report.
    Move,
    /// That move ended, whatever its outcome: idle.
    MoveEnded,
}

/// The next state. Anything not listed leaves the state as it is.
pub fn next(s: NavState, e: Event) -> NavState {
    use NavState::*;
    match (s, e) {
        (_, Event::Goal) => Planning,
        (_, Event::Rejected(r)) => Aborted(r),
        (Planning | Following | Blocked | Acting | PausedTeleop, Event::Cancel) => Canceled,
        (Planning | Following | Blocked | Acting, Event::Pause) => PausedTeleop,
        (PausedTeleop, Event::Resume { has_plan: true }) => Following,
        (PausedTeleop, Event::Resume { has_plan: false }) => Planning,
        (Planning | Following, Event::PlanOk) => Following,
        (Planning | Following, Event::PlanFailed(r)) => Aborted(r),
        (Following, Event::Reached) => Succeeded,
        (Planning | Following | Blocked | Acting, Event::GaveUp(r)) => Aborted(r),
        (Following, Event::Blocked) => Blocked,
        (Blocked, Event::PathCleared | Event::Decided(Choice::Reroute)) => Following,
        (Blocked, Event::Decided(Choice::Act)) => Acting,
        (Blocked, Event::GoalResumed { replan: false }) => Following,
        (Blocked, Event::GoalResumed { replan: true }) => Planning,
        // Wait and ask stay blocked; push and pick are composed of moves, not executed whole.
        (Blocked, Event::Decided(_)) => Blocked,
        (Acting, Event::ActEnded) => Blocked,
        (Idle | Succeeded, Event::Deliver) => Acting,
        (Acting, Event::Delivered) => Idle,
        (Idle | Succeeded | Aborted(_) | Canceled, Event::Move) => Acting,
        (Acting, Event::MoveEnded) => Idle,
        (s, _) => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use NavState::*;

    #[test]
    fn a_goal_runs_planning_following_succeeded() {
        let s = next(Idle, Event::Goal);
        assert_eq!(s, Planning);
        assert_eq!(
            next(s, Event::Reached),
            Planning,
            "no success before a plan"
        );
        let s = next(s, Event::PlanOk);
        assert_eq!(s, Following);
        assert_eq!(
            next(s, Event::PlanOk),
            Following,
            "a replan keeps following"
        );
        assert_eq!(next(s, Event::Reached), Succeeded);
    }

    #[test]
    fn a_cancel_ends_an_active_goal_and_nothing_else() {
        assert_eq!(next(Planning, Event::Cancel), Canceled);
        assert_eq!(next(Following, Event::Cancel), Canceled);
        assert_eq!(next(Idle, Event::Cancel), Idle);
        assert_eq!(next(Succeeded, Event::Cancel), Succeeded);
        let aborted = Aborted(AbortReason::NoPath);
        assert_eq!(next(aborted, Event::Cancel), aborted);
    }

    #[test]
    fn a_new_goal_preempts_from_every_state() {
        for s in [
            Idle,
            Planning,
            Following,
            Succeeded,
            Canceled,
            Aborted(AbortReason::Blocked),
        ] {
            assert_eq!(next(s, Event::Goal), Planning, "from {s:?}");
        }
    }

    #[test]
    fn failures_abort_only_an_active_goal() {
        let r = AbortReason::NoPath;
        assert_eq!(next(Planning, Event::PlanFailed(r)), Aborted(r));
        assert_eq!(next(Following, Event::PlanFailed(r)), Aborted(r));
        assert_eq!(
            next(Canceled, Event::PlanFailed(r)),
            Canceled,
            "a late plan is moot"
        );
        assert_eq!(next(Succeeded, Event::PlanOk), Succeeded);
        assert_eq!(
            next(Following, Event::GaveUp(AbortReason::Blocked)),
            Aborted(AbortReason::Blocked)
        );
        assert_eq!(
            next(Idle, Event::Rejected(AbortReason::BadFrame)),
            Aborted(AbortReason::BadFrame)
        );
    }

    #[test]
    fn a_pause_holds_the_goal_until_a_resume_a_new_goal_or_a_cancel() {
        assert_eq!(next(Following, Event::Pause), PausedTeleop);
        assert_eq!(next(Planning, Event::Pause), PausedTeleop);
        assert_eq!(next(Idle, Event::Pause), Idle);
        assert_eq!(next(Succeeded, Event::Pause), Succeeded);
        // Nothing but the three ends a pause: no plan, no success, no give-up.
        for e in [
            Event::PlanOk,
            Event::Reached,
            Event::PlanFailed(AbortReason::NoPath),
            Event::GaveUp(AbortReason::Blocked),
            Event::Pause,
        ] {
            assert_eq!(next(PausedTeleop, e), PausedTeleop, "{e:?}");
        }
        assert_eq!(
            next(PausedTeleop, Event::Resume { has_plan: true }),
            Following
        );
        assert_eq!(
            next(PausedTeleop, Event::Resume { has_plan: false }),
            Planning
        );
        assert_eq!(next(PausedTeleop, Event::Goal), Planning);
        assert_eq!(next(PausedTeleop, Event::Cancel), Canceled);
        assert_eq!(next(Following, Event::Resume { has_plan: true }), Following);
        assert!(PausedTeleop.holds_goal() && !PausedTeleop.is_active());
    }

    #[test]
    fn the_wire_codes_round_trip() {
        for s in [
            Idle,
            Planning,
            Following,
            Succeeded,
            Canceled,
            Aborted(AbortReason::PlanTimeout),
            Aborted(AbortReason::GuardHeld),
            Aborted(AbortReason::NoProgress),
            Aborted(AbortReason::GivenUp),
            PausedTeleop,
            Blocked,
            Acting,
        ] {
            let (a, b) = s.code();
            assert_eq!(NavState::from_code(a, b), Some(s));
        }
        assert_eq!(Aborted(AbortReason::BadFrame).code(), (4, 1));
        assert_eq!(Blocked.code(), (7, 0));
        assert_eq!(NavState::from_code(4, 0), None);
        assert_eq!(Acting.code(), (8, 0));
        assert_eq!(NavState::from_code(9, 0), None);
        for c in 1..=8 {
            assert_eq!(Choice::from_code(c).map(|x| x as u8), Some(c));
        }
        assert_eq!(Choice::from_code(0), None);
        assert_eq!(Choice::from_code(9), None);
    }

    /// The codes are the wire's: the keep-out ones appended, nothing renumbered, and every
    /// planner failure maps to the abort of the same name (codes 1 to 6, frozen).
    #[test]
    fn the_keepout_codes_are_appended_and_every_plan_error_maps() {
        let pinned = [
            (AbortReason::BadFrame, 1),
            (AbortReason::NoPath, 2),
            (AbortReason::GoalInLethal, 3),
            (AbortReason::StartInLethal, 4),
            (AbortReason::OffGrid, 5),
            (AbortReason::Blocked, 6),
            (AbortReason::PlanTimeout, 7),
            (AbortReason::GuardHeld, 8),
            (AbortReason::NoProgress, 9),
            (AbortReason::GivenUp, 10),
            (AbortReason::TurnBlocked, 11),
            (AbortReason::GoalInKeepout, 12),
            (AbortReason::StartInKeepout, 13),
            (AbortReason::RouteBlockedByKeepout, 14),
        ];
        for (r, c) in pinned {
            assert_eq!(r as u8, c);
            assert_eq!(AbortReason::from_code(c), Some(r));
            assert_eq!(NavState::from_code(4, c), Some(Aborted(r)));
            assert_eq!(r.is_keepout(), c >= 12, "{r:?}");
        }
        assert_eq!(AbortReason::from_code(15), None);
        let maps = [
            (PlanError::StartOffGrid, AbortReason::OffGrid),
            (PlanError::GoalOffGrid, AbortReason::OffGrid),
            (PlanError::StartInLethal, AbortReason::StartInLethal),
            (PlanError::GoalInLethal, AbortReason::GoalInLethal),
            (PlanError::NoPath, AbortReason::NoPath),
            (PlanError::TurnBlocked, AbortReason::TurnBlocked),
            (PlanError::GoalInKeepout, AbortReason::GoalInKeepout),
            (PlanError::StartInKeepout, AbortReason::StartInKeepout),
            (
                PlanError::RouteBlockedByKeepout,
                AbortReason::RouteBlockedByKeepout,
            ),
        ];
        for (e, r) in maps {
            assert_eq!(AbortReason::of_plan(e), r);
            assert_eq!(e.is_keepout(), r.is_keepout());
        }
    }

    #[test]
    fn a_blocked_goal_resumes_on_a_clear_path_or_a_reroute_and_holds_on_wait() {
        let s = next(Following, Event::Blocked);
        assert_eq!(s, Blocked);
        assert!(Blocked.is_active() && Blocked.holds_goal());
        assert_eq!(
            next(Planning, Event::Blocked),
            Planning,
            "no path to block yet"
        );
        assert_eq!(next(Blocked, Event::PathCleared), Following);
        assert_eq!(next(Blocked, Event::Decided(Choice::Reroute)), Following);
        for c in [
            Choice::Wait,
            Choice::AskHuman,
            Choice::Push,
            Choice::PickPlace,
        ] {
            assert_eq!(next(Blocked, Event::Decided(c)), Blocked, "{c:?}");
        }
        assert_eq!(next(Following, Event::Decided(Choice::Reroute)), Following);
        assert_eq!(
            next(Blocked, Event::GaveUp(AbortReason::Blocked)),
            Aborted(AbortReason::Blocked)
        );
        // A plan is not adopted by the machine while blocked: the caller decides that.
        assert_eq!(next(Blocked, Event::PlanOk), Blocked);
        assert_eq!(next(Blocked, Event::Cancel), Canceled);
        assert_eq!(next(Blocked, Event::Goal), Planning);
        assert_eq!(next(Blocked, Event::Pause), PausedTeleop);
        assert_eq!(next(Blocked, Event::Reached), Blocked);
    }

    #[test]
    fn a_move_runs_from_blocked_and_ends_blocked_and_only_a_decision_resumes_the_goal() {
        let s = next(Blocked, Event::Decided(Choice::Act));
        assert_eq!(s, Acting);
        assert!(Acting.is_active() && Acting.holds_goal());
        assert_eq!(next(Following, Event::Decided(Choice::Act)), Following);
        assert_eq!(next(Acting, Event::ActEnded), Blocked);
        assert_eq!(next(Blocked, Event::ActEnded), Blocked);
        assert_eq!(next(Acting, Event::Cancel), Canceled);
        assert_eq!(next(Acting, Event::Pause), PausedTeleop);
        assert_eq!(next(Acting, Event::Goal), Planning);
        assert_eq!(
            next(Acting, Event::GaveUp(AbortReason::Blocked)),
            Aborted(AbortReason::Blocked)
        );
        // Nothing the follower, the planner or another decision says moves an act along.
        for e in [
            Event::PlanOk,
            Event::Reached,
            Event::Blocked,
            Event::PathCleared,
            Event::Decided(Choice::Reroute),
            Event::Decided(Choice::Act),
            Event::GoalResumed { replan: true },
        ] {
            assert_eq!(next(Acting, e), Acting, "{e:?}");
        }
        assert_eq!(
            next(Blocked, Event::GoalResumed { replan: false }),
            Following
        );
        assert_eq!(next(Blocked, Event::GoalResumed { replan: true }), Planning);
        assert_eq!(
            next(Following, Event::GoalResumed { replan: true }),
            Following
        );
        assert_eq!(next(Blocked, Event::Decided(Choice::ResumeGoal)), Blocked);
    }

    #[test]
    fn a_dwell_runs_only_from_a_finished_goal_and_ends_idle() {
        assert_eq!(next(Succeeded, Event::Deliver), Acting);
        assert_eq!(next(Idle, Event::Deliver), Acting);
        for s in [Planning, Following, Blocked, PausedTeleop, Canceled] {
            assert_eq!(next(s, Event::Deliver), s, "{s:?}");
        }
        assert_eq!(next(Acting, Event::Delivered), Idle);
        assert_eq!(next(Succeeded, Event::Delivered), Succeeded);
        assert_eq!(next(Acting, Event::Goal), Planning);
    }

    /// After a restart or a failed plan nothing held a goal and nothing could move the base.
    #[test]
    fn a_standalone_move_runs_only_with_no_goal_held_and_ends_idle() {
        for s in [Idle, Succeeded, Aborted(AbortReason::NoPath), Canceled] {
            assert_eq!(next(s, Event::Move), Acting, "{s:?}");
        }
        for s in [Planning, Following, Blocked, PausedTeleop, Acting] {
            assert_eq!(next(s, Event::Move), s, "{s:?}");
        }
        assert_eq!(next(Acting, Event::MoveEnded), Idle);
        for s in [Idle, Blocked, Following, Succeeded] {
            assert_eq!(next(s, Event::MoveEnded), s, "{s:?}");
        }
        // Preempted as any act is.
        assert_eq!(next(Acting, Event::Goal), Planning);
        assert_eq!(next(Acting, Event::Cancel), Canceled);
    }
}
