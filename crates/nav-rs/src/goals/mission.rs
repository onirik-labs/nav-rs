//! Goals in sequence: a pure sequencer over [`NavState`]. It never drives; each tick it reads
//! the navigation state and says what the host must do next ([`MissionCmd`]): set the next
//! goal, cancel the one running, or nothing. A leg that fails is tried again (not one a decision
//! gave up, [`AbortReason::GivenUp`]), then the mission stops or skips it; a leg reached may be
//! dwelt at before the next.

use crate::Pose2;
use crate::state::{AbortReason, NavState};

/// What happens when a leg fails with no tries left.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum OnFailure {
    /// The mission ends, failed at that leg.
    #[default]
    Stop,
    /// The mission goes on with the next leg.
    Skip,
}

/// The mission's knobs.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct MissionParams {
    /// A leg not ended by then is canceled and counted failed, s. Time paused by an operator
    /// does not count.
    pub leg_timeout_s: f64,
    /// More tries per leg after the first. A leg a decision gave up is not tried again.
    pub retries: u32,
    pub on_failure: OnFailure,
}

impl Default for MissionParams {
    fn default() -> Self {
        Self {
            leg_timeout_s: 120.0,
            retries: 1,
            on_failure: OnFailure::Stop,
        }
    }
}

impl MissionParams {
    /// Refuse a set the mission cannot run.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.leg_timeout_s.is_finite() && self.leg_timeout_s > 0.0) {
            return Err(format!(
                "leg_timeout_s {} must be finite and > 0",
                self.leg_timeout_s
            ));
        }
        Ok(())
    }
}

/// One goal of the sequence, and how long to rest there once reached.
#[derive(Clone, Debug, PartialEq)]
pub struct Leg {
    pub label: String,
    pub goal: Pose2,
    /// Seconds at rest after the goal is reached, before the next leg.
    pub dwell_s: f64,
}

/// How a leg ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LegEnd {
    Reached,
    Aborted(AbortReason),
    /// Not ended within [`MissionParams::leg_timeout_s`]: canceled by the mission.
    TimedOut,
    /// Canceled by someone else.
    Canceled,
}

/// A leg's outcome, after `tries` tries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegRecord {
    pub leg: usize,
    pub tries: u32,
    pub end: LegEnd,
}

/// Where the mission is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MissionPhase {
    /// Not started.
    Idle,
    Driving {
        leg: usize,
    },
    /// At rest at a reached leg.
    Dwelling {
        leg: usize,
    },
    /// Every leg ended.
    Done,
    /// A leg failed with no tries left under [`OnFailure::Stop`].
    Failed {
        leg: usize,
    },
    Canceled,
}

/// What the host must do before the next [`Mission::tick`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum MissionCmd {
    None,
    /// Set this goal.
    Goto(Pose2),
    /// Cancel the goal running.
    Cancel,
}

/// The sequencer. See the [module](self).
#[derive(Clone, Debug)]
pub struct Mission {
    legs: Vec<Leg>,
    params: MissionParams,
    phase: MissionPhase,
    records: Vec<LegRecord>,
    tries: u32,
    leg_since_ns: u64,
    paused_ns: u64,
    paused_since_ns: Option<u64>,
    dwell_until_ns: u64,
    /// The mission canceled the leg for its timeout and waits for the goal to end.
    timing_out: bool,
    /// The state the last `Goto` was given on: a host that has not applied it yet still
    /// reports it.
    sent_on: Option<NavState>,
}

impl Mission {
    /// At least one leg, every goal finite, every dwell finite and `>= 0`.
    pub fn new(legs: Vec<Leg>, params: MissionParams) -> Result<Self, String> {
        params.validate()?;
        if legs.is_empty() {
            return Err("a mission needs at least one leg".into());
        }
        for (i, l) in legs.iter().enumerate() {
            let g = l.goal;
            if !(g.x_m.is_finite() && g.y_m.is_finite() && g.theta_rad.is_finite()) {
                return Err(format!(
                    "leg {i} ({}) has a goal that is not finite",
                    l.label
                ));
            }
            if !(l.dwell_s.is_finite() && l.dwell_s >= 0.0) {
                return Err(format!(
                    "leg {i} ({}) dwell_s must be finite and >= 0",
                    l.label
                ));
            }
        }
        Ok(Self {
            legs,
            params,
            phase: MissionPhase::Idle,
            records: Vec::new(),
            tries: 0,
            leg_since_ns: 0,
            paused_ns: 0,
            paused_since_ns: None,
            dwell_until_ns: 0,
            timing_out: false,
            sent_on: None,
        })
    }

    pub fn legs(&self) -> &[Leg] {
        &self.legs
    }

    pub fn phase(&self) -> MissionPhase {
        self.phase
    }

    /// Each leg that ended, in order.
    pub fn records(&self) -> &[LegRecord] {
        &self.records
    }

    pub fn params(&self) -> &MissionParams {
        &self.params
    }

    /// Start with the first leg. `None` when already started.
    pub fn start(&mut self, now_ns: u64) -> MissionCmd {
        if self.phase != MissionPhase::Idle {
            return MissionCmd::None;
        }
        self.sent_on = None;
        self.drive(0, now_ns)
    }

    /// One step. `state` is the navigation state AFTER the host applied the last command.
    #[must_use]
    pub fn tick(&mut self, state: NavState, now_ns: u64) -> MissionCmd {
        let cmd = self.advance(state, now_ns);
        self.sent_on = matches!(cmd, MissionCmd::Goto(_)).then_some(state);
        cmd
    }

    /// Cancel the mission: [`MissionCmd::Cancel`] when a leg is being driven.
    pub fn cancel(&mut self) -> MissionCmd {
        let driving = matches!(self.phase, MissionPhase::Driving { .. });
        if matches!(
            self.phase,
            MissionPhase::Idle | MissionPhase::Driving { .. } | MissionPhase::Dwelling { .. }
        ) {
            self.phase = MissionPhase::Canceled;
        }
        if driving {
            MissionCmd::Cancel
        } else {
            MissionCmd::None
        }
    }

    fn advance(&mut self, state: NavState, now: u64) -> MissionCmd {
        match self.phase {
            MissionPhase::Dwelling { leg } => {
                if now >= self.dwell_until_ns {
                    self.after(leg, now)
                } else {
                    MissionCmd::None
                }
            }
            MissionPhase::Driving { leg } => self.driving(leg, state, now),
            _ => MissionCmd::None,
        }
    }

    fn driving(&mut self, leg: usize, state: NavState, now: u64) -> MissionCmd {
        // A goal just sent, the host still reporting the state it was sent on: not applied yet.
        if self.sent_on == Some(state) && !state.is_active() {
            return MissionCmd::None;
        }
        // Operator time does not count toward the leg's timeout.
        if state == NavState::PausedTeleop {
            self.paused_since_ns.get_or_insert(now);
            return MissionCmd::None;
        }
        if let Some(t) = self.paused_since_ns.take() {
            self.paused_ns = self.paused_ns.saturating_add(now.saturating_sub(t));
        }
        if self.timing_out {
            if state.is_active() {
                return MissionCmd::None;
            }
            self.timing_out = false;
            return self.failed(leg, LegEnd::TimedOut, now);
        }
        match state {
            NavState::Succeeded => {
                self.records.push(LegRecord {
                    leg,
                    tries: self.tries,
                    end: LegEnd::Reached,
                });
                let dwell = self.legs[leg].dwell_s;
                if dwell > 0.0 {
                    self.phase = MissionPhase::Dwelling { leg };
                    self.dwell_until_ns = now.saturating_add((dwell * 1e9).round() as u64);
                    MissionCmd::None
                } else {
                    self.after(leg, now)
                }
            }
            NavState::Aborted(r) => self.failed(leg, LegEnd::Aborted(r), now),
            NavState::Canceled | NavState::Idle => {
                self.records.push(LegRecord {
                    leg,
                    tries: self.tries,
                    end: LegEnd::Canceled,
                });
                self.phase = MissionPhase::Canceled;
                MissionCmd::None
            }
            _ => {
                let driven = now
                    .saturating_sub(self.leg_since_ns)
                    .saturating_sub(self.paused_ns);
                if driven as f64 * 1e-9 >= self.params.leg_timeout_s {
                    self.timing_out = true;
                    MissionCmd::Cancel
                } else {
                    MissionCmd::None
                }
            }
        }
    }

    /// Leg `leg` failed with `end`: again, or record it and stop or skip. A leg a decision gave
    /// up ([`AbortReason::GivenUp`]) is not tried again: whoever decided judged it unreachable.
    fn failed(&mut self, leg: usize, end: LegEnd, now: u64) -> MissionCmd {
        let given_up = end == LegEnd::Aborted(AbortReason::GivenUp);
        if !given_up && self.tries <= self.params.retries {
            self.tries += 1;
            self.leg_since_ns = now;
            self.paused_ns = 0;
            return MissionCmd::Goto(self.legs[leg].goal);
        }
        self.records.push(LegRecord {
            leg,
            tries: self.tries,
            end,
        });
        match self.params.on_failure {
            OnFailure::Stop => {
                self.phase = MissionPhase::Failed { leg };
                MissionCmd::None
            }
            OnFailure::Skip => self.after(leg, now),
        }
    }

    /// The leg after `leg`, or done.
    fn after(&mut self, leg: usize, now: u64) -> MissionCmd {
        if leg + 1 < self.legs.len() {
            self.drive(leg + 1, now)
        } else {
            self.phase = MissionPhase::Done;
            MissionCmd::None
        }
    }

    fn drive(&mut self, leg: usize, now: u64) -> MissionCmd {
        self.phase = MissionPhase::Driving { leg };
        self.tries = 1;
        self.leg_since_ns = now;
        self.paused_ns = 0;
        self.paused_since_ns = None;
        self.timing_out = false;
        MissionCmd::Goto(self.legs[leg].goal)
    }
}
