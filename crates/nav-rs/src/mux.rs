//! Who drives the wheels: ONE owner rule, `select`, and the tick that applies it. Estop beats a
//! fresh operator stick, which beats autonomy, which beats nobody.
//!
//! What goes out: the owner's command only on a tick it ARRIVED (the wheels hold the last one
//! and their deadman ages it), one explicit zero when the owner changes, and nothing otherwise.
//! An empty tick emitting a stale twist would re-arm the deadman with an old command.

/// Who owns the base this tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Owner {
    #[default]
    None,
    Nav,
    Teleop,
    Estop,
}

impl Owner {
    /// An operator holds the base: an autonomous goal must pause, not wait to drive again.
    pub fn is_operator(self) -> bool {
        matches!(self, Self::Teleop | Self::Estop)
    }
}

/// The owner rule. Ages are ms since that source last spoke, `None` for never.
pub fn select(
    estop: bool,
    teleop_age_ms: Option<u64>,
    nav_age_ms: Option<u64>,
    autonomy_enabled: bool,
    holds: &Holds,
) -> Owner {
    if estop {
        Owner::Estop
    } else if teleop_age_ms.is_some_and(|a| a <= holds.teleop_hold_ms) {
        Owner::Teleop
    } else if autonomy_enabled && nav_age_ms.is_some_and(|a| a <= holds.nav_hold_ms) {
        Owner::Nav
    } else {
        Owner::None
    }
}

/// How long a source keeps the base after it last spoke.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct Holds {
    /// The operator keeps the base this long after their last stick sample, so nav cannot
    /// sneak in between two of them.
    pub teleop_hold_ms: u64,
    /// Nav keeps it this long between its control ticks; past it nav has gone quiet.
    pub nav_hold_ms: u64,
}

impl Default for Holds {
    fn default() -> Self {
        Self {
            teleop_hold_ms: 500,
            nav_hold_ms: 200,
        }
    }
}

/// The mux's memory: the owner and when each source last spoke (ns, the caller's clock).
#[derive(Clone, Debug)]
pub struct Mux {
    pub holds: Holds,
    owner: Owner,
    teleop_at: Option<u64>,
    nav_at: Option<u64>,
}

impl Mux {
    pub fn new(holds: Holds) -> Self {
        Self {
            holds,
            owner: Owner::None,
            teleop_at: None,
            nav_at: None,
        }
    }

    pub fn owner(&self) -> Owner {
        self.owner
    }

    /// One tick at `now_ns`: what (if anything) to send, given what arrived. `T` is the twist type.
    #[must_use]
    pub fn tick<T: Copy + Default>(
        &mut self,
        now_ns: u64,
        teleop: Option<T>,
        nav: Option<T>,
        estop: bool,
        autonomy_enabled: bool,
    ) -> Option<T> {
        if teleop.is_some() {
            self.teleop_at = Some(now_ns);
        }
        if nav.is_some() {
            self.nav_at = Some(now_ns);
        }
        let age = |at: Option<u64>| at.map(|t| now_ns.saturating_sub(t) / 1_000_000);
        let owner = select(
            estop,
            age(self.teleop_at),
            age(self.nav_at),
            autonomy_enabled,
            &self.holds,
        );
        if owner != self.owner {
            self.owner = owner;
            return Some(T::default());
        }
        match owner {
            Owner::Teleop => teleop,
            Owner::Nav => nav,
            Owner::Estop | Owner::None => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    #[test]
    fn the_owner_rule_truth_table() {
        let h = Holds::default();
        // (estop, teleop age, nav age, autonomy) -> owner
        type Row = (bool, Option<u64>, Option<u64>, bool, Owner);
        let rows: [Row; 10] = [
            (false, None, None, true, Owner::None),
            (true, Some(0), Some(0), true, Owner::Estop),
            (true, None, None, false, Owner::Estop),
            (false, Some(0), Some(0), true, Owner::Teleop),
            (false, Some(500), Some(0), true, Owner::Teleop),
            (false, Some(501), Some(0), true, Owner::Nav),
            (false, None, Some(200), true, Owner::Nav),
            (false, None, Some(201), true, Owner::None),
            (false, None, Some(0), false, Owner::None),
            (false, Some(501), None, true, Owner::None),
        ];
        for (estop, t, n, auto, want) in rows {
            assert_eq!(
                select(estop, t, n, auto, &h),
                want,
                "{estop} {t:?} {n:?} {auto}"
            );
        }
    }

    #[test]
    fn an_empty_tick_emits_nothing() {
        let mut m = Mux::new(Holds::default());
        assert_eq!(m.tick::<i32>(0, None, None, false, true), None);
        assert_eq!(m.tick::<i32>(5 * MS, None, None, false, true), None);
    }

    #[test]
    fn teleop_goes_out_only_on_the_ticks_it_arrived() {
        let mut m = Mux::new(Holds::default());
        // The first sample changes the owner: one explicit zero, then the stick.
        assert_eq!(m.tick(0, Some(7), None, false, true), Some(0));
        assert_eq!(m.tick(5 * MS, Some(8), None, false, true), Some(8));
        assert_eq!(m.tick(10 * MS, None::<i32>, None, false, true), None);
        assert_eq!(m.owner(), Owner::Teleop);
        // Still within the hold: nav is refused.
        assert_eq!(m.tick(300 * MS, None, Some(3), false, true), None);
        // Past the hold, with nav fresh: a zero on the handover, then nav.
        assert_eq!(m.tick(506 * MS, None, Some(3), false, true), Some(0));
        assert_eq!(m.owner(), Owner::Nav);
        assert_eq!(m.tick(556 * MS, None, Some(4), false, true), Some(4));
        assert_eq!(m.tick(560 * MS, None::<i32>, None, false, true), None);
    }

    #[test]
    fn nav_going_quiet_and_an_estop_each_give_one_zero() {
        let mut m = Mux::new(Holds::default());
        assert_eq!(m.tick(0, None, Some(1), false, true), Some(0));
        assert_eq!(m.tick(50 * MS, None, Some(2), false, true), Some(2));
        // 201 ms after nav's last word: nobody, once.
        assert_eq!(m.tick(251 * MS, None, None, false, true), Some(0));
        assert_eq!(m.tick(256 * MS, None::<i32>, None, false, true), None);
        assert_eq!(m.tick(300 * MS, None, Some(5), false, true), Some(0));
        assert_eq!(m.tick(305 * MS, Some(9), Some(5), true, true), Some(0));
        assert_eq!(m.owner(), Owner::Estop);
        assert_eq!(m.tick(310 * MS, Some(9), Some(5), true, true), None);
    }

    #[test]
    fn autonomy_off_keeps_nav_off_the_wheels() {
        let mut m = Mux::new(Holds::default());
        assert_eq!(m.tick(0, None, Some(1), false, false), None);
        assert_eq!(m.owner(), Owner::None);
    }
}
