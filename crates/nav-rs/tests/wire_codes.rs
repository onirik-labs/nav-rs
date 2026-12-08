//! Every wire code, decoded and encoded again. A `match` on a `#[non_exhaustive]` enum needs a
//! wildcard arm, and a wildcard hides a forgotten variant: these tests walk every byte instead,
//! so a variant added without its code, or a code renumbered, turns them red.

use nav_rs::blocked::options::Infeasible;
use nav_rs::planner::PlanError;
use nav_rs::state::{AbortReason, Choice, NavState};

/// The bytes `from_code` accepts, walking all 256.
fn accepted(decode: impl Fn(u8) -> Option<u8>) -> Vec<u8> {
    (0..=255u8)
        .filter(|&c| match decode(c) {
            Some(back) => {
                assert_eq!(
                    back, c,
                    "code {c} decodes to a value that encodes as {back}"
                );
                true
            }
            None => false,
        })
        .collect()
}

#[test]
fn abort_reasons_round_trip_on_exactly_their_codes() {
    let codes = accepted(|c| AbortReason::from_code(c).map(|r| r as u8));
    assert_eq!(codes, (1..=14).collect::<Vec<u8>>());
    assert_eq!(AbortReason::from_code(15), None);
    for c in codes {
        let r = AbortReason::from_code(c).unwrap();
        assert_eq!(NavState::Aborted(r).code(), (4, c));
        assert_eq!(NavState::from_code(4, c), Some(NavState::Aborted(r)));
    }
}

#[test]
fn plan_errors_round_trip_on_exactly_their_codes() {
    let codes = accepted(|c| PlanError::from_code(c).map(|e| e as u8));
    assert_eq!(codes, (1..=9).collect::<Vec<u8>>());
}

#[test]
fn choices_round_trip_on_exactly_their_codes() {
    let codes = accepted(|c| Choice::from_code(c).map(|x| x as u8));
    assert_eq!(codes, (1..=8).collect::<Vec<u8>>());
}

#[test]
fn infeasible_reasons_round_trip_on_exactly_their_codes() {
    let codes = accepted(|c| Infeasible::from_code(c).map(|x| x as u8));
    assert_eq!(codes, (1..=8).collect::<Vec<u8>>());
}

#[test]
fn nav_states_round_trip_on_exactly_their_codes() {
    // The reason byte is read only for an abort.
    let states = accepted(|c| NavState::from_code(c, 1).map(|s| s.code().0));
    assert_eq!(states, (0..=8).collect::<Vec<u8>>());
    for state in states.into_iter().filter(|&s| s != 4) {
        let s = NavState::from_code(state, 0).unwrap();
        assert_eq!(s.code(), (state, 0), "{s:?}");
    }
    let reasons = accepted(|r| NavState::from_code(4, r).map(|s| s.code().1));
    assert_eq!(reasons, (1..=14).collect::<Vec<u8>>());
}
