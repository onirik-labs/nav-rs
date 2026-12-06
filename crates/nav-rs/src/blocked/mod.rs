//! Reasoning about a blocked path, with no middleware and no I/O: what blocks the path, what that
//! object affords, which options (reroute, push, pick and place) are feasible and how a person
//! moves. The grid, costmap and planner it reasons over are this crate's.

pub mod blocker;
pub mod options;
pub mod person;
