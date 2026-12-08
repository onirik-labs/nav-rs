#![doc = include_str!("../README.md")]
//!
//! ## API map
//!
//! A navigation stack as plain functions and small state machines, with no middleware and no
//! I/O: grid -> [`costmap`] -> [`planner`] -> [`controller`] ([`follow`] or [`mppi`]) -> [`guard`]
//! -> [`mux`] -> base. The caller owns timing and transport; everything that can be wrong about
//! WHERE the robot goes is here and unit-tested.
//!
//! Around that loop: [`mod@denoise`] and [`zones`] edit the grid before it is costed, [`state`] is
//! the goal state machine, [`behaviors`] one guarded relative move, [`blocked`] the reasoning
//! about what blocks a path, [`explore`] frontiers and grid queries, and [`sim`] a kinematic
//! closed loop over all of it.
//!
//! Frames: every pose, path and grid is in nav's one frame, `odom` or `world` (x forward at start,
//! y left, yaw CCW). Grids are row-major with cell `(0, 0)`'s lower-left corner at `origin`,
//! `nav_msgs/OccupancyGrid`'s convention.
//!
//! Features: `parallel` (default) lets MPPI score rollouts on helper threads; without it every
//! solve runs on the caller's thread and decides the same. `serde` derives `Serialize` and
//! `Deserialize` on the parameter types.

pub mod behaviors;
pub mod blocked;
pub mod controller;
pub mod costmap;
pub mod denoise;
pub mod explore;
pub mod follow;
pub mod footprint;
pub mod goals;
pub mod guard;
pub mod localize;
pub mod mapping;
pub mod mppi;
pub mod mux;
pub mod navigator;
pub mod planner;
pub mod sim;
pub mod state;
pub mod zones;

pub use denoise::denoise;
pub use nav_core::{Grid, Pose2};

/// Wrap an angle to `(-pi, pi]`: `nav_core`'s, so every crate shares one cut.
pub use nav_core::wrap_pi as wrap;

#[cfg(test)]
mod test_support;
