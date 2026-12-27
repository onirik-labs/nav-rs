#![doc = include_str!("../README.md")]
//!
//! ## API map
//!
//! A navigation stack as plain functions and small state machines, with no middleware and no
//! I/O: grid -> [`costmap`] -> [`planner`] -> [`controller`] ([`follow`],
//! [`follow_legs`], [`follow_curve`] or [`mppi`]) -> [`guard`]
//! -> [`mux`] -> base. The caller owns timing and transport; everything that can be wrong about
//! WHERE the robot goes is here and unit-tested.
//!
//! Around that loop: [`mod@denoise`] and [`zones`] edit the grid before it is costed, [`state`] is
//! the goal state machine, [`behaviors`] one guarded relative move, [`blocked`] the reasoning
//! about what blocks a path, [`explore`] frontiers, whole explorations and grid queries, and
//! [`sim`] a kinematic closed loop over all of it. [`gap`] steers a leg through a gap by what the
//! sensors see now.
//!
//! At the root are the types every module shares: the SE(2) [`Pose2`], the body [`Twist2`],
//! [`wrap_pi`], the row-major [`Grid`] and the grid cell encoding in [`cells`].
//!
//! Frames: every pose, path and grid is in nav's one frame, `odom` or `world` (x forward at start,
//! y left, yaw CCW). Grids are row-major with cell `(0, 0)`'s lower-left corner at `origin`,
//! `nav_msgs/OccupancyGrid`'s convention.
//!
//! Features: `parallel` (default) lets MPPI score rollouts on helper threads; without it every
//! solve runs on the caller's thread and decides the same. `serde` derives `Serialize` and
//! `Deserialize` on the parameter types and on `Pose2`, `Twist2` and `Grid`. `mcp` adds the
//! [`mcp`] module and the `nav-mcp` binary: an MCP server on stdio over the simulator.

pub mod behaviors;
pub mod blocked;
pub mod cells;
pub mod controller;
pub mod costmap;
pub mod denoise;
pub mod explore;
pub mod follow;
pub mod follow_curve;
pub mod follow_legs;
pub mod footprint;
pub mod gap;
pub mod goals;
pub mod guard;
pub mod localize;
pub mod mapping;
#[cfg(feature = "mcp")]
pub mod mcp;
pub mod mppi;
pub mod mux;
pub mod navigator;
pub mod planner;
pub mod sim;
pub mod state;
pub mod zones;

mod check;
mod grid;
mod pose;

pub use denoise::denoise;
pub use grid::Grid;
pub use pose::{Pose2, Twist2, wrap_pi};

/// Wrap an angle to `(-pi, pi]`: [`wrap_pi`] under the short name the modules call it by.
pub use pose::wrap_pi as wrap;

#[cfg(test)]
mod test_support;
