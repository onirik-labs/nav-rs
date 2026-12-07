#![doc = include_str!("../README.md")]
//!
//! ## API map
//!
//! An MCP server over the nav-rs stack: tools to load a map, plan and preview goals, send the
//! base to a pose and run the simulator until it gets there. See [`server::Server`].
//!
//! The server talks to a [`backend::NavBackend`], which has no velocity command: the base moves
//! only toward a goal the stack plans, and the guard judges every twist on the way.

pub mod backend;
pub mod maps;
pub mod server;
pub mod view;
