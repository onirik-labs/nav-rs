//! `nav-mcp`: the nav-rs stack as an MCP server on stdio, over its kinematic simulator.
//!
//! stdout is the transport: nothing else may write to it.

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    nav_rs::mcp::serve_stdio()
}
