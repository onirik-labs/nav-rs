//! `nav-mcp`: the nav-rs stack as an MCP server on stdio, over its kinematic simulator.
//!
//! stdout is the transport: nothing else may write to it.

use nav_mcp::backend::SimBackend;
use nav_mcp::maps;
use nav_mcp::server::Server;
use rmcp::ServiceExt;
use rmcp::transport::stdio;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (map, start) = maps::synthetic("empty").ok_or("the empty room is built in")?;
    let service = Server::new(SimBackend::new(map, start)?)
        .serve(stdio())
        .await?;
    service.waiting().await?;
    Ok(())
}
