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
    let mut server = Server::new(SimBackend::new(map, start)?);
    // The file tools stay off unless a directory is given: an agent names files in it, never paths.
    if let Some(dir) = std::env::var_os("NAV_MCP_DATA_DIR") {
        server = server.with_data_dir(dir);
    }
    let service = server.serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
