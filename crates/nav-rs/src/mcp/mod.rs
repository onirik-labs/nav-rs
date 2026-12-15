#![doc = include_str!("../../MCP.md")]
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

/// Serve the simulator over MCP on this process's stdin and stdout until the client closes
/// them. Starts on the `empty` room; the file tools are on only when `NAV_MCP_DATA_DIR`
/// names a directory. stdout is the transport: nothing else may write to it.
pub fn serve_stdio() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use rmcp::ServiceExt;
    let (map, start) = maps::synthetic("empty").ok_or("the empty room is built in")?;
    let mut server = server::Server::new(backend::SimBackend::new(map, start)?);
    // The file tools stay off unless a directory is given: an agent names files in it, never paths.
    if let Some(dir) = std::env::var_os("NAV_MCP_DATA_DIR") {
        server = server.with_data_dir(dir);
    }
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async {
            let service = server.serve(rmcp::transport::stdio()).await?;
            service.waiting().await?;
            Ok(())
        })
}
