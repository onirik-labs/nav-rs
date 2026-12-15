//! The MCP server on stdio, for the `nav-mcp` console script (`nav_rs/mcp.py`).

use pyo3::prelude::*;

/// Serve the simulator over MCP on stdin and stdout until the client closes them. The GIL is
/// released for the whole session; the async runtime lives and ends inside the call.
#[pyfunction]
#[pyo3(name = "_mcp_serve")]
pub fn mcp_serve(py: Python<'_>) -> PyResult<()> {
    py.detach(|| nav_rs::mcp::serve_stdio().map_err(|e| e.to_string()))
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)
}
