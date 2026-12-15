"""The nav-rs MCP server on stdio: the same server as the Rust `nav-mcp` binary, from this wheel.

`nav-mcp` (the console script) or `python -m nav_rs.mcp` runs it. stdout is the transport:
nothing else may write to it while it runs. The file tools are on only when `NAV_MCP_DATA_DIR`
names a directory.
"""

import signal
import sys
import threading

from . import _nav_rs


def serve():
    """Serve until the client closes stdin. Raises `RuntimeError` when the extension was built
    without the `mcp` feature. Called from the main thread, Ctrl-C ends the process while the
    server runs; the caller's SIGINT handler is back when it returns."""
    run = getattr(_nav_rs, "_mcp_serve", None)
    if run is None:
        raise RuntimeError(
            "this build of pynav-rs has no MCP server: build it with the `mcp` feature"
        )
    # Anything Python buffered must reach the client before the server owns the stream.
    sys.stdout.flush()
    # No Python code runs while the server does, so Python's SIGINT handler would wait for the
    # client to leave: the default action ends the process on Ctrl-C. Only the main thread may
    # set a handler.
    if threading.current_thread() is not threading.main_thread():
        run()
        return
    previous = signal.signal(signal.SIGINT, signal.SIG_DFL)
    try:
        run()
    finally:
        # None: the handler was not set from Python, and cannot be put back from it.
        if previous is not None:
            signal.signal(signal.SIGINT, previous)


def main():
    try:
        serve()
    except RuntimeError as e:
        sys.exit(f"nav-mcp: {e}")


if __name__ == "__main__":
    main()
