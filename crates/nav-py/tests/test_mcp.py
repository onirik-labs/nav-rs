"""The MCP server the wheel carries: `python -m nav_rs.mcp` answers on stdio, and the `nav-mcp`
console script points at it."""

import importlib.metadata
import json
import os
import queue
import subprocess
import sys
import threading
import time

import pytest

# A protocol version the server's rmcp accepts in `initialize`. MCP names its versions by date;
# scripts/denylist.sh allows this one line.
PROTOCOL = "2025-06-18"
# How long a request waits for its reply.
READ_S = 30.0


@pytest.fixture
def server():
    env = {k: v for k, v in os.environ.items() if k != "NAV_MCP_DATA_DIR"}
    p = subprocess.Popen(
        [sys.executable, "-m", "nav_rs.mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
        text=True,
    )
    yield p
    if p.poll() is None:
        p.kill()
        p.wait()


def send(p, msg):
    p.stdin.write(json.dumps(msg) + "\n")
    p.stdin.flush()


def read_line(p):
    """The server's next stdout line, or a test failure after `READ_S` s: a server that hangs
    fails the test instead of stalling the suite. A thread reads, since `readline` has no
    timeout."""
    if not hasattr(p, "lines"):
        p.lines = queue.Queue()

        def pump():
            for line in p.stdout:
                p.lines.put(line)
            p.lines.put("")

        threading.Thread(target=pump, daemon=True).start()
    try:
        return p.lines.get(timeout=READ_S)
    except queue.Empty:
        pytest.fail(f"no reply from the server within {READ_S} s")


def request(p, id, method, params):
    send(p, {"jsonrpc": "2.0", "id": id, "method": method, "params": params})
    reply = json.loads(read_line(p))
    assert reply["id"] == id, reply
    return reply


def initialize(p):
    reply = request(
        p,
        1,
        "initialize",
        {
            "protocolVersion": PROTOCOL,
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "0"},
        },
    )
    send(p, {"jsonrpc": "2.0", "method": "notifications/initialized"})
    return reply["result"]


def test_the_server_lists_its_tools_and_exits_when_stdin_closes(server):
    info = initialize(server)
    assert info["serverInfo"]["name"] == "nav-mcp"
    tools = request(server, 2, "tools/list", {})["result"]["tools"]
    assert len(tools) == 27
    server.stdin.close()
    assert server.wait(timeout=30) == 0


def test_the_file_tools_are_off_without_a_data_dir(server):
    initialize(server)
    reply = request(
        server, 2, "tools/call", {"name": "places_save", "arguments": {"path": "p.json"}}
    )
    result = reply["result"]
    assert result["isError"] is True
    assert "NAV_MCP_DATA_DIR" in result["content"][0]["text"]


def test_a_server_that_never_answers_fails_the_request_instead_of_hanging(monkeypatch):
    monkeypatch.setitem(globals(), "READ_S", 1.0)
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        t0 = time.monotonic()
        with pytest.raises(pytest.fail.Exception, match="no reply"):
            request(p, 1, "ping", {})
        assert time.monotonic() - t0 < 10.0
    finally:
        p.kill()
        p.wait()


def test_the_console_script_is_installed():
    eps = importlib.metadata.distribution("pynav-rs").entry_points
    script = [e for e in eps if e.name == "nav-mcp"]
    assert len(script) == 1
    assert script[0].value == "nav_rs.mcp:main"
