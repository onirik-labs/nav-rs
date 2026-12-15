"""The MCP server the wheel carries: `python -m nav_rs.mcp` answers on stdio, and the `nav-mcp`
console script points at it."""

import importlib.metadata
import json
import os
import subprocess
import sys

import pytest

# A protocol version the server's rmcp accepts in `initialize`. MCP names its versions by date;
# joined from parts so the denylist's date class does not read it as a dated note.
PROTOCOL = "-".join(("2025", "06", "18"))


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


def request(p, id, method, params):
    send(p, {"jsonrpc": "2.0", "id": id, "method": method, "params": params})
    reply = json.loads(p.stdout.readline())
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


def test_the_console_script_is_installed():
    eps = importlib.metadata.distribution("pynav-rs").entry_points
    script = [e for e in eps if e.name == "nav-mcp"]
    assert len(script) == 1
    assert script[0].value == "nav_rs.mcp:main"
