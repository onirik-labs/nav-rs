"""The MCP stanza starts the server from anywhere: the package is never installed, so the stanza
itself must put the demo on the child's path."""

import os
import subprocess

from agentic_sim.server import mcp_config


def test_the_server_module_imports_from_an_unrelated_cwd(tmp_path):
    sim = mcp_config("go2w", "default", 7, str(tmp_path))["mcpServers"]["sim"]
    assert sim["args"][sim["args"].index("-m") + 1] == "agentic_sim.server"
    # the child's environment as an MCP client builds it: its own, plus the stanza's `env`; no
    # PYTHONPATH of the test run leaks in
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(sim["env"])
    pre = sim["args"][: sim["args"].index("-m")]
    r = subprocess.run([sim["command"], *pre, "-c", "import agentic_sim.server"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert not any(tmp_path.rglob("__pycache__"))
