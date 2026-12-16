"""The MCP stdio server: one session (physics, sensors, the stack, events, log) behind the tools of
`tools.py`. The agent runner starts it as a child process; a Claude Code session can drive it too
(`--print-mcp-config` prints the stanza for a `.mcp.json` kept outside the repository).

    python -m agentic_sim.server --robot go2w --scene default --seed 7 --run RUN_DIR

Tool calls run one at a time, in a worker thread, so the protocol stays responsive while sim time
runs. The splat loads in the background: the handshake is immediate and the first camera call
waits for it.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any, Optional

from . import paths
from .tools import Reply, Toolbox


def tool_schema(spec) -> dict[str, Any]:
    return {"type": "object", "properties": spec.params, "required": list(spec.required),
            "additionalProperties": False}


def image_block(types_mod: Any, data: bytes) -> Any:
    """The MCP image content for JPEG bytes: the one place that names the class (it moved between
    SDK versions)."""
    import base64

    b64 = base64.b64encode(data).decode()
    cls = getattr(types_mod, "ImageContent", None)
    if cls is None:  # pragma: no cover - a later SDK
        cls = getattr(types_mod, "ImageBlock")
    return cls(type="image", data=b64, mimeType="image/jpeg")


def contents(types_mod: Any, reply: Reply) -> list[Any]:
    out = [types_mod.TextContent(type="text", text=reply.text)]
    if reply.image is not None:
        out.append(image_block(types_mod, reply.image))
    return out


def serve(toolbox: Toolbox, name: str = "sim") -> None:  # pragma: no cover - needs mcp
    import anyio
    import mcp.types as types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    # MuJoCo's EGL context is thread-local, so every tool call must run on the same worker thread.
    # The one worker also runs the calls one at a time, so the toolbox needs no lock of its own.
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-tool")
    tools_list = [
        types.Tool(name=s.name, description=s.description, inputSchema=tool_schema(s))
        for s in toolbox.specs.values()
    ]

    async def on_list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools_list)

    async def on_call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        def run() -> Reply:
            return toolbox.call(params.name, params.arguments or {})

        try:
            reply = await asyncio.get_running_loop().run_in_executor(pool, run)
        except Exception as e:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"{type(e).__name__}: {e}")],
                isError=True,
            )
        if not reply.ok:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=reply.text)],
                isError=True,
            )
        return types.CallToolResult(content=contents(types, reply))

    server = Server(name, on_list_tools=on_list_tools, on_call_tool=on_call_tool)

    async def main() -> None:
        async with stdio_server() as (r, w):
            await server.run(r, w, server.create_initialization_options())

    try:
        anyio.run(main)
    finally:
        pool.shutdown(wait=True)


def server_env() -> dict[str, str]:
    """What the server process needs in its environment: the package is never installed, so the
    demo directory goes on `PYTHONPATH` (the child starts in the run directory, or wherever the
    MCP client runs it), and no bytecode is written into the tree."""
    path = [str(paths.DEMO_DIR)]
    if os.environ.get("PYTHONPATH"):
        path.append(os.environ["PYTHONPATH"])
    return {"MUJOCO_GL": "egl", "PYTHONPATH": os.pathsep.join(path), "PYTHONDONTWRITEBYTECODE": "1"}


def mcp_config(robot: str, scene: str, seed: int, run: str) -> dict[str, Any]:
    return {"mcpServers": {"sim": {"type": "stdio", "command": sys.executable,
                                   "args": ["-B", "-m", "agentic_sim.server", "--robot", robot, "--scene", scene,
                                            "--seed", str(seed), "--run", run],
                                   "env": server_env()}}}


def main(argv: Optional[list[str]] = None) -> int:  # pragma: no cover - GPU host
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--robot", default="go2w", choices=["go2w", "reachy", "companion"])
    ap.add_argument("--standin", action="store_true", help="the primitive head instead of the vendor mesh")
    ap.add_argument("--scene", default="default")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--print-mcp-config", action="store_true")
    a = ap.parse_args(argv)
    run = paths.checked(a.run) if a.run else paths.new_run(f"{a.robot}-{a.scene}-{a.seed}")
    if a.print_mcp_config:
        print(json.dumps(mcp_config(a.robot, a.scene, a.seed, str(run)), indent=1))
        return 0
    from .simloop import open_session

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    session, camera = open_session(a.robot, a.scene, a.seed, run, standin=a.standin, camera=not a.no_camera)
    tb = Toolbox(session, camera=camera)
    try:
        serve(tb)
    finally:
        session.end_record()
        session.log.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
