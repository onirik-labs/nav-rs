"""The agent runner: a Claude model drives the sim through the MCP server, with no built-in tools,
no settings and no memory; every message goes to `<run>/transcript.jsonl`.

    python -m agentic_sim.agent --robot go2w --scene default --seed 7
    python -m agentic_sim.agent --robot reachy --model claude-sonnet-5-5 --effort low

Credentials come from the environment (`ANTHROPIC_API_KEY`, or a logged-in CLI); nothing is
written to the repository.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from . import log as logmod, paths
from .tools import tool_names

MAX_CAMERA_CALLS = 12
MAX_TURNS = 160
MAX_BUDGET_USD = 10.0

SYSTEM_PROMPT = """You drive a wheeled robot in a simulated room through the tools of the `sim` server.
Frames and units: one fixed room frame, metres and degrees, x forward, yaw counter-clockwise from +x.
`robot_state` gives the pose; the map is built from the range scan as the robot moves.
Time: nothing moves between calls. `step_sim` runs sim time and returns why it stopped.
Safety: you send goals, places and missions, never velocities. A guard checks every motion and
may slow or stop it: that is correct behaviour, not a fault.
A refused goal comes with a reason and often a nearest free pose: read it and repair the goal.
A blocked report lists options with their extra distance: look, choose one, and resolve it.
The base is long: in tight gaps it has no room to turn in place. Prefer frontier goals marked
turnable. A goal refused as turn_blocked, or a blocked report with that stop reason, means
abandon, `move_straight` a short way (back, or forward if clear), then try again.
A goal refused as no_turn_room comes with the nearest spot that has room: use that one.
Call `narrate` with one short line at each decision. Use at most {cams} camera calls in the run.
Tools: {tools}."""

BRIEF = """You are driving a small wheeled robot in a room it has never seen. Its map is empty and gets
built from its range scan as it moves.
1. Explore until no frontier of 8 cells or more is left, or 90 s of sim time have passed.
2. Look around with the camera. Save three named places for three different things you can
   see, each at a pose the robot can reach about 0.6 m in front of the thing. Name them for
   what they are.
3. Put a speed zone of 0.15 m/s, about 1.6 m across, round the first place. Then run a mission:
   first place, then second place, 2 s dwell at each.
4. Then go to x = {bad_x}, y = {bad_y}.
5. Go back to where you started and tell me in three sentences what happened.
If the stack says it is blocked, read the options, look, and choose. If a goal is refused, read
the reason and repair the goal. Check localisation once after each arrival."""


def system_prompt() -> str:
    return SYSTEM_PROMPT.format(cams=MAX_CAMERA_CALLS, tools=", ".join(tool_names()))


def brief(bad_x: float, bad_y: float) -> str:
    return BRIEF.format(bad_x=f"{bad_x:.2f}", bad_y=f"{bad_y:.2f}")


def expected_tools(prefix: str = "mcp__sim__") -> list[str]:
    return [prefix + n for n in tool_names()]


class Transcript:
    """One record per SDK message; no wall clock, no session ids, no paths."""

    def __init__(self, path: Path, tool_seq):
        self.f = open(path, "w", encoding="utf-8")
        self.tool_seq = tool_seq  # () -> the last tool record's seq, for caption alignment

    def write(self, kind: str, text: str = "", thinking: str = "", tool_uses: Optional[list] = None,
              usage: Any = None, **extra: Any) -> None:
        rec = {"k": kind, "after_tool_seq": self.tool_seq(), "text": text, "thinking": thinking,
               "tool_uses": tool_uses or [], "usage": usage, **extra}
        bad = [k for k in rec if k in logmod.FORBIDDEN_KEYS]
        if bad:
            raise ValueError(f"transcript record carries {bad}")
        self.f.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def last_tool_seq(run_dir: Path):
    """The seq of the last tool record in the server's log (read from the file the server writes)."""
    log = run_dir / "log.jsonl"

    def seq() -> Optional[int]:
        if not log.exists():
            return None
        last = None
        with open(log, encoding="utf-8") as f:
            for line in f:
                if '"type":"tool"' in line:
                    last = json.loads(line).get("seq")
        return last

    return seq


def bad_goal_for(scene: str) -> tuple[float, float]:  # pragma: no cover - needs a world bundle
    from . import events, world as world_mod
    from .simloop import latest_world

    w = world_mod.load(latest_world(scene))
    return events.bad_goal(w.labels, w.spec, w.start)


async def run(robot: str, scene: str, seed: int, run_dir: Path, model: str, effort: str) -> int:  # pragma: no cover
    from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, ResultMessage,
                                  SystemMessage, TextBlock, UserMessage)

    from .server import mcp_config

    server = mcp_config(robot, scene, seed, str(run_dir))["mcpServers"]["sim"]
    options = ClaudeAgentOptions(
        model=model,
        effort=effort,
        thinking={"type": "adaptive", "display": "summarized"},
        system_prompt=system_prompt(),
        mcp_servers={"sim": server},
        allowed_tools=["mcp__sim__*"],
        tools=[],
        strict_mcp_config=True,
        setting_sources=[],
        max_turns=MAX_TURNS,
        max_budget_usd=MAX_BUDGET_USD,
        env={"MCP_TIMEOUT": "120000", "MCP_TOOL_TIMEOUT": "300000"},
        cwd=str(run_dir),
    )
    bx, by = bad_goal_for(scene)
    tr = Transcript(run_dir / "transcript.jsonl", last_tool_seq(run_dir))
    failed = False
    try:
        async with ClaudeSDKClient(options) as client:
            await client.query(brief(bx, by))
            async for msg in client.receive_response():
                if isinstance(msg, SystemMessage):
                    data = getattr(msg, "data", {}) or {}
                    if getattr(msg, "subtype", "") == "init":
                        servers = {s.get("name"): s.get("status") for s in data.get("mcp_servers", [])}
                        missing = [t for t in expected_tools() if t not in data.get("tools", [])]
                        tr.write("system", text=f"servers {servers}, missing tools {missing}")
                        if servers.get("sim") != "connected" or missing:
                            failed = True
                            await client.interrupt()
                elif isinstance(msg, AssistantMessage):
                    text, thinking, uses = [], [], []
                    for b in msg.content:
                        if isinstance(b, TextBlock):
                            text.append(b.text)
                        elif type(b).__name__ == "ThinkingBlock":
                            thinking.append(getattr(b, "thinking", ""))
                        elif type(b).__name__ == "ToolUseBlock":
                            uses.append({"name": b.name, "input": b.input})
                    tr.write("assistant", "\n".join(text), "\n".join(thinking), uses, getattr(msg, "usage", None))
                elif isinstance(msg, UserMessage):
                    content = msg.content if isinstance(msg.content, str) else ""
                    tr.write("user", text=content[:400])
                elif isinstance(msg, ResultMessage):
                    failed = failed or bool(msg.is_error)
                    tr.write("result", text=str(getattr(msg, "result", "") or ""), usage=msg.usage,
                             num_turns=msg.num_turns, total_cost_usd=msg.total_cost_usd,
                             model_usage=getattr(msg, "model_usage", None), is_error=msg.is_error)
    finally:
        tr.close()
    return 1 if failed else 0


def main(argv: Optional[list[str]] = None) -> int:  # pragma: no cover - GPU host
    import anyio

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--robot", default="go2w", choices=["go2w", "reachy", "companion"])
    ap.add_argument("--scene", default="default")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    a = ap.parse_args(argv)
    run_dir = paths.checked(a.run) if a.run else paths.new_run(f"{a.robot}-{a.scene}-{a.seed}")
    code = anyio.run(run, a.robot, a.scene, a.seed, run_dir, a.model, a.effort)
    print(run_dir)
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
