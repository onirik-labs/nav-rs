"""The agent's text: the brief fills the bad goal from a toy ground-truth grid (inside the largest
obstacle that is not a wall), the system prompt lists exactly the registered tools, and neither
text trips the disclosure gate. No SDK needed."""

import re

import numpy as np

from agentic_sim import agent, events, scrub, tools
from agentic_sim.occupancy import FLOOR, OBSTACLE, VOID, GridSpec


def toy_world():
    """6 x 4 m of floor, walled, with a 0.6 x 0.6 m block and a smaller post."""
    spec = GridSpec((0.0, 0.0), 140, 100, 0.05)
    lab = np.full((spec.height, spec.width), VOID, dtype=np.uint8)
    lab[10:90, 10:130] = FLOOR
    lab[10:12, 10:130] = OBSTACLE  # a wall on the floor's edge (touches void)
    lab[40:52, 60:72] = OBSTACLE  # the block: x 3.0 to 3.6, y 2.0 to 2.6
    lab[70:74, 30:34] = OBSTACLE  # a post
    return lab, spec


def test_bad_goal_is_inside_the_largest_free_standing_obstacle():
    lab, spec = toy_world()
    bx, by = events.bad_goal(lab, spec, (1.0, 1.0, 0.0))
    assert 3.0 <= bx <= 3.6 and 2.0 <= by <= 2.6
    ix, iy = spec.cell(np.array([bx]), np.array([by]))
    assert lab[iy[0], ix[0]] == OBSTACLE


def test_brief_fills_the_coordinates():
    lab, spec = toy_world()
    bx, by = events.bad_goal(lab, spec, (1.0, 1.0, 0.0))
    text = agent.brief(bx, by)
    assert "{" not in text and "}" not in text
    m = re.search(r"x = (-?\d+\.\d\d), y = (-?\d+\.\d\d)", text)
    assert m and abs(float(m[1]) - bx) < 0.01 and abs(float(m[2]) - by) < 0.01


def test_system_prompt_lists_the_registered_tools():
    text = agent.system_prompt()
    listed = text.split("Tools: ", 1)[1].rstrip(".").split(", ")
    assert listed == tools.tool_names()
    assert agent.expected_tools() == ["mcp__sim__" + n for n in tools.tool_names()]
    assert str(agent.MAX_CAMERA_CALLS) in text
    assert len(text.split()) < 250, "the system prompt stays short"


def test_the_agent_text_passes_the_disclosure_gate():
    # the demo's camera and blocked-report tools are registered
    assert {"nav_blocked", "camera_image", "camera_sweep"} <= set(tools.tool_names())
    assert scrub.scrub_problems([agent.system_prompt(), agent.brief(1.0, 2.0)], scrub.patterns()) == []
