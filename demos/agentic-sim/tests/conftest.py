"""Shared fixtures. The demo directory goes on `sys.path` so `agentic_sim` imports without being
installed (the package is never installed; see README.md)."""

import sys
from pathlib import Path

# No bytecode caches in the tree (the disclosure gate refuses them), even when the run forgot
# `-B`: only this file's own cache can appear before this line runs.
sys.dont_write_bytecode = True

import numpy as np
import pytest

DEMO = Path(__file__).resolve().parent.parent
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from agentic_sim import fakes  # noqa: E402


@pytest.fixture
def nav_rs():
    """The compiled extension, or a skip that says how to build it."""
    try:
        import nav_rs as m

        m.Navigator  # noqa: B018 - the attribute proves the compiled part loaded
    except (ImportError, AttributeError) as e:
        pytest.skip(f"nav_rs extension not built here ({e}); build and install it with `just demo-setup`")
    return m


@pytest.fixture
def room():
    """A 6 m walled room with a 0.6 m box at (1, 0): `(logits, origin, res)`."""
    d, origin = fakes.room_logits(6.0, 0.05, [(0.8, -0.3, 1.4, 0.3)])
    return d, origin, 0.05


def rect_mask(shape, rects):
    m = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in rects:
        m[y0:y1, x0:x1] = True
    return m


FAKE_START = (-2.0, -2.0, 0.0)


def fake_spec():
    from agentic_sim.robots.base import RobotSpec

    return RobotSpec(name="unicycle", footprint={"radius_m": 0.2},
                     limits={"v_max": 0.35, "w_max": 1.2, "a_lin": 0.6, "a_ang": 2.5},
                     wheel_radius=0.05, track=0.26, odometry="distance_gyro")


def fake_session(tmp_path=None, boxes=((0.8, -0.3, 1.4, 0.3),), start=FAKE_START, events=None, est_offset=None):
    """A Session over FakePhysics + FakeNav in a 6 m room (no nav_rs, no mujoco), logging to
    `tmp_path/log.jsonl` when given: `(session, physics, nav)`. With `est_offset` `(dx, dy, dyaw)`
    the stack starts from a start pose off the true one by that much, so its estimate and the
    truth differ from the first tick on (as after an uncorrected odometry error)."""
    from agentic_sim.log import LogWriter
    from agentic_sim.simloop import Session, SessionConfig

    d, origin = fakes.room_logits(6.0, 0.05, list(boxes))
    phys = fakes.FakePhysics(d > 0, 0.05, origin, start, radius=0.2)
    est_start = start if est_offset is None else tuple(a + b for a, b in zip(start, est_offset))
    nav = fakes.FakeNav(d, 0.05, origin, est_start, radius=0.2)
    log = None
    if tmp_path is not None:
        log = LogWriter(tmp_path / "log.jsonl")
        log.write({"type": "header", "schema": 1, "robot": "unicycle", "scene": "fake", "seed": 3,
                   "nav_rs": "fake", "params": {}, "assets": [], "world": {}, "dt_phys": phys.dt_phys,
                   "dt_nav": 0.05, "nq": 3, "qpos0": [0.0, 0.0, 0.0], "cameras": {}, "caps": {}})
    s = Session(phys, nav, fake_spec(), SessionConfig(scan_dropout=0.0), seed=3, log=log, events=events)
    s.bootstrap()
    return s, phys, nav
