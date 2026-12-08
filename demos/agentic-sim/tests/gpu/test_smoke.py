"""The smoke run on the CUDA host (marker `gpu`): MuJoCo physics with the real nav_rs stack, no
model, no splat. Skipped wherever mujoco, the fetched assets or the world bundle are missing.

    pytest -p no:cacheprovider tests -m gpu

Checks: both robots settle upright; a forward twist moves the base along its heading and a
positive turn rate turns it left; then a 30 s scripted take (`script.run_script`) whose log is
valid and passes `script.check` on every line: a verdict on every tick, no contact, the cap bound
in the zone and never exceeded, the drop answered by a stop or a replan, a blocked report raised
and every one resolved, the slip corrected and the final estimate within bounds, the mission
done, the bad goal refused with a hint, home at the end. `just demo-smoke` runs the same check.
"""

import math

import pytest

mujoco = pytest.importorskip("mujoco")

from agentic_sim import events, log as logmod, navlink, paths, script, world as world_mod  # noqa: E402
from agentic_sim.simloop import latest_world, open_session  # noqa: E402
from agentic_sim.tools import Toolbox  # noqa: E402

pytestmark = pytest.mark.gpu

ROBOTS = ("go2w", "companion", "reachy")
SCENE = "default"


@pytest.fixture(scope="module")
def world_dir():
    if navlink.nav_rs is None:
        pytest.skip(f"nav_rs is not importable: {navlink.IMPORT_ERROR}")
    try:
        return latest_world(SCENE)
    except FileNotFoundError as e:
        pytest.skip(str(e))


def session(robot, tmp_path, world_dir):
    try:
        return open_session(robot, SCENE, 7, paths.checked(tmp_path / robot), camera=False)
    except FileNotFoundError as e:  # the robot's model was not fetched (reachy is optional)
        pytest.skip(str(e))


@pytest.mark.parametrize("robot", ROBOTS)
def test_settles_upright_and_signs_are_right(robot, tmp_path, world_dir):
    s, _ = session(robot, tmp_path, world_dir)
    assert s.phys.health() is None
    x0, y0, th0 = s.phys.true_pose()
    for _ in range(40):  # 2 s forward
        s.phys.advance(25, (0.2, 0.0))
    x1, y1, th1 = s.phys.true_pose()
    along = (x1 - x0) * math.cos(th0) + (y1 - y0) * math.sin(th0)
    assert along > 0.15, f"v > 0 must drive forward, moved {along:.3f} m"
    for _ in range(40):  # 2 s turning left
        s.phys.advance(25, (0.0, 0.5))
    _, _, th2 = s.phys.true_pose()
    assert navlink.wrap(th2 - th1) > 0.3, "w > 0 must turn left"
    assert s.phys.health() is None


@pytest.mark.parametrize("robot", ROBOTS)
def test_scripted_take(robot, tmp_path, world_dir):
    s, _ = session(robot, tmp_path, world_dir)
    tb = Toolbox(s, camera=None)
    w = world_mod.load(world_dir)
    bad = events.bad_goal(w.labels, w.spec, w.start)
    out = script.run_script(tb, tuple(s.nav.est), bad, explore_s=30.0, camera=False)
    s.end_record()
    s.log.close()
    recs = list(logmod.read(s.log.path))
    assert logmod.validate(recs) == []
    problems = script.check(out, s.counters, recs)
    assert not problems, problems
