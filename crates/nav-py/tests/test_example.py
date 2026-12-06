"""The example runs, and it shows the guard doing its job."""

import importlib.util
import pathlib

import pytest

EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "examples" / "python_controller.py"


@pytest.fixture(scope="module")
def results():
    spec = importlib.util.spec_from_file_location("python_controller", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main()


def test_a_policy_that_ignores_the_wall_is_held_off_it(results):
    r = results["straight_at_goal"]
    assert not r["reached"]
    assert r["stopped_ticks"] > 0 and r["contact_ticks"] == 0
    assert r["pose"][0] < -0.3


def test_a_policy_that_follows_a_plan_arrives_untouched(results):
    r = results["follow_waypoints"]
    assert r["reached"] and r["contact_ticks"] == 0
