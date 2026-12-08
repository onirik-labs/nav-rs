"""The quick start and plotting examples run, and show what their docstrings say."""

import importlib.util
import pathlib

import numpy as np
import pytest

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_quick_start_reaches_its_goal():
    r = load("quickstart").main()
    assert r["state"] == "succeeded"
    assert r["path_points"] >= 3
    assert r["verdict"] in ("admit", "slowed", "stopped")


@pytest.fixture(scope="module")
def plot_plan():
    return load("plot_plan")


def test_the_plan_is_clear_and_the_costmap_is_bytes(plot_plan):
    r = plot_plan.main()
    assert r["first_blocked"] is None
    assert r["length_m"] > 4.0
    assert r["dtype"] == str(np.dtype(np.uint8))
    assert r["path_shape"][1] == 2
    assert r["saved"] is None


def test_saving_draws_a_file_or_says_why_not(plot_plan, tmp_path):
    out = tmp_path / "plan.png"
    r = plot_plan.main(save=str(out))
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        assert r["saved"] is None and not out.exists()
    else:
        assert r["saved"] == str(out) and out.stat().st_size > 0


def test_the_agentic_loop_abandons_a_blocked_goal_and_shows_a_refusal():
    r = load("agentic_loop").main()
    assert r["blocked_cause"] == "path_blocked" and r["stale_refused"]
    assert (r["state"], r["abort_reason"]) == ("aborted", "given_up")
    assert r["refusal"] == "occupied" and r["nearest_free"] is not None
