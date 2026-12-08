"""Cache and run directories live outside the repository."""

from pathlib import Path

import pytest

from agentic_sim import paths


def test_in_tree_paths_are_refused():
    with pytest.raises(paths.InTreeError):
        paths.checked(paths.repo_root() / "docs" / "run")
    with pytest.raises(paths.InTreeError):
        paths.checked(paths.DEMO_DIR / "runs")


def test_home_order(tmp_path):
    assert paths.home({"AGENTIC_SIM_HOME": str(tmp_path / "a")}) == tmp_path / "a"
    assert paths.home({"XDG_CACHE_HOME": str(tmp_path)}) == tmp_path / "nav-rs-agentic-sim"
    assert paths.home({"HOME": str(tmp_path)}).name == "nav-rs-agentic-sim"


def test_new_run_is_unique_and_outside(tmp_path):
    env = {"AGENTIC_SIM_HOME": str(tmp_path)}
    a = paths.new_run("x", env)
    b = paths.new_run("x", env)
    assert a != b and a.exists() and b.exists()
    assert paths.repo_root() not in a.resolve().parents


def test_a_home_inside_the_tree_is_refused():
    with pytest.raises(paths.InTreeError):
        paths.home({"AGENTIC_SIM_HOME": str(paths.DEMO_DIR / "cache")})
