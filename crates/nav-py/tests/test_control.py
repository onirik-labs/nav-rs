import threading
import time

import numpy as np
import pytest

import nav_rs
from conftest import BOX, straight_path

POSE = (-1.0, 0.0, 0.0)
# MPPI reads the wall clock: a budget this long never cuts a solve, so two runs agree.
MPPI = {"samples": 64, "steps": 10, "budget": 1.0e6}


def drive(controller, crop, pose, path, steps):
    """The commands of `steps` control ticks from a fixed pose (the first ticks ramp up)."""
    return [controller.step(pose, path, 0.0, crop) for _ in range(steps)]


def test_follower_ramps_up_along_a_clear_path(open_crop):
    f = nav_rs.Follower(footprint=BOX)
    assert f.name == "rpp" and not f.done()
    steps = drive(f, open_crop, POSE, straight_path(), 6)
    speeds = [s.cmd[0] for s in steps]
    assert speeds[-1] > 0.15 and speeds == sorted(speeds), "accelerates, within the limits"
    assert all(abs(s.cmd[1]) < 0.2 for s in steps)
    assert (steps[-1].evaluated, steps[-1].fell_back) == (0, False)


def test_follower_turns_in_place_when_the_path_is_behind(open_crop):
    f = nav_rs.Follower(footprint=BOX)
    steps = drive(f, open_crop, (-1.0, 0.0, np.pi), straight_path(), 6)
    assert steps[-1].cmd[1] > 0.3 and steps[-1].cmd[0] == 0.0
    assert f.turning_to() is not None


def test_follower_finishes_at_the_goal(open_crop):
    f = nav_rs.Follower(footprint=BOX)
    drive(f, open_crop, (0.0, 0.0, 0.0), straight_path(-1.0, 0.0, n=21), 4)
    assert f.done()
    f.new_path()
    assert not f.done()


def test_remaining_is_the_path_still_ahead(open_crop):
    f = nav_rs.Follower(footprint=BOX)
    path = straight_path()
    drive(f, open_crop, (0.0, 0.0, 0.0), path, 4)
    rest = f.remaining((0.0, 0.0, 0.0), path)
    assert rest.shape[1] == 2 and 0 < len(rest) < len(path)
    assert np.allclose(rest[-1], path[-1]) and rest[0, 0] > -1.0


def test_a_path_of_one_point_is_a_value_error(open_crop):
    f = nav_rs.Follower(footprint=BOX)
    with pytest.raises(ValueError):
        f.step(POSE, [[0.0, 0.0]], 0.0, open_crop)


@pytest.mark.parametrize("bad", [{"nonsense": 1}, {"v_min": "fast"}])
def test_bad_parameters_are_value_errors_not_panics(bad):
    with pytest.raises((ValueError, TypeError)):
        nav_rs.Follower(bad)


def test_mppi_drives_forward_and_scores_rollouts(open_crop):
    m = nav_rs.Mppi(MPPI, footprint=BOX)
    assert m.name == "mppi" and isinstance(m, nav_rs.Controller)
    steps = drive(m, open_crop, POSE, straight_path(), 3)
    assert steps[0].samples == 0, "the opening tick is RPP's"
    assert steps[-1].cmd[0] > 0.0
    assert steps[-1].samples == 64 and steps[-1].evaluated == 64 and steps[-1].free > 0


def test_mppi_validates_its_parameters():
    with pytest.raises(ValueError):
        nav_rs.Mppi({"threads": 0})


def test_mppi_is_deterministic_for_a_seed_and_a_thread_count(open_crop):
    def run(threads):
        m = nav_rs.Mppi({**MPPI, "threads": threads}, footprint=BOX)
        pose, out = POSE, []
        for _ in range(5):
            step = m.step(pose, straight_path(), 0.0, open_crop)
            out.append(step.cmd)
            pose = (pose[0] + step.cmd[0] * 0.05, pose[1], pose[2] + step.cmd[1] * 0.05)
        return out

    assert run(1) == run(1)
    assert run(1) == run(2), "the commands are the same at any thread count"


def test_mppi_sees_the_wall_in_front_of_it(world):
    steps = []
    for x in (-1.5, -0.5):
        crop = nav_rs.crop_costmap(world, x, 0.0, 80, {"footprint": BOX})
        steps.append(drive(nav_rs.Mppi(MPPI, footprint=BOX), crop, (x, 0.0, 0.0), straight_path(), 6)[-1])
    far, near = steps
    assert far.free == far.samples, "nothing within a horizon's reach"
    assert near.free < near.samples, "rollouts into the wall are not free"
    assert near.cmd[0] < far.cmd[0], "and it holds back"


def test_the_gil_is_released_while_mppi_solves(open_crop):
    heavy = nav_rs.Mppi({"samples": 60000, "steps": 80, "budget": 1.0e6}, footprint=BOX)
    heavy.step(POSE, straight_path(), 0.0, open_crop)  # the opening tick is RPP's, not a solve
    ticks = [0]
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            ticks[0] += 1
            time.sleep(0.001)

    t = threading.Thread(target=ticker)
    t.start()
    try:
        time.sleep(0.05)
        before, started = ticks[0], time.perf_counter()
        heavy.step(POSE, straight_path(), 0.0, open_crop)
        took = time.perf_counter() - started
        during = ticks[0] - before
    finally:
        stop.set()
        t.join()
    assert took > 0.05, f"a solve this size must take a while, took {took:.3f} s"
    # With the GIL held the ticker sleeps through the whole solve: a handful of ticks at most.
    assert during > took * 100, f"{during} ticks in {took:.2f} s"


def test_the_guard_stops_a_twist_into_a_wall(world):
    crop = nav_rs.crop_costmap(world, -0.5, 0.0, 80, {"footprint": BOX})
    out = nav_rs.guard((0.3, 0.0), (-0.5, 0.0, 0.0), crop, {"footprint": BOX})
    assert (out.verdict, out.reason, out.cmd) == ("stopped", "collision", (0.0, 0.0))


def test_the_guard_admits_a_twist_in_the_open(open_crop):
    out = nav_rs.guard((0.2, 0.1), (0.0, 0.0, 0.0), open_crop, {"footprint": BOX})
    assert out.verdict == "admit" and out.reason is None and out.cmd == (0.2, 0.1)


def test_no_crop_and_a_stale_crop_stop_the_base(open_crop):
    assert nav_rs.guard((0.2, 0.0), POSE, None).reason == "no_costmap"
    assert nav_rs.guard((0.2, 0.0), POSE, open_crop, age_ms=10_000).reason == "stale_costmap"


def test_the_guard_keeps_the_base_out_of_a_keepout_disc(open_crop):
    out = nav_rs.guard((0.3, 0.0), (0.0, 0.0, 0.0), open_crop, {"footprint": BOX}, keepouts=[(0.5, 0.0, 0.3)])
    assert out.verdict == "stopped" and out.reason == "keepout"


def test_the_guard_slows_in_cost():
    fp = {"radius_m": 0.1}
    cells = np.full((40, 40), -10, dtype=np.int8)
    cells[:, 30:] = 54  # a wall from x = 1.5
    cost = nav_rs.costmap(nav_rs.LogitGrid(cells, 0.05), {"footprint": fp, "inflation_radius_m": 0.6})
    out = nav_rs.guard((0.3, 0.0), (1.0, 1.0, 0.0), cost, {"footprint": fp, "slow_cost_start": 20})
    assert out.verdict == "slowed" and 0.1 < out.cmd[0] < 0.3
    assert nav_rs.guard((0.3, 0.0), (1.3, 1.0, 0.0), cost, {"footprint": fp}).verdict == "stopped"
