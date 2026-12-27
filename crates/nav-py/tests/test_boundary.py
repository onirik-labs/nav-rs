"""Nothing non-finite crosses into the stack, and no query scans without bound under the GIL.

The bindings refuse a NaN or an infinity with `ValueError` before the stack sees it, with a
message; the guard would stop such a twist anyway.
"""

import numpy as np
import pytest

import nav_rs
from conftest import BOX, straight_path

NAN, INF = float("nan"), float("inf")
BAD = [NAN, INF, -INF]


@pytest.mark.parametrize("bad", BAD)
def test_the_guard_refuses_a_non_finite_twist_pose_heading_or_keepout(open_crop, bad):
    pose = (-1.0, 0.0, 0.0)
    for call in [
        lambda: nav_rs.guard((bad, 0.0), pose, open_crop),
        lambda: nav_rs.guard((0.1, bad), pose, open_crop),
        lambda: nav_rs.guard((0.1, 0.0), (bad, 0.0, 0.0), open_crop),
        lambda: nav_rs.guard((0.0, 0.5), pose, open_crop, turn_to=bad),
        lambda: nav_rs.guard((0.1, 0.0), pose, open_crop, keepouts=[(0.0, bad, 0.5)]),
    ]:
        with pytest.raises(ValueError, match="finite"):
            call()


@pytest.mark.parametrize("bad", BAD)
def test_a_controller_refuses_non_finite_input(open_crop, bad):
    f = nav_rs.Follower(footprint=BOX)
    path = straight_path()
    with pytest.raises(ValueError, match="finite"):
        f.step((bad, 0.0, 0.0), path, 0.0, open_crop)
    with pytest.raises(ValueError, match="finite"):
        f.step((-1.0, 0.0, 0.0), path, bad, open_crop)
    with pytest.raises(ValueError, match="finite"):
        f.step((-1.0, 0.0, 0.0), path, 0.0, open_crop, movers=[(0.0, 0.0, bad, 0.0, 0.3)])
    broken = path.copy()
    broken[3, 1] = bad
    with pytest.raises(ValueError, match="finite"):
        f.step((-1.0, 0.0, 0.0), broken, 0.0, open_crop)


@pytest.mark.parametrize("bad", BAD)
def test_the_sim_refuses_a_non_finite_twist_start_goal_or_duration(world, bad):
    with pytest.raises(ValueError, match="finite"):
        nav_rs.Sim(world, (bad, 0.0, 0.0))
    sim = nav_rs.Sim(world, (-2.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        sim.step_with((bad, 0.0))
    with pytest.raises(ValueError, match="finite"):
        sim.teleop((0.0, bad))
    with pytest.raises(ValueError, match="finite"):
        sim.set_goal((2.0, 0.0, bad))
    with pytest.raises(ValueError, match="finite"):
        sim.run(bad)
    assert sim.pose == (-2.0, 0.0, 0.0) and sim.time_s == 0.0


def test_a_negative_mppi_budget_is_refused_not_read_as_zero():
    with pytest.raises(ValueError):
        nav_rs.Mppi({"budget": -1.0})


def test_grid_queries_refuse_non_finite_and_bound_a_huge_reach(world):
    with pytest.raises(ValueError, match="finite"):
        nav_rs.nearest_free(world, 0.0, 0.0, NAN, 1.0)
    with pytest.raises(ValueError, match="finite"):
        nav_rs.known_free(world, NAN, 0.0, 0.3)
    with pytest.raises(ValueError, match=">= 0"):
        nav_rs.occupied_within(world, 0.0, 0.0, -1.0)
    # A reach far past the grid is clamped to its diagonal: same answer, bounded scan.
    assert nav_rs.nearest_free(world, -2.0, 0.0, 0.3, 1e12) == nav_rs.nearest_free(
        world, -2.0, 0.0, 0.3, 10.0
    )
    assert nav_rs.known_free(world, -2.0, 0.0, 1e12) is False
    assert nav_rs.occupied_within(world, -2.0, 0.0, 1e12) == nav_rs.occupied_within(world, -2.0, 0.0, 10.0)
    assert isinstance(nav_rs.frontiers(world, (-2.0, 0.0, 0.0), clearance=1e12), list)


def test_a_path_with_a_non_finite_point_is_refused(cost):
    with pytest.raises(ValueError, match="finite"):
        nav_rs.path_length(np.array([[0.0, 0.0], [NAN, 1.0]]))


def test_a_crop_is_bounded_and_centred_on_a_finite_point(world):
    with pytest.raises(ValueError, match="cells"):
        nav_rs.crop_costmap(world, 0.0, 0.0, 10**9)
    with pytest.raises(ValueError, match="cells"):
        nav_rs.crop_costmap(world, 0.0, 0.0, 0)
    with pytest.raises(ValueError, match="finite"):
        nav_rs.crop_costmap(world, NAN, 0.0, 40)
    with pytest.raises(ValueError, match="cells"):
        nav_rs.Sim(world, (-2.0, 0.0, 0.0), {"crop_cells": 10**9})
    assert nav_rs.crop_costmap(world, 0.0, 0.0, 40).width == 40


def test_a_footprint_the_checks_cannot_use_is_refused(cost):
    bad = {"x_min_m": 0.1, "x_max_m": 0.3, "y_min_m": -0.2, "y_max_m": 0.2}
    with pytest.raises(ValueError, match="footprint"):
        nav_rs.first_blocked(straight_path(), cost, bad)
    with pytest.raises(ValueError, match="footprint"):
        nav_rs.ZoneLayer([[(0, 0), (1, 0), (0, 1)]]).distance_m(bad, 0.0, 0.0, 0.0)


def test_a_hull_is_the_corners_of_its_left_half():
    # A box, and the same with its front corners cut 10 cm in: only the box ends on the cell.
    box = {"x_min_m": -0.2, "x_max_m": 0.3, "y_min_m": -0.2, "y_max_m": 0.2}
    hull = {"left_m": [(0.3, 0.1), (0.2, 0.2), (-0.2, 0.2)]}
    cells = np.full((40, 40), -10, dtype=np.int8)
    cells[23, 35] = 54  # centre (0.775, 0.175)
    cost = nav_rs.costmap(nav_rs.LogitGrid(cells, 0.05, (-1.0, -1.0)), {"footprint": hull})
    ahead = [(0.0, 0.0), (0.5, 0.0)]
    assert nav_rs.first_blocked(ahead, cost, box) is not None
    assert nav_rs.first_blocked(ahead, cost, hull) is None
    for bad, why in [
        ({"left_m": [(-0.2, 0.2), (0.3, 0.2)]}, "corners"),
        ({**hull, "x_min_m": -0.2}, "x_min_m"),
    ]:
        with pytest.raises(ValueError, match=why):
            nav_rs.first_blocked(ahead, cost, bad)


CROSSED = {"lookahead_min_m": 1.0, "lookahead_max_m": 0.5}
START, GOAL = (-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)
KIWI_ANGLES = [0.0, 2.0944, 4.18879]
RPP_TYPO = {"kind": "rpp", "folow": {}}
RPP_MPPI = {"kind": "rpp", "mppi": {}}


@pytest.mark.parametrize(
    "call, field",
    [
        (lambda crop, cost: nav_rs.Follower(params=CROSSED), "lookahead_min_m"),
        (lambda crop, cost: nav_rs.Follower(limits={"a_lin": -1.0}), "a_lin"),
        (lambda crop, cost: nav_rs.Mppi(follow=CROSSED), "lookahead_min_m"),
        (lambda crop, cost: nav_rs.guard((0.3, 0.0), (0, 0, 0), crop, limits={"a_lin": -0.8}), "a_lin"),
        (lambda crop, cost: nav_rs.plan(cost, START, GOAL, plan={"cost_weight": -1.0}), "cost_weight"),
        (lambda crop, cost: nav_rs.plan(cost, START, GOAL, follow=CROSSED), "lookahead_min_m"),
        (lambda crop, cost: nav_rs.Integrator.diff_drive(0.05, 0.3, ticks_per_rev=0), "ticks_per_rev"),
        (lambda crop, cost: nav_rs.Integrator.kiwi3(0.03, 0.1, KIWI_ANGLES, ticks_per_rev=0), "ticks_per_rev"),
        (lambda crop, cost: nav_rs.Sim(nav_rs.room(6.0, 0.05), START, {"controller": RPP_TYPO}), "folow"),
        (lambda crop, cost: nav_rs.Sim(nav_rs.room(6.0, 0.05), START, {"controller": RPP_MPPI}), "mppi"),
        # 1e7 x 1e7 cells: allocated whole, it would abort the interpreter.
        (lambda crop, cost: nav_rs.room(1e4, 1e-3), "cells"),
        (lambda crop, cost: nav_rs.plan(nav_rs.room(6.0, 0.05), START, GOAL, turning=False), "turning"),
        (lambda crop, cost: nav_rs.LogitGrid(np.zeros((2, 2), np.int8), 0.05, (2e5, 0.0)), "within"),
        (lambda crop, cost: nav_rs.room(4e5, 100.0), "within"),
    ],
)
def test_a_parameter_set_or_grid_the_bindings_refuse_raises(open_crop, cost, call, field):
    with pytest.raises(ValueError, match=field):
        call(open_crop, cost)


def test_a_pose_point_or_path_point_far_past_any_map_is_refused(world, cost):
    # The path checks walk a segment cell by cell: a point at 1e300 m would never return.
    far = np.array([[0.0, 0.0], [1e300, 0.0]])
    sim = nav_rs.Sim(world, (-2.0, 0.0, 0.0))
    for what, call in [
        ("crop centre", lambda: nav_rs.crop_costmap(world, -1e300, 0.0, 40)),
        ("sim start", lambda: nav_rs.Sim(world, (-1e300, 0.0, 0.0))),
        ("sim goal", lambda: sim.set_goal((1e300, 0.0, 0.0))),
        ("nearest_free point", lambda: nav_rs.nearest_free(world, 1e300, 0.0, 0.3, 1.0)),
        ("first_blocked path", lambda: nav_rs.first_blocked(far, cost, BOX)),
        ("unknown_m path", lambda: nav_rs.unknown_m(nav_rs.room(6.0, 0.05), far)),
    ]:
        try:
            call()
        except ValueError as e:
            assert "within" in str(e), f"{what}: {e}"
        else:
            pytest.fail(f"{what}: not refused")


def test_a_sweep_the_guard_cannot_sample_is_unsweepable_not_a_collision(open_crop):
    out = nav_rs.guard((0.2, 0.0), (0.0, 0.0, 0.0), open_crop, {"footprint": BOX, "sample_s": 0.0})
    assert (out.verdict, out.reason, out.cmd) == ("stopped", "unsweepable", (0.0, 0.0))
