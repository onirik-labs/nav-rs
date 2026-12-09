import numpy as np
import pytest

import nav_rs
from conftest import BOX

START, GOAL = (-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)


def test_costmap_marks_walls_lethal_and_rings_them(world):
    cost = nav_rs.costmap(world, {"footprint": BOX})
    assert cost.data.dtype == np.uint8
    assert (cost.width, cost.height, cost.res, cost.origin) == (world.width, world.height, world.res, world.origin)
    assert cost.at(0.0, 0.0) == nav_rs.COST_LETHAL
    assert cost.at(0.25, 0.0) == nav_rs.COST_INSCRIBED or cost.at(0.25, 0.0) < nav_rs.COST_INSCRIBED
    assert cost.at(-2.0, 0.0) == nav_rs.COST_FREE


def test_costmap_rejects_a_bad_parameter_and_an_unknown_key(world):
    with pytest.raises(ValueError):
        nav_rs.costmap(world, {"inflation_radius_m": 99.0})
    with pytest.raises(ValueError):
        nav_rs.costmap(world, {"inflation_radius": 0.5})


def test_forbid_makes_unseen_space_unenterable():
    g = nav_rs.LogitGrid(np.full((20, 20), nav_rs.GRID_UNKNOWN, dtype=np.int8), 0.05)
    traverse = nav_rs.costmap(g)
    forbid = nav_rs.costmap(g, {"unknown_policy": "Forbid"})
    assert traverse.at(0.5, 0.5) < nav_rs.COST_INSCRIBED
    assert forbid.at(0.5, 0.5) == nav_rs.COST_NO_INFORMATION


def test_crop_is_aligned_to_the_world_and_sized_in_cells(world):
    crop = nav_rs.crop_costmap(world, 0.0, 0.0, 40, {"footprint": BOX})
    assert (crop.width, crop.height) == (40, 40)
    assert crop.res == world.res
    assert crop.at(0.0, 0.0) == nav_rs.COST_LETHAL
    with pytest.raises(ValueError):
        nav_rs.crop_costmap(world, 0.0, 0.0, 0)


def test_plan_goes_round_the_wall(cost):
    path = nav_rs.plan(cost, START, GOAL, plan={"footprint": BOX})
    assert path.shape[1] == 2 and path.dtype == np.float64
    assert np.allclose(path[0], START[:2]) and np.allclose(path[-1], GOAL[:2], atol=0.3)
    assert path[:, 1].max() > 1.5, "the only way is over the wall's end"
    assert nav_rs.first_blocked(path, cost, BOX) is None
    assert nav_rs.path_length(path) > 4.0


def test_a_straight_line_through_the_wall_is_blocked(cost):
    straight = np.array([[-2.0, 0.0], [2.0, 0.0]])
    hit = nav_rs.first_blocked(straight, cost, BOX)
    assert hit is not None and -0.7 < hit[0] < 0.0
    assert nav_rs.path_length(straight) == pytest.approx(4.0)


def test_plan_error_carries_a_name_and_a_stable_code(cost):
    with pytest.raises(nav_rs.PlanError, match="goal_off_grid") as e:
        nav_rs.plan(cost, START, (50.0, 0.0, 0.0))
    assert e.value.code == 2 and e.value.from_start is False
    with pytest.raises(nav_rs.PlanError, match="start_in_lethal") as e:
        nav_rs.plan(cost, (0.0, 0.0, 0.0), GOAL)
    assert e.value.code == 3 and e.value.recoverable in (True, False) and e.value.keepout is False
    assert e.value.from_start is True


def test_plain_astar_ignores_headings(cost):
    a = nav_rs.plan(cost, START, GOAL, turning=False, plan={"footprint": BOX})
    assert np.allclose(a[0], START[:2])


def test_plan_on_logits_honours_a_keepout_zone(world):
    cost_params = {"footprint": BOX}
    free = nav_rs.plan(world, START, GOAL, cost=cost_params, plan={"footprint": BOX})
    zone = nav_rs.ZoneLayer([[(-0.5, 1.5), (0.5, 1.5), (0.5, 3.0), (-0.5, 3.0)]], margin_m=0.1)
    with pytest.raises(nav_rs.PlanError) as e:
        nav_rs.plan(world, START, GOAL, cost=cost_params, plan={"footprint": BOX}, zones=zone)
    assert e.value.keepout and e.value.code == 9  # the zone shuts the only gap
    assert free.shape[0] > 2


def test_cost_and_zones_do_not_apply_to_a_cost_grid(cost):
    with pytest.raises(ValueError):
        nav_rs.plan(cost, START, GOAL, cost={})
    with pytest.raises(TypeError):
        nav_rs.plan(np.zeros((3, 3)), START, GOAL)


def test_a_path_may_be_a_list_of_pairs(cost):
    assert nav_rs.path_length([[0.0, 0.0], [3.0, 4.0]]) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        nav_rs.path_length(np.zeros((3, 3)))
