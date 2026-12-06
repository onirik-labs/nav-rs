import math

import numpy as np
import pytest

import nav_rs
from conftest import BOX

SQUARE = [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)]


def test_zone_layer_reports_what_it_was_built_from():
    z = nav_rs.ZoneLayer([SQUARE], margin_m=0.2, revision=7)
    assert (len(z), z.margin_m, z.revision) == (1, 0.2, 7)
    assert z.polygons == [[list(p) for p in SQUARE]]


def test_paint_writes_occupied_cells_and_returns_the_mask(world):
    z = nav_rs.ZoneLayer([SQUARE], margin_m=0.0)
    painted, mask = z.paint(world)
    assert mask.dtype == np.bool_ and mask.shape == (world.height, world.width)
    assert painted.at(1.5, 1.5) > 0 and world.at(1.5, 1.5) <= 0, "the input grid is not edited"
    assert mask[painted.cell_of(1.5, 1.5)[::-1]]
    assert 400 <= mask.sum() <= 500  # 1 m^2 at 5 cm cells, edges included


@pytest.mark.parametrize(
    "polygons, margin",
    [
        ([[(0, 0), (1, 1)]], 0.1),  # two vertices
        ([[(0, 0), (1, 1), (1, 0), (0, 1)]], 0.1),  # a bow tie
        ([SQUARE], -1.0),  # negative margin
        ([SQUARE], 5.0),  # margin over the cap
    ],
)
def test_a_zone_the_stack_could_not_enforce_is_refused(polygons, margin):
    with pytest.raises(ValueError):
        nav_rs.ZoneLayer(polygons, margin_m=margin)


def test_zone_distance_is_geometry_only():
    z = nav_rs.ZoneLayer([SQUARE], margin_m=0.0)
    assert z.distance_m({"radius_m": 0.1}, 0.0, 1.5, 0.0) == pytest.approx(0.9)
    assert z.distance_m({"radius_m": 0.1}, 1.5, 1.5, 0.0) == 0.0
    assert math.isinf(nav_rs.ZoneLayer([]).distance_m(BOX, 0.0, 0.0, 0.0))


def _half_known():
    g = np.full((60, 60), nav_rs.GRID_UNKNOWN, dtype=np.int8)
    g[:, :30] = -10  # the left half seen free
    return nav_rs.LogitGrid(g, 0.1, origin=(-3.0, -3.0))


def test_frontiers_sit_where_the_free_floor_meets_the_unknown():
    fs = nav_rs.frontiers(_half_known(), (-2.0, 0.0, 0.0), clearance=0.1, min_cells=4)
    assert fs, "a free half beside an unseen half has a frontier"
    f = fs[0]
    assert f.cells >= 4
    assert f.goal[0] < 0.0, "the goal stands on the seen side"
    assert f.distance_m == pytest.approx(math.hypot(f.goal[0] + 2.0, f.goal[1]))
    assert [x.distance_m for x in fs] == sorted(x.distance_m for x in fs)


def test_a_fully_seen_room_has_no_frontier(world):
    assert nav_rs.frontiers(world, (-2.0, 0.0, 0.0)) == []


def test_grid_queries(world):
    assert nav_rs.known_free(world, -2.0, 0.0, 0.3)
    assert not nav_rs.known_free(world, 0.0, 0.0, 0.3)
    assert nav_rs.occupied_within(world, 0.3, 0.0, 0.5) is not None
    assert nav_rs.occupied_within(world, -2.0, 0.0, 0.5) is None
    near = nav_rs.nearest_free(world, 0.0, 0.0, 0.1, 1.0)
    assert near is not None and abs(near[0]) > 0.1
    over_unknown = nav_rs.LogitGrid(np.full((10, 10), nav_rs.GRID_UNKNOWN, dtype=np.int8), 0.1)
    assert nav_rs.unknown_m(over_unknown, [[0.1, 0.5], [0.9, 0.5]]) == pytest.approx(0.8, abs=0.11)
    assert nav_rs.unknown_m(world, [[-2.0, 0.0], [-1.0, 0.0]]) == 0.0
