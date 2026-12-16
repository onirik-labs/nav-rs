import numpy as np
import pytest

import nav_rs


def test_logit_grid_round_trips_its_cells_and_placement():
    cells = np.arange(12, dtype=np.int8).reshape(3, 4)
    g = nav_rs.LogitGrid(cells, 0.5, origin=(1.0, -2.0))
    assert (g.width, g.height, g.res, g.origin) == (4, 3, 0.5, (1.0, -2.0))
    assert np.array_equal(g.data, cells)
    assert np.array_equal(np.asarray(g), cells)
    assert g.data.dtype == np.int8


def test_row_zero_is_the_lowest_y():
    cells = np.zeros((3, 4), dtype=np.int8)
    cells[2, 1] = 7
    g = nav_rs.LogitGrid(cells, 1.0)
    assert g.cell_of(1.5, 2.5) == (1, 2)
    assert g.at(1.5, 2.5) == 7
    assert g.center(1, 2) == (1.5, 2.5)
    assert g.cell_of(-0.1, 0.0) is None and g.at(9.0, 9.0) is None


def test_a_noncontiguous_array_keeps_its_logical_order():
    cells = np.arange(12, dtype=np.int8).reshape(3, 4)
    g = nav_rs.LogitGrid(np.asfortranarray(cells), 1.0)
    assert np.array_equal(g.data, cells)
    t = nav_rs.CostGrid(np.ascontiguousarray(cells.astype(np.uint8).T).T, 1.0)
    assert np.array_equal(t.data, cells.astype(np.uint8))


def test_the_dtype_is_strict():
    with pytest.raises(TypeError):
        nav_rs.LogitGrid(np.zeros((2, 2), dtype=np.float64), 0.1)
    with pytest.raises(TypeError):
        nav_rs.CostGrid(np.zeros((2, 2), dtype=np.int8), 0.1)


@pytest.mark.parametrize(
    "shape, res",
    [((2, 2), 0.0), ((2, 2), -1.0), ((2, 2), float("nan")), ((0, 3), 0.1)],
    ids=["res-zero", "res-negative", "res-nan", "empty"],
)
def test_a_bad_resolution_or_an_empty_grid_is_refused(shape, res):
    with pytest.raises(ValueError):
        nav_rs.LogitGrid(np.zeros(shape, dtype=np.int8), res)


def test_grid_data_is_a_copy():
    g = nav_rs.LogitGrid(np.zeros((2, 2), dtype=np.int8), 1.0)
    g.data[0, 0] = 5
    assert g.data[0, 0] == 0


def test_occupancy_decodes_unknown_occupied_and_free_and_keeps_the_resolution():
    occ = np.array([[-1, 0], [100, 51]], dtype=np.int8)
    g = nav_rs.LogitGrid.from_occupancy(occ, 0.05)
    assert g.res == 0.05  # not the f32 of 0.05
    d = g.data
    assert d[0, 0] == nav_rs.GRID_UNKNOWN
    assert d[0, 1] <= 0 and d[1, 0] > 0 and d[1, 1] > 0
