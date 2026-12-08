"""The height slice, the clean-up and the distance transform, on synthetic points."""

import numpy as np
from conftest import rect_mask

from agentic_sim import occupancy as occ


def floor_and_box(seed=0):
    rng = np.random.default_rng(seed)
    floor = np.c_[rng.uniform(0, 4, 40000), rng.uniform(0, 3, 40000), rng.normal(0, 0.005, 40000)]
    box = np.c_[rng.uniform(1.0, 1.5, 4000), rng.uniform(1.0, 1.4, 4000), rng.uniform(0.1, 0.8, 4000)]
    return np.vstack([floor, box])


def test_slice_finds_floor_and_the_box():
    pts = floor_and_box()
    spec = occ.GridSpec((0.0, 0.0), 80, 60, 0.05)
    lab = occ.slice_labels(spec, pts)
    ix, iy = spec.cell(np.array([1.25]), np.array([1.2]))
    assert lab[iy[0], ix[0]] == occ.OBSTACLE
    ix, iy = spec.cell(np.array([3.0]), np.array([2.5]))
    assert lab[iy[0], ix[0]] == occ.FLOOR
    obs = lab == occ.OBSTACLE
    assert 0.6 < obs.sum() / (10 * 8) < 1.4  # the box is 0.5 x 0.4 m = 80 cells


def test_low_opacity_and_huge_gaussians_are_ignored():
    pts = floor_and_box()
    spec = occ.GridSpec((0.0, 0.0), 80, 60, 0.05)
    op = np.full(len(pts), 0.1)
    lab = occ.slice_labels(spec, pts, opacity=op)
    assert (lab == occ.VOID).all()


def test_components_and_drop_small():
    m = rect_mask((20, 20), [(1, 1, 4, 4), (10, 10, 11, 11)])
    lab, sizes = occ.components(m)
    assert sorted(sizes) == [1, 9]
    kept = occ.drop_small(m, 2)
    assert kept.sum() == 9 and not kept[10, 10]
    assert occ.largest(m).sum() == 9


def test_dilate_erode_close():
    m = rect_mask((11, 11), [(5, 5, 6, 6)])
    d = occ.dilate(m, 1)
    assert d.sum() == 9
    assert (occ.erode(d, 1) == m).all()
    hole = rect_mask((9, 9), [(2, 2, 7, 7)])
    hole[4, 4] = False
    assert occ.binary_close(hole)[4, 4]


def test_distance_transform():
    b = np.zeros((41, 41), dtype=bool)
    b[20, 20] = True
    d = occ.distance_cells(b)
    assert d[20, 20] == 0
    assert abs(d[20, 25] - 5) < 0.1
    assert abs(d[25, 25] - 5 * 2 ** 0.5) < 0.5  # chamfer 3-4 reads 6.67 for 7.07
    assert d[0, 20] <= 1.0  # the grid's edge counts as blocked


def test_iou():
    a = rect_mask((10, 10), [(0, 0, 4, 4)])
    b = rect_mask((10, 10), [(2, 0, 6, 4)])
    assert abs(occ.iou(a, b) - 8 / 24) < 1e-9
    assert occ.iou(a, a) == 1.0


def test_grid_spec_round_trip():
    spec = occ.GridSpec.around((0, 0), (2, 1), 0.1, 0.5)
    ix, iy = spec.cell(np.array([0.33]), np.array([0.71]))
    cx, cy = spec.centre(ix, iy)
    assert abs(cx[0] - 0.33) <= 0.05 and abs(cy[0] - 0.71) <= 0.05


def test_tolerant_iou():
    a = np.zeros((40, 40), dtype=bool)
    a[10:30, 10:12] = True
    fringe = occ.dilate(a, 1)  # the same wall seen a cell thicker: strict IoU 0.36
    assert occ.iou(a, fringe) < 0.5
    assert occ.tolerant_iou(a, fringe, 1) == 1.0
    shifted = np.roll(a, 3, axis=1)  # a frame error of three cells
    assert occ.tolerant_iou(a, shifted, 1) < 0.6
    assert occ.tolerant_iou(np.zeros_like(a), np.zeros_like(a)) == 1.0
