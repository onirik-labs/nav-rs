"""Rectangle merge: an exact cover with no overlap."""

import numpy as np
import pytest
from conftest import rect_mask

from agentic_sim import occupancy as occ


def paint(shape, rects):
    out = np.zeros(shape, dtype=int)
    for x0, y0, x1, y1 in rects:
        out[y0:y1, x0:x1] += 1
    return out


@pytest.mark.parametrize("seed", range(6))
def test_exact_cover_no_overlap(seed):
    rng = np.random.default_rng(seed)
    m = rng.random((30, 40)) < 0.35
    m = occ.binary_close(m)
    rects = occ.rect_merge(m)
    cover = paint(m.shape, rects)
    assert cover.max() <= 1
    assert ((cover == 1) == m).all()


def test_a_rectangle_is_one_box():
    m = rect_mask((10, 10), [(2, 3, 8, 7)])
    assert occ.rect_merge(m) == [(2, 3, 8, 7)]


def test_an_l_is_two_boxes():
    m = rect_mask((10, 10), [(0, 0, 6, 2), (0, 2, 2, 6)])
    assert len(occ.rect_merge(m)) == 2
