import numpy as np
import pytest

import nav_rs

BOX = nav_rs.reference_footprint()


@pytest.fixture
def world():
    """A 6 m room, 5 cm cells, centred on the origin, with a wall across it and a gap above."""
    return nav_rs.room(6.0, 0.05, [(-0.1, -3.0, 0.1, 1.5)])


@pytest.fixture
def cost(world):
    return nav_rs.costmap(world, {"footprint": BOX})


@pytest.fixture
def open_crop():
    """A cost crop of an empty room: nothing to hit."""
    return nav_rs.costmap(nav_rs.room(6.0, 0.05), {"footprint": BOX})


def straight_path(x0=-2.0, x1=2.0, y=0.0, n=81):
    return np.stack([np.linspace(x0, x1, n), np.full(n, y)], axis=1)
