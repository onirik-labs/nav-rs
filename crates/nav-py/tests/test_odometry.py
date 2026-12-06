import math

import numpy as np
import pytest

import nav_rs

T0 = 1_700_000_000_000_000_000  # a host-epoch instant: stamps from zero are refused
STEP_NS = 100_000_000


def diff():
    return nav_rs.Integrator.diff_drive(wheel_radius_m=0.065, track_width_m=0.5)


def test_a_straight_drive_moves_along_x():
    odo = diff()
    assert odo.wheels == 2
    odo.update(T0, [0, 0])
    per_rev = 4096
    out = None
    for i in range(1, 11):
        out = odo.update(T0 + i * STEP_NS, [i * per_rev // 10, i * per_rev // 10])
    assert out.pose[0] == pytest.approx(2 * math.pi * 0.065, rel=1e-3)
    assert abs(out.pose[1]) < 1e-9 and abs(out.pose[2]) < 1e-9
    assert out.moving and out.distance_m == pytest.approx(out.pose[0], rel=1e-3)
    assert out.cov.shape == (3, 3) and out.cov[0, 0] > 0.0


def test_a_counter_clockwise_turn_runs_the_right_wheel_faster():
    odo = diff()
    odo.update(T0, [0, 0])
    out = odo.update(T0 + STEP_NS, [-100, 100])
    assert out.pose[2] > 0.0 and out.twist[2] > 0.0 and abs(out.twist[0]) < 1e-9


def test_a_stamp_that_does_not_advance_is_refused():
    odo = diff()
    odo.update(T0, [0, 0])
    with pytest.raises(ValueError, match="non-monotonic"):
        odo.update(T0, [1, 1])


def test_a_stamp_from_a_clock_that_starts_at_zero_is_refused():
    with pytest.raises(ValueError, match="epoch"):
        diff().update(5, [0, 0])


def test_too_few_channels_are_refused():
    with pytest.raises(ValueError, match="channels"):
        diff().update(T0, [0])


def test_kiwi3_spins_in_place_on_equal_rates():
    odo = nav_rs.Integrator.kiwi3(0.05, 0.1, [math.radians(a) for a in (150.0, -90.0, 30.0)])
    assert odo.wheels == 3
    odo.update(T0, [0, 0, 0])
    out = odo.update(T0 + STEP_NS, [50, 50, 50])
    assert out.pose[2] != 0.0 and abs(out.pose[0]) < 1e-9 and abs(out.pose[1]) < 1e-9


@pytest.mark.parametrize("radius, track", [(0.0, 0.5), (0.065, -1.0)])
def test_a_bad_geometry_is_refused(radius, track):
    with pytest.raises(ValueError):
        nav_rs.Integrator.diff_drive(radius, track)
