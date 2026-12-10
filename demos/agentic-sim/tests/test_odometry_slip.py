"""Encoders, the slip burst, gyro yaw and dead reckoning, without nav_rs."""

import math

import numpy as np
import pytest

from agentic_sim import sensors


def test_quantise_and_encoders():
    e = sensors.Encoders(4096)
    assert e.update(0.0, 0.0, 0.0) == (0, 0)
    assert e.update(2 * math.pi, math.pi, 0.1) == (4096, 2048)


def test_slip_burst_scales_only_inside_the_window():
    e = sensors.Encoders(4096, sensors.SlipBurst(1.0, 1.0, 1.5, 1.0))
    e.update(0.0, 0.0, 0.0)
    l1, r1 = e.update(2 * math.pi, 2 * math.pi, 0.5)  # before
    l2, r2 = e.update(4 * math.pi, 4 * math.pi, 1.5)  # inside
    l3, r3 = e.update(6 * math.pi, 6 * math.pi, 2.5)  # after
    assert (l1, r1) == (4096, 4096)
    assert (l2 - l1, r2 - r1) == (6144, 4096)
    assert (l3 - l2, r3 - r2) == (4096, 4096)


def test_dead_reckon_straight_and_turn():
    r, track, tpr = 0.05, 0.26, 4096
    per_m = tpr / (2 * math.pi * r)
    ticks = [(0, 0), (int(per_m), int(per_m))]
    x, y, th = sensors.diff_drive_dead_reckon(ticks, r, track, tpr)[-1]
    assert x == pytest.approx(1.0, abs=1e-3) and abs(y) < 1e-9 and th == 0.0
    arc = math.pi / 2 * track / 2  # a quarter turn in place
    n = int(round(arc * per_m))
    x, y, th = sensors.diff_drive_dead_reckon([(0, 0), (-n, n)], r, track, tpr)[-1]
    assert th == pytest.approx(math.pi / 2, abs=1e-3) and math.hypot(x, y) < 1e-6


def test_distance_yaw_odometry():
    o = sensors.DistanceYawOdometry()
    o.update(0.0, 0.0)
    for k in range(1, 101):
        p = o.update(k * 0.01 * math.pi / 2, k * math.pi / 200)  # a quarter circle of radius 1
    assert p[0] == pytest.approx(1.0, abs=0.01) and p[1] == pytest.approx(1.0, abs=0.01)


def test_gyro_is_seeded_and_biased():
    a, b = sensors.GyroYaw(seed=1, sigma=0.01), sensors.GyroYaw(seed=1, sigma=0.01)
    assert [a.update(0.1, 0.01) for _ in range(10)] == [b.update(0.1, 0.01) for _ in range(10)]
    g = sensors.GyroYaw(sigma=0.0, bias=0.01)
    for _ in range(100):
        g.update(0.0, 0.01)
    assert g.yaw == pytest.approx(0.01)


def test_grid_raycast_and_noise():
    occ = np.zeros((40, 40), dtype=bool)
    occ[:, 30] = True
    r = sensors.grid_raycast(occ, 0.05, (0.0, 0.0), (0.5, 1.0, 0.0), np.array([0.0, math.pi]), 3.0)
    assert r[0] == pytest.approx(1.0, abs=0.05)
    assert r[1] == pytest.approx(0.5, abs=0.05)  # leaving the grid is a hit
    n = sensors.ScanNoise(seed=0, sigma=0.0, dropout=1.0)
    assert np.isnan(n.apply(r)).all()  # a dropout is invalid (NaN), not "no return" (inf)
    n = sensors.ScanNoise(seed=0, sigma=0.0, dropout=0.0, max_range=0.8)
    out = n.apply(r)
    assert np.isinf(out[0]) and out[1] == pytest.approx(r[1])  # past the range: no return


def test_beam_angles():
    a0, step, a = sensors.beam_angles(240)
    assert len(a) == 240 and step == pytest.approx(2 * math.pi / 240) and a[0] == a0
