"""The low-level control math: wheel kinematics, ramps, the yaw-rate loop, the leg stance."""

import math

import pytest

from agentic_sim.navlink import wrap
from agentic_sim.robots import lowlevel as ll
from agentic_sim.robots.go2w import Go2w, Go2wParams, spec_of


@pytest.mark.parametrize("v,w", [(0.3, 0.0), (0.0, 1.0), (0.2, -0.7), (-0.1, 0.4)])
def test_diff_drive_round_trip(v, w):
    wl, wr = ll.diff_wheels(v, w, 0.05, 0.13)
    v2, w2 = ll.diff_twist(wl, wr, 0.05, 0.13)
    assert v2 == pytest.approx(v) and w2 == pytest.approx(w)


def test_ramp_limits_rate_and_magnitude():
    r = ll.Ramp(0.5, 1.0, 1.0, 2.0)
    v, w = r.step((5.0, -5.0), 0.05)
    assert v == pytest.approx(0.05) and w == pytest.approx(-0.1)
    for _ in range(100):
        v, w = r.step((5.0, -5.0), 0.05)
    assert v == pytest.approx(0.5) and w == pytest.approx(-1.0)


def test_ramp_follows_a_lower_twist_at_once_and_never_exceeds_its_target():
    r = ll.Ramp(0.5, 1.0, 1.0, 2.0)
    for _ in range(100):
        r.step((0.4, 0.8), 0.05)
    assert r.step((0.0, 0.0), 0.05) == (0.0, 0.0), "a stop reaches the wheels on the same tick"
    for _ in range(100):
        r.step((0.4, 0.8), 0.05)
    assert r.step((0.1, 0.3), 0.05) == pytest.approx((0.1, 0.3)), "a cap reaches the wheels on the same tick"
    v, w = r.step((-0.3, -0.5), 0.05)  # a reversal passes through zero, then ramps up
    assert (v, w) == pytest.approx((-0.05, -0.1))
    targets = [(0.4, 0.8), (0.2, -0.6), (0.0, 0.5), (-0.4, 0.0), (0.35, 1.5), (0.1, 0.1)] * 30
    for tv, tw in targets:
        v, w = r.step((tv, tw), 0.05)
        assert ll.within(v, tv) and ll.within(w, min(tw, 1.0)), ((v, w), (tv, tw))


def test_yaw_pi_removes_a_constant_deficit_and_resets():
    pi = ll.YawRatePI()
    # a plant that turns at 70 % of what it is asked
    gyro = 0.0
    for _ in range(400):
        w_eff = pi.step(0.2, 0.5, gyro, 0.01)
        gyro = 0.7 * w_eff
    assert gyro == pytest.approx(0.5, abs=0.02)
    assert abs(pi.ki * pi.integral) <= pi.i_cap + 1e-12
    assert pi.step(0.0, 0.0, gyro, 0.01) == 0.0 and pi.integral == 0.0


def test_skid_and_pd_and_torque_clips():
    l, r = ll.skid_wheels(0.3, 0.0, 0.5, 0.09)
    assert l == pytest.approx(r) == pytest.approx(0.3 / 0.09)
    assert ll.leg_pd(1.0, 0.0, 0.0, 80.0, 4.0, 0.0, -20.0, 20.0) == 20.0
    assert ll.wheel_torque(10.0, 0.0, 1.5, 3.0) == 3.0
    assert abs(wrap(3 * math.pi)) == pytest.approx(math.pi)  # the demo's one wrap, in navlink


def test_go2w_stance_puts_the_wheel_under_the_hip():
    ahead, below = Go2w.stance_check(Go2wParams())
    assert abs(ahead) < 0.02
    assert 0.3 < below < 0.4


def test_go2w_spec():
    s = spec_of()
    assert s.odometry == "distance_gyro"
    fp = s.footprint
    assert fp["x_max_m"] > 0 > fp["x_min_m"] and fp["y_max_m"] > 0 > fp["y_min_m"]
    assert s.limits["v_max"] <= 1.0
