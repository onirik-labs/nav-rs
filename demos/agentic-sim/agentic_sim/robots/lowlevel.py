"""Pure math between a twist and the wheels and joints: no mujoco, unit-tested.

- `diff_wheels` / `diff_twist`: a two-wheel differential base and its inverse.
- `Ramp`: the admitted twist ramped up at the base's acceleration limits before the wheels see
  it; a lower or zero twist is followed at once, so the wheels never get more than the guard gave.
- `YawRatePI`: the skid-steer yaw-rate loop closed on the gyro, with anti-windup and a reset at
  rest.
- `skid_wheels`: four-wheel skid steer with an effective track.
- `leg_pd`: joint hold with MuJoCo's bias force added, clipped to the motor's range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def diff_wheels(v: float, w: float, radius: float, half_track: float) -> tuple[float, float]:
    """Wheel speeds `(left, right)` in rad/s for a twist `(v, w)`."""
    return (v - w * half_track) / radius, (v + w * half_track) / radius


def diff_twist(w_left: float, w_right: float, radius: float, half_track: float) -> tuple[float, float]:
    """The twist `(v, w)` of wheel speeds `(left, right)`: the inverse of `diff_wheels`."""
    v = radius * (w_left + w_right) / 2.0
    w = radius * (w_right - w_left) / (2.0 * half_track)
    return v, w


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def within(x: float, target: float) -> bool:
    """`x` lies between 0 and `target` (same sign, magnitude at most the target's)."""
    return x == 0.0 or (x * target > 0.0 and abs(x) <= abs(target) + 1e-12)


def _up_only(x: float, target: float, step: float) -> float:
    if not within(x, target):  # the target is lower, zero or of the other sign: follow it down at once
        x = target if x * target > 0.0 else 0.0
    return x + clamp(target - x, -step, step)


@dataclass
class Ramp:
    """Moves each component of a twist up toward its target by at most `a_lin * dt` and
    `a_ang * dt` per call, and down to it at once (through zero when the sign changes); clamps it
    to `v_max`, `w_max`. So every output lies between 0 and the target: the base never runs
    faster, or longer, than the twist it was given."""

    v_max: float
    w_max: float
    a_lin: float
    a_ang: float
    v: float = 0.0
    w: float = 0.0

    def step(self, target: tuple[float, float], dt: float) -> tuple[float, float]:
        tv = clamp(target[0], -self.v_max, self.v_max)
        tw = clamp(target[1], -self.w_max, self.w_max)
        self.v = _up_only(self.v, tv, self.a_lin * dt)
        self.w = _up_only(self.w, tw, self.a_ang * dt)
        return self.v, self.w


@dataclass
class YawRatePI:
    """`w_eff = w_cmd + kp e + ki I`, `e = w_cmd - gyro_z`. The integral is clamped so that
    `|ki I| <= i_cap` and reset when the command is zero."""

    kp: float = 0.8
    ki: float = 2.0
    i_cap: float = 1.0
    integral: float = 0.0

    def step(self, v_cmd: float, w_cmd: float, gyro_z: float, dt: float) -> float:
        if v_cmd == 0.0 and w_cmd == 0.0:
            self.integral = 0.0
            return 0.0
        e = w_cmd - gyro_z
        self.integral += e * dt
        if self.ki > 0.0:
            lim = self.i_cap / self.ki
            self.integral = clamp(self.integral, -lim, lim)
        return w_cmd + self.kp * e + self.ki * self.integral


def skid_wheels(v: float, w_eff: float, track_eff: float, radius: float) -> tuple[float, float]:
    """Wheel speeds `(left side, right side)` in rad/s for skid steer."""
    return (v - w_eff * track_eff / 2.0) / radius, (v + w_eff * track_eff / 2.0) / radius


def leg_pd(q_star: float, q: float, qdot: float, kp: float, kd: float, bias: float, lo: float, hi: float) -> float:
    """Joint torque `kp (q* - q) - kd qdot + bias`, clipped to `[lo, hi]`."""
    return clamp(kp * (q_star - q) - kd * qdot + bias, lo, hi)


def wheel_torque(w_star: float, w_meas: float, kv: float, limit: float) -> float:
    """A wheel speed loop on a torque motor: `kv (w* - w)`, clipped to `+-limit`."""
    return clamp(kv * (w_star - w_meas), -limit, limit)


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi
