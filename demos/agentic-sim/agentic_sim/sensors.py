"""Sensors: wheel encoders with a slip model, gyro yaw, and the range scan.

The pure parts (quantisation, slip scaling, gyro integration, scan noise, a grid ray cast for the
fakes) are numpy only. `mujoco_scan` imports mujoco lazily and runs on the GPU host.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

TWO_PI = 2.0 * math.pi


def beam_angles(n: int = 240, fov: float = TWO_PI) -> tuple[float, float, np.ndarray]:
    """`(angle_min, angle_step, angles)` of an `n`-beam scan over `fov`, counter-clockwise from
    behind the base."""
    step = fov / n
    amin = -fov / 2.0 if fov < TWO_PI else -math.pi
    return amin, step, amin + step * np.arange(n)


def quantise(angle_rad: float, ticks_per_rev: int) -> int:
    """Encoder ticks for a wheel angle (rounded toward minus infinity)."""
    return int(math.floor(angle_rad / TWO_PI * ticks_per_rev))


@dataclass
class SlipBurst:
    """A slip burst on the encoders: from `t0` for `duration` seconds, each side's wheel motion
    is read `scale` times what it was."""

    t0: float
    duration: float
    scale_left: float
    scale_right: float

    def active(self, t: float) -> bool:
        return self.t0 <= t < self.t0 + self.duration


@dataclass
class Encoders:
    """Wheel angles to integer ticks per side, with the slip scaling applied to the motion read
    during a burst. Angles are in radians, the mean of a side's wheels."""

    ticks_per_rev: int = 4096
    burst: Optional[SlipBurst] = None
    _true: Optional[tuple[float, float]] = None
    _read: list[float] = field(default_factory=lambda: [0.0, 0.0])

    def update(self, left: float, right: float, t: float) -> tuple[int, int]:
        if self._true is None:
            self._true = (left, right)
            self._read = [left, right]
        dl, dr = left - self._true[0], right - self._true[1]
        if self.burst is not None and self.burst.active(t):
            dl *= self.burst.scale_left
            dr *= self.burst.scale_right
        self._read[0] += dl
        self._read[1] += dr
        self._true = (left, right)
        return quantise(self._read[0], self.ticks_per_rev), quantise(self._read[1], self.ticks_per_rev)


@dataclass
class GyroYaw:
    """Yaw from integrating a gyro's z rate, with seeded white noise and a constant bias."""

    seed: int = 0
    sigma: float = 0.002
    bias: float = 0.0
    yaw: float = 0.0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def update(self, rate: float, dt: float) -> float:
        noisy = rate + self.bias + (self.rng.normal(0.0, self.sigma) if self.sigma > 0 else 0.0)
        self.yaw += noisy * dt
        return self.yaw


@dataclass
class DistanceYawOdometry:
    """Dead reckoning from a travelled-distance counter and an absolute yaw (the gyro's): each
    update advances along the mean heading of the step."""

    pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    _dist: Optional[float] = None

    def update(self, distance: float, yaw: float) -> tuple[float, float, float]:
        if self._dist is None:
            self._dist = distance
            self.pose = (self.pose[0], self.pose[1], yaw)
            return self.pose
        d = distance - self._dist
        self._dist = distance
        x, y, th = self.pose
        mid = th + 0.5 * math.atan2(math.sin(yaw - th), math.cos(yaw - th))
        self.pose = (x + d * math.cos(mid), y + d * math.sin(mid), yaw)
        return self.pose


def diff_drive_dead_reckon(ticks: Sequence[tuple[int, int]], radius: float, track: float, tpr: int):
    """Poses dead-reckoned from a sequence of cumulative `(left, right)` ticks: the reference the
    tests hold the integrator to, with no nav_rs needed."""
    x = y = th = 0.0
    out = [(x, y, th)]
    for (l0, r0), (l1, r1) in zip(ticks, ticks[1:]):
        dl = (l1 - l0) / tpr * TWO_PI * radius
        dr = (r1 - r0) / tpr * TWO_PI * radius
        d, dth = (dl + dr) / 2.0, (dr - dl) / track
        mid = th + dth / 2.0
        x, y, th = x + d * math.cos(mid), y + d * math.sin(mid), th + dth
        out.append((x, y, th))
    return out


@dataclass
class ScanNoise:
    """Gaussian range noise, dropouts and the cutoff, from one seeded generator. A dropout is an
    invalid reading (NaN, REP 117), which the mapper neither marks nor clears; a ray that hit
    nothing within the range is `inf` (no return). A dropout as `inf` cleared out to the range
    through the wall it should have hit, and hollowed solid boxes in the map."""

    seed: int = 0
    sigma: float = 0.01
    dropout: float = 0.01
    max_range: float = 6.0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def apply(self, ranges: np.ndarray) -> np.ndarray:
        r = np.asarray(ranges, dtype=np.float64).copy()
        n = len(r)
        noise = self.rng.normal(0.0, self.sigma, n) if self.sigma > 0 else np.zeros(n)
        drop = self.rng.random(n) < self.dropout
        r = r + noise
        r[~np.isfinite(r) | (r >= self.max_range)] = np.inf
        r[drop | (r <= 0.0)] = np.nan
        return r


def grid_raycast(occupied: np.ndarray, res: float, origin: Sequence[float], pose: Sequence[float],
                 angles: np.ndarray, max_range: float, step: Optional[float] = None) -> np.ndarray:
    """Ranges from `pose` along `angles` (base frame) to the first occupied cell of a boolean
    grid (`occupied[iy, ix]`, row 0 the lowest y); `inf` for no hit within `max_range`. Leaving
    the grid counts as a hit, the captured area's rim."""
    step = res / 2.0 if step is None else step
    x, y, th = pose
    ds = np.arange(step, max_range + step, step)
    a = th + np.asarray(angles)
    px = x + np.cos(a)[:, None] * ds[None, :]
    py = y + np.sin(a)[:, None] * ds[None, :]
    ix = np.floor((px - origin[0]) / res).astype(np.int64)
    iy = np.floor((py - origin[1]) / res).astype(np.int64)
    h, w = occupied.shape
    off = (ix < 0) | (iy < 0) | (ix >= w) | (iy >= h)
    hit = off.copy()
    inside = ~off
    hit[inside] = occupied[iy[inside], ix[inside]]
    first = np.where(hit.any(1), hit.argmax(1), -1)
    out = np.full(len(a), np.inf)
    ok = first >= 0
    out[ok] = ds[first[ok]]
    out[out > max_range] = np.inf
    return out


def mujoco_scan(model, data, origin: Sequence[float], yaw: float, angles: np.ndarray, max_range: float,
                group: int = 1) -> np.ndarray:  # pragma: no cover - GPU host
    """Ranges by MuJoCo ray casts from `origin` (world, metres) at heading `yaw`, seeing only geom
    group `group` (world boxes and props): the robot never sees itself. `mj_multiRay` where the
    installed mujoco has it, else one `mj_ray` per beam."""
    import mujoco

    n = len(angles)
    groups = np.zeros(6, dtype=np.uint8)
    groups[group] = 1
    pnt = np.asarray(origin, dtype=np.float64)
    a = yaw + np.asarray(angles)
    vec = np.stack([np.cos(a), np.sin(a), np.zeros(n)], axis=1).astype(np.float64)
    dist = np.full(n, -1.0)
    geomid = np.full(n, -1, dtype=np.int32)
    try:
        mujoco.mj_multiRay(model, data, pnt, vec.ravel(), groups, 1, -1, geomid, dist, n, max_range)
    except (AttributeError, TypeError):
        one = np.zeros(1, dtype=np.int32)
        for i in range(n):
            dist[i] = mujoco.mj_ray(model, data, pnt, vec[i], groups, 1, -1, one)
    out = np.where((dist < 0) | (dist > max_range), np.inf, dist)
    return out.astype(np.float64)
