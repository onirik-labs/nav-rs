"""The nav panel: the live map and what the stack is doing on it, drawn as palette indices (pure
numpy; `palette.PALETTE` turns them into colours, `panels` adds the text).

Robot-centred, `view_m` across, north up. Layers, bottom to top: the map (free, inflation bands
near walls, walls, unknown), speed zones (fill and edge), keep-outs, frontier cells, the trail, the
plan, places, the dead-reckoned ghost with a line to the estimate, the goal, a refused goal
(crossed) with a ring at the hint, the robot's outline in the guard's verdict colour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from . import palette as P


@dataclass
class PanelState:
    """What one frame of the panel shows. Poses `(x, y, yaw)`, the map as logits."""

    map_data: np.ndarray
    map_res: float
    map_origin: tuple[float, float]
    est: tuple[float, float, float]
    footprint: dict[str, float]
    verdict: str = "admit"
    odom_only: Optional[tuple[float, float, float]] = None
    path: Optional[np.ndarray] = None
    goal: Optional[tuple[float, float, float]] = None
    trail: Sequence[tuple[float, float]] = ()
    zones: Sequence[dict[str, Any]] = ()
    keepouts: Sequence[dict[str, float]] = ()
    places: dict[str, Sequence[float]] = field(default_factory=dict)
    refused: Optional[tuple[float, float]] = None
    hint: Optional[tuple[float, float]] = None
    unknown: int = -128
    inflation_m: float = 0.6
    bands: Optional[np.ndarray] = None  # cached cost band per map cell


VERDICT_INDEX = {"admit": P.ADMIT, "slowed": P.SLOWED, "limited": P.SLOWED, "stopped": P.STOPPED}


class Canvas:
    def __init__(self, width: int, height: int, centre: Sequence[float], view_m: float):
        self.w, self.h = width, height
        self.ppm = width / view_m
        self.cx, self.cy = centre[0], centre[1]
        self.idx = np.full((height, width), P.UNKNOWN, dtype=np.uint8)

    def to_px(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        u = (np.asarray(x) - self.cx) * self.ppm + self.w / 2.0
        v = self.h / 2.0 - (np.asarray(y) - self.cy) * self.ppm
        return u, v

    def world_grid(self) -> tuple[np.ndarray, np.ndarray]:
        v, u = np.mgrid[0 : self.h, 0 : self.w]
        x = (u + 0.5 - self.w / 2.0) / self.ppm + self.cx
        y = (self.h / 2.0 - (v + 0.5)) / self.ppm + self.cy
        return x, y

    def dot(self, u: float, v: float, c: int, r: int = 0) -> None:
        iu, iv = int(round(u)), int(round(v))
        self.idx[max(0, iv - r) : max(0, iv + r + 1), max(0, iu - r) : max(0, iu + r + 1)] = c

    def line(self, x0, y0, x1, y1, c: int, width: int = 0) -> None:
        u0, v0 = self.to_px(x0, y0)
        u1, v1 = self.to_px(x1, y1)
        n = int(max(abs(u1 - u0), abs(v1 - v0))) + 1
        for s in np.linspace(0.0, 1.0, n + 1):
            u, v = u0 + s * (u1 - u0), v0 + s * (v1 - v0)
            if 0 <= u < self.w and 0 <= v < self.h:
                self.dot(u, v, c, width)

    def polyline(self, pts, c: int, width: int = 0, closed: bool = False) -> None:
        p = np.asarray(pts, dtype=float).reshape(-1, 2)
        seq = list(p) + ([p[0]] if closed and len(p) else [])
        for a, b in zip(seq[:-1], seq[1:]):
            self.line(a[0], a[1], b[0], b[1], c, width)

    def fill_poly(self, pts, c: int, where: Optional[np.ndarray] = None) -> None:
        x, y = self.world_grid()
        inside = np.zeros(x.shape, dtype=bool)
        p = np.asarray(pts, dtype=float).reshape(-1, 2)
        for i in range(len(p)):
            (ax, ay), (bx, by) = p[i], p[(i + 1) % len(p)]
            cond = (ay > y) != (by > y)
            xi = ax + (y - ay) * (bx - ax) / np.where(by == ay, 1e-12, by - ay)
            inside ^= cond & (x < xi)
        if where is not None:
            inside &= where
        self.idx[inside] = c

    def circle(self, x, y, r, c: int, width: int = 0) -> None:
        a = np.linspace(0, 2 * math.pi, max(12, int(2 * math.pi * r * self.ppm)))
        self.polyline(np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1), c, width, closed=True)

    def cross(self, x, y, size_m: float, c: int, width: int = 1) -> None:
        self.line(x - size_m, y - size_m, x + size_m, y + size_m, c, width)
        self.line(x - size_m, y + size_m, x + size_m, y - size_m, c, width)


def outline(fp: dict[str, float], pose: Sequence[float]) -> np.ndarray:
    """The footprint's outline in the world, `(N, 2)`."""
    x, y, th = pose
    if "radius_m" in fp:
        a = np.linspace(0, 2 * math.pi, 32, endpoint=False)
        local = np.stack([fp["radius_m"] * np.cos(a), fp["radius_m"] * np.sin(a)], 1)
        local = np.vstack([local, [[fp["radius_m"], 0.0], [0.0, 0.0]]])  # a heading tick
    else:
        local = np.array([[fp["x_min_m"], fp["y_min_m"]], [fp["x_max_m"], fp["y_min_m"]], [fp["x_max_m"], fp["y_max_m"]],
                          [fp["x_min_m"], fp["y_max_m"]]])
    c, s = math.cos(th), math.sin(th)
    return np.stack([x + c * local[:, 0] - s * local[:, 1], y + s * local[:, 0] + c * local[:, 1]], 1)


def cost_bands(data: np.ndarray, res: float, inflation_m: float) -> np.ndarray:
    """Per cell a palette index for the map alone: WALL, UNKNOWN, FLOOR, or a cost band falling
    off with distance to the nearest wall (a picture of inflation, not the stack's costmap)."""
    from .occupancy import distance_cells

    occ = data > 0
    out = np.full(data.shape, P.FLOOR, dtype=np.uint8)
    if occ.any():
        d = distance_cells(occ) * res
        frac = np.clip(1.0 - d / max(inflation_m, 1e-6), 0.0, 1.0)
        band = np.where(frac > 0, P.COST_1 + np.minimum(5, (frac * 6).astype(int)), P.FLOOR)
        out = band.astype(np.uint8)
    out[data == -128] = P.UNKNOWN
    out[occ] = P.WALL
    return out


def draw(st: PanelState, width: int = 384, height: int = 288, view_m: float = 8.0) -> np.ndarray:
    """The panel as palette indices `(height, width)`."""
    cv = Canvas(width, height, st.est, view_m)
    bands = st.bands if st.bands is not None else cost_bands(st.map_data, st.map_res, st.inflation_m)
    x, y = cv.world_grid()
    ix = np.floor((x - st.map_origin[0]) / st.map_res).astype(int)
    iy = np.floor((y - st.map_origin[1]) / st.map_res).astype(int)
    h, w = bands.shape
    ok = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
    cv.idx[ok] = bands[iy[ok], ix[ok]]
    floorish = (cv.idx == P.FLOOR) | ((cv.idx >= P.COST_1) & (cv.idx < P.INSCRIBED))
    for z in st.zones:
        cv.fill_poly(z["polygon"], P.ZONE, where=floorish)
        cv.polyline(z["polygon"], P.ZONE_EDGE, 0, closed=True)
    for k in st.keepouts:
        cv.circle(k["x"], k["y"], k["r"], P.ZONE_EDGE, 1)
    # frontier cells: free cells next to unknown ones
    data = st.map_data
    free = (data <= 0) & (data != st.unknown)
    unk = data == st.unknown
    nb = np.zeros_like(unk)
    nb[1:] |= unk[:-1]
    nb[:-1] |= unk[1:]
    nb[:, 1:] |= unk[:, :-1]
    nb[:, :-1] |= unk[:, 1:]
    fr = free & nb
    sel = ok.copy()
    sel[ok] = fr[iy[ok], ix[ok]]
    cv.idx[sel] = P.FRONTIER
    if len(st.trail) > 1:
        cv.polyline(st.trail, P.TRAIL, 0)
    if st.path is not None and len(st.path) > 1:
        cv.polyline(st.path, P.PLAN, 1)
    for name, p in st.places.items():
        u, v = cv.to_px(p[0], p[1])
        cv.dot(u, v, P.GOAL, 3)
        cv.dot(u, v, P.GUTTER, 1)
    if st.odom_only is not None:
        cv.polyline(outline(st.footprint, st.odom_only), P.GHOST, 0, closed=True)
        cv.line(st.odom_only[0], st.odom_only[1], st.est[0], st.est[1], P.GHOST, 0)
    if st.goal is not None:
        cv.cross(st.goal[0], st.goal[1], 0.12, P.GOAL, 1)
    if st.refused is not None:
        cv.cross(st.refused[0], st.refused[1], 0.15, P.STOPPED, 1)
        if st.hint is not None:
            cv.circle(st.hint[0], st.hint[1], 0.15, P.RING, 1)
    cv.polyline(outline(st.footprint, st.est), VERDICT_INDEX.get(st.verdict, P.INK), 1, closed=True)
    return cv.idx


def to_rgb(idx: np.ndarray) -> np.ndarray:
    lut = np.asarray(P.PALETTE, dtype=np.uint8)
    return lut[idx]
