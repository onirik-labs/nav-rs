"""Occupancy from points, pure numpy: height slice, clean-up, components, rectangle merge.

Grids are `[iy, ix]` with row 0 the lowest y (the nav_rs layout), cells of `res` metres, the
lower-left corner of cell `(0, 0)` at `origin`. Labels: `VOID` (never observed or outside the
capture), `FLOOR`, `OBSTACLE`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

VOID, FLOOR, OBSTACLE = 0, 1, 2


@dataclass
class Bands:
    """Height bands and thresholds of the slice (metres, counts)."""

    obs_lo: float = 0.06
    obs_hi: float = 1.2
    floor_abs: float = 0.04
    k_obs: int = 3
    k_floor: int = 2
    min_opacity: float = 0.4
    max_scale: float = 0.25
    min_obstacle_cells: int = 4
    max_hole_cells: int = 6


@dataclass
class GridSpec:
    origin: tuple[float, float]
    width: int
    height: int
    res: float = 0.05

    @staticmethod
    def around(xy_min: Sequence[float], xy_max: Sequence[float], res: float = 0.05, margin: float = 0.5) -> "GridSpec":
        x0, y0 = xy_min[0] - margin, xy_min[1] - margin
        w = int(np.ceil((xy_max[0] + margin - x0) / res))
        h = int(np.ceil((xy_max[1] + margin - y0) / res))
        return GridSpec((float(x0), float(y0)), w, h, res)

    def cell(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ix = np.floor((np.asarray(x) - self.origin[0]) / self.res).astype(np.int64)
        iy = np.floor((np.asarray(y) - self.origin[1]) / self.res).astype(np.int64)
        return ix, iy

    def centre(self, ix, iy) -> tuple[np.ndarray, np.ndarray]:
        return (self.origin[0] + (np.asarray(ix) + 0.5) * self.res,
                self.origin[1] + (np.asarray(iy) + 0.5) * self.res)


def spread_counts(spec: GridSpec, xy: np.ndarray, half: Optional[np.ndarray] = None) -> np.ndarray:
    """Per cell, how many points cover it: each point spreads over the cells its horizontal
    1-sigma half-extent `half` `(N, 2)` covers (a single cell when `half` is `None`)."""
    counts = np.zeros((spec.height, spec.width), dtype=np.int32)
    if len(xy) == 0:
        return counts
    ix, iy = spec.cell(xy[:, 0], xy[:, 1])
    if half is None:
        half = np.zeros((len(xy), 2))
    kx = np.ceil(np.maximum(half[:, 0] / spec.res - 0.5, 0)).astype(np.int64)
    ky = np.ceil(np.maximum(half[:, 1] / spec.res - 0.5, 0)).astype(np.int64)
    kmax = int(max(kx.max(initial=0), ky.max(initial=0)))
    for dy in range(-kmax, kmax + 1):
        for dx in range(-kmax, kmax + 1):
            sel = (np.abs(dx) <= kx) & (np.abs(dy) <= ky)
            cx, cy = ix[sel] + dx, iy[sel] + dy
            ok = (cx >= 0) & (cy >= 0) & (cx < spec.width) & (cy < spec.height)
            np.add.at(counts, (cy[ok], cx[ok]), 1)
    return counts


def slice_labels(spec: GridSpec, means: np.ndarray, opacity: Optional[np.ndarray] = None,
                 scales: Optional[np.ndarray] = None, bands: Bands = Bands()) -> np.ndarray:
    """The three classes from points in a z-up metric frame (floor at z = 0)."""
    keep = np.ones(len(means), dtype=bool)
    if opacity is not None:
        keep &= opacity > bands.min_opacity
    half = None
    if scales is not None:
        keep &= scales.max(axis=1) < bands.max_scale
        half = scales[keep][:, :2]
    m = means[keep]
    z = m[:, 2]
    obs = (z >= bands.obs_lo) & (z <= bands.obs_hi)
    flo = np.abs(z) < bands.floor_abs
    c_obs = spread_counts(spec, m[obs][:, :2], None if half is None else half[obs])
    c_flo = spread_counts(spec, m[flo][:, :2], None if half is None else half[flo])
    labels = np.full((spec.height, spec.width), VOID, dtype=np.uint8)
    labels[c_flo >= bands.k_floor] = FLOOR
    labels[c_obs >= bands.k_obs] = OBSTACLE
    return labels


def _shift(m: np.ndarray, dy: int, dx: int, fill: bool = False) -> np.ndarray:
    out = np.full_like(m, fill)
    h, w = m.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = m[ys, xs]
    return out


def dilate(m: np.ndarray, r: int = 1) -> np.ndarray:
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= _shift(m, dy, dx)
    return out


def erode(m: np.ndarray, r: int = 1) -> np.ndarray:
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out &= _shift(m, dy, dx, fill=True)
    return out


def binary_close(m: np.ndarray) -> np.ndarray:
    """Closing with a 3 x 3 element."""
    return erode(dilate(m, 1), 1)


def components(mask: np.ndarray, eight: bool = False) -> tuple[np.ndarray, list[int]]:
    """Connected components of a boolean mask: labels (0 outside, 1.. inside) and sizes
    (`sizes[k - 1]` for label `k`)."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    sizes: list[int] = []
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if eight:
        steps += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0]:
            continue
        k = len(sizes) + 1
        labels[y0, x0] = k
        q = deque([(y0, x0)])
        n = 0
        while q:
            y, x = q.popleft()
            n += 1
            for dy, dx in steps:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not labels[yy, xx]:
                    labels[yy, xx] = k
                    q.append((yy, xx))
        sizes.append(n)
    return labels, sizes


def drop_small(mask: np.ndarray, min_cells: int) -> np.ndarray:
    labels, sizes = components(mask, eight=True)
    keep = np.zeros(len(sizes) + 1, dtype=bool)
    keep[1:] = np.array(sizes) >= min_cells
    return keep[labels]


def largest(mask: np.ndarray) -> np.ndarray:
    labels, sizes = components(mask)
    if not sizes:
        return np.zeros_like(mask)
    return labels == (int(np.argmax(sizes)) + 1)


def clean(labels: np.ndarray, bands: Bands = Bands()) -> np.ndarray:
    """Close obstacles (3 x 3), drop obstacle floaters, keep the largest floor component (the
    rest becomes void), fill small floor holes."""
    obs = binary_close(labels == OBSTACLE)
    obs = drop_small(obs, bands.min_obstacle_cells)
    floor = (labels == FLOOR) & ~obs
    floor = largest(floor)
    holes = ~floor & ~obs
    hl, hs = components(holes)
    h, w = labels.shape
    border = set(np.unique(np.concatenate([hl[0], hl[-1], hl[:, 0], hl[:, -1]])).tolist())
    for k, n in enumerate(hs, start=1):
        if n < bands.max_hole_cells and k not in border:
            sel = hl == k
            # a hole is enclosed by floor only: no obstacle cell next to it
            if not (dilate(sel) & obs).any():
                floor |= sel
    out = np.full(labels.shape, VOID, dtype=np.uint8)
    out[floor] = FLOOR
    out[obs] = OBSTACLE
    return out


def sample_triangles(vertices: np.ndarray, faces: np.ndarray, spacing: float = 0.02) -> np.ndarray:
    """Points on each triangle, about `spacing` apart (vertices included)."""
    v = np.asarray(vertices, dtype=np.float64)
    out = [v]
    for f in np.asarray(faces, dtype=np.int64):
        a, b, c = v[f[0]], v[f[1]], v[f[2]]
        n = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing))
        if n <= 1:
            out.append(((a + b + c) / 3.0)[None])
            continue
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        ok = (i + j) <= n
        u, w = i[ok] / n, j[ok] / n
        out.append(a + u[:, None] * (b - a) + w[:, None] * (c - a))
    return np.concatenate(out)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.count_nonzero(a | b)
    return 1.0 if u == 0 else np.count_nonzero(a & b) / u


def tolerant_iou(a: np.ndarray, b: np.ndarray, r: int = 1) -> float:
    """IoU where a cell of one mask counts as matched when the other mask has a cell within `r`
    (Chebyshev). A splat slice spreads each surface over about a cell either way (gaussian extent,
    centres quantised to the grid), so a strict IoU of a splat against a mesh stays near 0.5 even
    in the right frame; the tolerance absorbs that fringe and a frame error still scores low."""
    na, nb = np.count_nonzero(a), np.count_nonzero(b)
    if na + nb == 0:
        return 1.0
    return (np.count_nonzero(a & dilate(b, r)) + np.count_nonzero(b & dilate(a, r))) / (na + nb)


def rim(void: np.ndarray, floor: np.ndarray, cells: int = 2) -> np.ndarray:
    """Void cells within `cells` of a floor cell: the invisible wall round the captured floor."""
    return void & dilate(floor, cells)


def rect_merge(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Greedy rectangles `(ix0, iy0, ix1, iy1)` (end-exclusive) covering `mask` exactly with no
    overlap: maximal runs per row, each extended upward while the same run is free."""
    h, w = mask.shape
    used = np.zeros_like(mask, dtype=bool)
    rects: list[tuple[int, int, int, int]] = []
    for y in range(h):
        x = 0
        row = mask[y] & ~used[y]
        while x < w:
            if not row[x]:
                x += 1
                continue
            x1 = x
            while x1 < w and row[x1]:
                x1 += 1
            y1 = y + 1
            while y1 < h and mask[y1, x:x1].all() and not used[y1, x:x1].any():
                y1 += 1
            used[y:y1, x:x1] = True
            rects.append((x, y, x1, y1))
            x = x1
    return rects


def distance_cells(blocked: np.ndarray) -> np.ndarray:
    """Approximate Euclidean distance (cells) from each cell to the nearest `blocked` cell, by
    a two-pass chamfer (3-4) transform. The grid's edge counts as blocked."""
    h, w = blocked.shape
    big = 10 ** 6
    d = np.where(blocked, 0, big).astype(np.int64)
    pad = np.zeros((h + 2, w + 2), dtype=np.int64)
    pad[1:-1, 1:-1] = d
    for y in range(1, h + 1):
        for x in range(1, w + 1):
            v = pad[y, x]
            if v:
                pad[y, x] = min(v, pad[y - 1, x] + 3, pad[y, x - 1] + 3, pad[y - 1, x - 1] + 4, pad[y - 1, x + 1] + 4)
    for y in range(h, 0, -1):
        for x in range(w, 0, -1):
            v = pad[y, x]
            if v:
                pad[y, x] = min(v, pad[y + 1, x] + 3, pad[y, x + 1] + 3, pad[y + 1, x + 1] + 4, pad[y + 1, x - 1] + 4)
    return pad[1:-1, 1:-1] / 3.0
