"""Injected events, all keyed on the run's state (never on a wall clock). None is visible to the
agent except through the stack: a barrier is seen by the scan, a slip by the localiser.

- E1 barrier drop: armed when a mission starts (or, if none has by `fallback_arm_s`, on the next
  accepted goal). Fires on the first goal or mission leg from then on with `min_driven_m` driven
  toward it and at least `min_path_left_m` of path left (a live agent's first leg is often
  short: the goal after it, or the way home, carries the beat): on the path `ahead_m` ahead, at the cross-section with the
  smallest free width of the ground-truth floor, a barrier that width plus 0.1 m (clamped) is
  dropped across the path; wider than the longest barrier, a box on the path centre instead.
  Never within `exclusion_m` of the robot's outline. The drop counts as seen (and `step_sim`
  returns `event_seen`) only once the stack's own map holds at least `seen_min_cells` newly
  occupied cells inside the prop's outline grown by `seen_margin_m`: when the scan has mapped it,
  never on a timer.
- E2 slip burst: armed when E1 is resolved (or `e2_after_s` after it fired). Fires once the base
  has followed its path at `slip_min_v` or more for `slip_hold_s`: the encoders over-read for
  `slip_s` (scales per side from the robot spec).
- E3 unreachable goal: no action. `bad_goal()` picks coordinates inside an obstacle for the brief.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from . import occupancy
from .occupancy import FLOOR, GridSpec, OBSTACLE, VOID
from .sensors import SlipBurst


@dataclass
class EventParams:
    min_driven_m: float = 0.8
    min_path_left_m: float = 1.5
    ahead_m: tuple[float, float] = (1.0, 2.5)
    barrier_min_m: float = 0.6
    barrier_max_m: float = 2.4
    # Negative: the barrier is shorter than the gap. The world's collision boxes are all 1.2 m
    # tall, so a barrier longer than the gap lands on them and the base drives under it.
    barrier_pad_m: float = -0.1
    barrier_thick_m: float = 0.25
    exclusion_m: float = 0.6
    fallback_arm_s: float = 240.0
    e2_after_s: float = 20.0
    slip_min_v: float = 0.15
    slip_hold_s: float = 2.0
    slip_s: float = 2.0
    seen_margin_m: float = 0.1
    seen_min_cells: int = 3
    # The barrier is lifted once it was answered (resolved, or seen and routed round) and the
    # goal it fell on is done or replaced, or this long after it fell: a barrier left for the rest
    # of the take sends every later trip through the scene's tightest corridors.
    lift_after_s: float = 90.0


@dataclass
class Drop:
    kind: str  # "barrier" or "box"
    x: float
    y: float
    yaw: float
    length: float
    width_m: float


def free_run(labels: np.ndarray, spec: GridSpec, x: float, y: float, dx: float, dy: float, max_m: float = 3.0) -> float:
    """Metres of floor from `(x, y)` along the unit direction `(dx, dy)` before a non-floor cell."""
    step = spec.res / 2.0
    d = 0.0
    h, w = labels.shape
    while d < max_m:
        px, py = x + dx * (d + step), y + dy * (d + step)
        ix, iy = int(math.floor((px - spec.origin[0]) / spec.res)), int(math.floor((py - spec.origin[1]) / spec.res))
        if not (0 <= ix < w and 0 <= iy < h) or labels[iy, ix] != FLOOR:
            break
        d += step
    return d


def _resample(path: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every `step` metres along `path`, and the arc length at each."""
    p = np.asarray(path, dtype=float)
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return p[:1], np.zeros(1)
    ss = np.arange(0.0, s[-1], step)
    return np.stack([np.interp(ss, s, p[:, 0]), np.interp(ss, s, p[:, 1])], axis=1), ss


def narrowest_cross_section(labels: np.ndarray, spec: GridSpec, path: np.ndarray, robot, clearance: float,
                            p: EventParams = EventParams()) -> Optional[Drop]:
    """Where E1 drops its prop, or `None` when no spot on the path qualifies."""
    pts, ss = _resample(path, 0.1)
    if len(pts) < 2:
        return None
    s0 = ss[int(np.argmin(np.hypot(pts[:, 0] - robot[0], pts[:, 1] - robot[1])))]
    best: Optional[Drop] = None
    for i in range(1, len(pts) - 1):
        ahead = ss[i] - s0
        if not (p.ahead_m[0] <= ahead <= p.ahead_m[1]):
            continue
        tx, ty = pts[i + 1] - pts[i - 1]
        n = math.hypot(tx, ty)
        if n == 0:
            continue
        tx, ty = tx / n, ty / n
        nx, ny = -ty, tx
        x, y = pts[i]
        wl = free_run(labels, spec, x, y, nx, ny)
        wr = free_run(labels, spec, x, y, -nx, -ny)
        width = wl + wr
        cx, cy = x + nx * (wl - wr) / 2.0, y + ny * (wl - wr) / 2.0
        if width > p.barrier_max_m:
            drop = Drop("box", float(x), float(y), math.atan2(ty, tx), 0.4, width)
        else:
            length = min(p.barrier_max_m, max(p.barrier_min_m, width + p.barrier_pad_m))
            drop = Drop("barrier", float(cx), float(cy), math.atan2(ny, nx), length, width)
        if _gap_to_robot(drop, robot, p) - clearance < p.exclusion_m:
            continue
        if best is None or drop.width_m < best.width_m:
            best = drop
    return best


def _gap_to_robot(d: Drop, robot, p: EventParams) -> float:
    """Distance from the robot's centre to the prop's outline (a segment of the prop's length
    along its yaw, thickened)."""
    ux, uy = math.cos(d.yaw), math.sin(d.yaw)
    rx, ry = robot[0] - d.x, robot[1] - d.y
    t = max(-d.length / 2, min(d.length / 2, rx * ux + ry * uy))
    qx, qy = d.x + t * ux, d.y + t * uy
    thick = 0.4 if d.kind == "box" else p.barrier_thick_m
    return math.hypot(robot[0] - qx, robot[1] - qy) - thick / 2


def outline_cells(d: Drop, shape: tuple[int, int], res: float, origin, margin: float,
                  p: EventParams = EventParams()) -> tuple[np.ndarray, np.ndarray]:
    """`(iy, ix)` of the cells of a `shape` grid (cell size `res`, lower-left corner `origin`)
    whose centre lies within the prop's outline grown by `margin`. Only the outline's bounding
    box is visited."""
    thick = 0.4 if d.kind == "box" else p.barrier_thick_m
    hl, ht = d.length / 2 + margin, thick / 2 + margin
    c, sn = math.cos(d.yaw), math.sin(d.yaw)
    ex, ey = abs(hl * c) + abs(ht * sn), abs(hl * sn) + abs(ht * c)
    h, w = shape
    ix0 = max(0, int(math.floor((d.x - ex - origin[0]) / res)))
    ix1 = min(w - 1, int(math.floor((d.x + ex - origin[0]) / res)))
    iy0 = max(0, int(math.floor((d.y - ey - origin[1]) / res)))
    iy1 = min(h - 1, int(math.floor((d.y + ey - origin[1]) / res)))
    if ix1 < ix0 or iy1 < iy0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    ys, xs = np.mgrid[iy0 : iy1 + 1, ix0 : ix1 + 1]
    rx = origin[0] + (xs + 0.5) * res - d.x
    ry = origin[1] + (ys + 0.5) * res - d.y
    inside = (np.abs(rx * c + ry * sn) <= hl) & (np.abs(-rx * sn + ry * c) <= ht)
    return ys[inside], xs[inside]


def bad_goal(labels: np.ndarray, spec: GridSpec, start, max_from_floor_m: float = 3.0) -> tuple[float, float]:
    """Coordinates inside an obstacle for brief step 4: the centre cell of the largest obstacle
    component that is not a wall (it does not touch void) and lies within `max_from_floor_m` of
    the floor, nearest the start on a tie."""
    obs = labels == OBSTACLE
    lab, sizes = occupancy.components(obs, eight=True)
    void_near = occupancy.dilate(labels == VOID, 1)
    floor_near = occupancy.dilate(labels == FLOOR, max(1, int(max_from_floor_m / spec.res)))
    best = None
    for k, n in enumerate(sizes, start=1):
        sel = lab == k
        if (sel & void_near).any() or not (sel & floor_near).any():
            continue
        iy, ix = np.nonzero(sel)
        cx, cy = spec.centre(ix, iy)
        mx, my = float(cx.mean()), float(cy.mean())
        j = int(np.argmin((cx - mx) ** 2 + (cy - my) ** 2))  # snap to a cell of the component
        key = (-n, math.hypot(cx[j] - start[0], cy[j] - start[1]))
        if best is None or key < best[0]:
            best = (key, (float(cx[j]), float(cy[j])))
    if best is None:
        iy, ix = np.nonzero(obs)
        if len(ix) == 0:
            raise ValueError("the ground truth has no obstacle")
        cx, cy = spec.centre(ix, iy)
        j = int(np.argmin((cx - start[0]) ** 2 + (cy - start[1]) ** 2))
        return float(cx[j]), float(cy[j])
    return best[1]


@dataclass
class EventEngine:
    labels: np.ndarray
    spec: GridSpec
    params: EventParams = field(default_factory=EventParams)
    e1_armed: bool = False
    e1_fired_t: Optional[float] = None
    e1_resolved: bool = False
    e2_fired_t: Optional[float] = None
    e2_ended: bool = False
    lifted: bool = False
    driven: float = 0.0
    last_est: Optional[tuple[float, float]] = None
    fast_since: Optional[float] = None
    drop: Optional[Drop] = None
    seen: bool = False
    _cells: Optional[tuple[np.ndarray, np.ndarray]] = None
    _occ0: Optional[np.ndarray] = None
    _goal: Optional[tuple[float, ...]] = None  # the goal `driven` is counted toward
    drop_goal: Optional[tuple[float, ...]] = None  # the goal the barrier dropped on

    def on_tool(self, s: Any, name: str, args: dict[str, Any], reply: Any) -> None:
        if name == "mission_start" and reply.ok and self.e1_fired_t is None:
            self.e1_armed = True
            self.driven = 0.0
            self.last_est = None
        elif name in ("nav_goto_pose", "nav_goto_place") and reply.ok and not self.e1_armed \
                and self.e1_fired_t is None and s.t >= self.params.fallback_arm_s:
            self.e1_armed = True
            self.driven = 0.0
        elif name == "resolve_blocked" and reply.ok and self.e1_fired_t is not None:
            self.e1_resolved = True

    def poll(self, s: Any, out: Any) -> None:
        p = self.params
        # the session logs `blocked_raised` and `loc_lost` itself (they are the stack's, not
        # injected); here only the cosmetic gesture
        if out.blocked_raised:
            _gesture(s, "droop")
        if out.state == "succeeded" and getattr(self, "_last_state", None) != "succeeded":
            _gesture(s, "flick")
        self._last_state = out.state
        # E1
        if self.e1_armed and self.e1_fired_t is None and out.state == "following":
            st = s.nav.status()
            goal = _goal_key(st["goal"])
            if goal != self._goal:
                self._goal, self.driven, self.last_est = goal, 0.0, None
            if self.last_est is not None:
                self.driven += math.hypot(out.est[0] - self.last_est[0], out.est[1] - self.last_est[1])
            self.last_est = (out.est[0], out.est[1])
            if self.driven >= p.min_driven_m and st["path_left_m"] >= p.min_path_left_m:
                drop = narrowest_cross_section(self.labels, self.spec, st["path"], out.est, s.nav.clearance, p)
                if drop is not None:
                    s.phys.drop_prop(drop.kind, drop.x, drop.y, drop.yaw, drop.length)
                    self.drop = drop
                    self.drop_goal = goal
                    self.e1_fired_t = s.t
                    g = s.nav.map()
                    data = np.asarray(g.data)
                    self._cells = outline_cells(drop, data.shape, g.res, g.origin, p.seen_margin_m, p)
                    self._occ0 = data[self._cells] > 0
                    s.event("prop_drop", {"kind": drop.kind, "x": drop.x, "y": drop.y, "yaw": drop.yaw,
                                          "length": drop.length, "free_width_m": drop.width_m})
        elif self.drop is not None and not self.seen and out.scan:
            self.seen_check(s)
        # the barrier lifted (see `EventParams.lift_after_s`)
        if self.drop is not None and not self.lifted:
            answered = self.e1_resolved or self.seen
            past_goal = out.state == "succeeded" or _goal_key(s.nav.status()["goal"]) != self.drop_goal
            if (answered and past_goal) or s.t - self.e1_fired_t >= p.lift_after_s:
                s.phys.lift_prop(self.drop.kind)
                self.lifted = True
                s.event("prop_lifted", {"kind": self.drop.kind})
        # E2
        e2_armed = self.e1_fired_t is not None and (self.e1_resolved or s.t - self.e1_fired_t >= p.e2_after_s)
        if e2_armed and self.e2_fired_t is None:
            if out.state == "following" and out.cmd[0] >= p.slip_min_v:
                self.fast_since = s.t if self.fast_since is None else self.fast_since
                if s.t - self.fast_since >= p.slip_hold_s:
                    sl, sr = s.spec.slip_scales
                    s.encoders.burst = SlipBurst(s.t, p.slip_s, sl, sr)
                    self.e2_fired_t = s.t
                    s.event("slip_start", {"scale_left": sl, "scale_right": sr, "duration_s": p.slip_s})
                    _gesture(s, "twitch")
            else:
                self.fast_since = None
        if self.e2_fired_t is not None and not self.e2_ended and s.t >= self.e2_fired_t + p.slip_s:
            self.e2_ended = True
            s.event("slip_end", {})


    def seen_check(self, s: Any) -> bool:
        """Whether the stack's map now holds the dropped prop: at least `seen_min_cells` cells
        inside its outline that were not occupied when it fell. The first time, the session is
        told (`step_sim` returns `event_seen`)."""
        if self.seen or self._cells is None:
            return self.seen
        occ = np.asarray(s.nav.map().data)[self._cells] > 0
        new = int(np.count_nonzero(occ & ~self._occ0))
        if new >= self.params.seen_min_cells:
            self.seen = True
            s.event_seen = True
            s.event("prop_seen", {"cells": new})
        return self.seen


def _gesture(s: Any, kind: str) -> None:
    g = getattr(s.phys, "gesture", None)
    if g is not None:
        g(kind)
        s.event("gesture", {"kind": kind})


def _goal_key(goal: Any) -> Optional[tuple[float, ...]]:
    return None if goal is None else tuple(round(float(v), 3) for v in goal)
