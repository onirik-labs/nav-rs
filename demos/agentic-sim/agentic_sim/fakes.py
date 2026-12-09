"""Stand-ins for the tests: `FakePhysics` (a kinematic unicycle on a ground-truth grid),
`FakeNav` (the `NavLink` surface with no nav_rs underneath) and `FakeSplat` (a depth-graded
picture). numpy only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional, Sequence

import numpy as np

from . import sensors
from .navlink import Refused, TickOut, paint_discs, path_left, wrap

# The states that hold a goal, as the stack's `Navigator.holds_goal` counts them.
GOAL_HELD = ("planning", "following", "blocked", "acting", "paused_teleop")

class FakePhysics:
    """A unicycle that moves exactly as commanded, unless the move would put its disc on an
    occupied cell: then it stays and reports an obstacle contact. It records every twist it is
    given (`received`). Wheel angles follow the diff-drive kinematics, the gyro reads the turn
    rate, the scan is a grid ray cast. Dropped props are painted into the grid."""

    def __init__(self, occupied: np.ndarray, res: float, origin: Sequence[float], start: Sequence[float],
                 radius: float = 0.2, wheel_radius: float = 0.05, half_track: float = 0.13, dt_phys: float = 0.002):
        self.occ = occupied.astype(bool).copy()
        self.occ_base = self.occ.copy()
        self.res, self.origin = res, tuple(origin)
        self.pose = tuple(map(float, start))
        self.radius, self.r, self.ht = radius, wheel_radius, half_track
        self.dt_phys = dt_phys
        self.wl = self.wr = 0.0
        self.w = 0.0
        self.contact = False
        self.pan = self.tilt = 0.0
        self.props: list[dict[str, Any]] = []
        self.received: list[tuple[float, float]] = []  # the twist of every `advance` call

    def _blocked(self, x: float, y: float) -> bool:
        h, w = self.occ.shape
        r = self.radius
        ix0, ix1 = int((x - r - self.origin[0]) / self.res), int((x + r - self.origin[0]) / self.res)
        iy0, iy1 = int((y - r - self.origin[1]) / self.res), int((y + r - self.origin[1]) / self.res)
        if ix0 < 0 or iy0 < 0 or ix1 >= w or iy1 >= h:
            return True
        ys, xs = np.mgrid[iy0 : iy1 + 1, ix0 : ix1 + 1]
        cx = self.origin[0] + (xs + 0.5) * self.res
        cy = self.origin[1] + (ys + 0.5) * self.res
        near = (cx - x) ** 2 + (cy - y) ** 2 <= r * r
        return bool((self.occ[iy0 : iy1 + 1, ix0 : ix1 + 1] & near).any())

    def advance(self, substeps: int, cmd: tuple[float, float]) -> None:
        v, w = cmd
        self.received.append((float(v), float(w)))
        dt = substeps * self.dt_phys
        x, y, th = self.pose
        nx, ny, nth = x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th + w * dt
        self.contact = False
        if (v != 0.0) and self._blocked(nx, ny):
            self.contact = True
            nx, ny = x, y
        self.pose = (nx, ny, wrap(nth))
        moved_v = math.hypot(nx - x, ny - y) / dt * (1 if v >= 0 else -1)
        self.wl += (moved_v - w * self.ht) / self.r * dt
        self.wr += (moved_v + w * self.ht) / self.r * dt
        self.w = w

    def true_pose(self) -> tuple[float, float, float]:
        return self.pose

    def wheel_angles(self) -> tuple[float, float]:
        return self.wl, self.wr

    def gyro_z(self) -> float:
        return self.w

    def scan(self, angles: np.ndarray, max_range: float) -> np.ndarray:
        return sensors.grid_raycast(self.occ, self.res, self.origin, self.pose, angles, max_range)

    def qpos(self) -> list[float]:
        return [*self.pose, self.pan, self.tilt]

    def contact_obstacle(self) -> bool:
        return self.contact

    def health(self) -> Optional[str]:
        return None

    def drop_prop(self, kind: str, x: float, y: float, yaw: float, length: Optional[float] = None) -> None:
        length = 0.4 if kind == "box" else float(length or 1.0)
        thick = 0.4 if kind == "box" else 0.25
        h, w = self.occ.shape
        ys, xs = np.mgrid[0:h, 0:w]
        cx = self.origin[0] + (xs + 0.5) * self.res - x
        cy = self.origin[1] + (ys + 0.5) * self.res - y
        u = cx * math.cos(yaw) + cy * math.sin(yaw)
        v = -cx * math.sin(yaw) + cy * math.cos(yaw)
        mask = (np.abs(u) <= length / 2) & (np.abs(v) <= thick / 2)
        self.occ |= mask
        self.props.append({"kind": kind, "x": x, "y": y, "yaw": yaw, "length": length, "mask": mask})

    def lift_prop(self, kind: str) -> None:
        self.props = [q for q in self.props if q["kind"] != kind]
        self.occ = self.occ_base.copy()
        for q in self.props:
            self.occ |= q["mask"]
        self.lifted = getattr(self, "lifted", []) + [kind]

    def look(self, pan: float, tilt: Optional[float]) -> tuple[float, float]:
        self.pan = max(-2.6, min(2.6, pan))
        if tilt is not None:
            self.tilt = max(-0.35, min(0.35, tilt))
        return self.pan, self.tilt

    def look_state(self) -> tuple[float, float]:
        return self.pan, self.tilt


def _poly_contains(poly: Sequence[Sequence[float]], x: float, y: float) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


class FakeNav:
    """The `NavLink` surface over a fully known ground-truth grid, with no nav_rs: straight-line
    paths, a disc guard against occupied cells, speed zones, a blocked report after a held stop,
    places and a two-state mission sequencer. Enough to test the tools and the session."""

    WALL, FLOOR, UNKNOWN = 54, -10, -128

    def __init__(self, logit: np.ndarray, res: float, origin: Sequence[float], start: Sequence[float],
                 radius: float = 0.2, v_max: float = 0.35, w_max: float = 1.2):
        self.grid = SimpleNamespace(data=logit.astype(np.int8).copy(), res=res, origin=tuple(origin))
        self.start = tuple(map(float, start))
        self.est = self.start
        self.clearance = radius
        self.v_max, self.w_max = v_max, w_max
        self.map_rev = 1
        self.zone_rev = 0
        self.speed_list: list[dict[str, Any]] = []
        self.keepouts: list[tuple[float, float, float]] = []
        self.places: dict[str, dict[str, Any]] = {}
        self.mission = None
        self._legs: list[dict[str, Any]] = []
        self._leg = 0
        self._phase = "idle"
        self._dwell_until = 0.0
        self.state = "idle"
        self.goal: Optional[tuple[float, float, float]] = None
        self._path = np.zeros((0, 2))
        self._rev = 0
        self._stopped_s = 0.0
        self._seq = 0
        self._report: Optional[dict[str, Any]] = None
        self.turn_target: Optional[float] = None
        self.straight: Optional[tuple[float, float, float, float]] = None
        self.abort_reason: Optional[str] = None
        self.now = 0.0
        self.corr = (0.0, 0.0, 0.0)

    # map
    def map(self):
        return self.grid

    def map_array(self) -> np.ndarray:
        return self.grid.data

    def known_cells(self) -> int:
        return int(np.count_nonzero(self.grid.data != self.UNKNOWN))

    def compose_start(self, odom):
        x0, y0, t0 = self.start
        x, y, t = odom
        return (x0 + x * math.cos(t0) - y * math.sin(t0), y0 + x * math.sin(t0) + y * math.cos(t0), wrap(t0 + t))

    def scan_object(self, ranges, angle_min, angle_step, max_range):
        return SimpleNamespace(ranges=np.asarray(ranges), angle_min=angle_min, angle_step=angle_step,
                               max_range=max_range)

    def _occupied_at(self, x: float, y: float, r: float = 0.0) -> bool:
        g = self.grid
        h, w = g.data.shape
        ix, iy = int((x - g.origin[0]) / g.res), int((y - g.origin[1]) / g.res)
        k = int(math.ceil(r / g.res))
        if ix - k < 0 or iy - k < 0 or ix + k >= w or iy + k >= h:
            return True
        block = g.data[iy - k : iy + k + 1, ix - k : ix + k + 1]
        if (block > 0).any():
            return True
        return any(math.hypot(x - cx, y - cy) <= cr + r for cx, cy, cr in self.keepouts)

    # control
    def tick(self, odom, t, scan=None) -> TickOut:
        self.now = t
        self.est = self.compose_start(odom)
        before = self.state
        asked = (0.0, 0.0)
        if self.straight is not None and self.state != "following":
            asked = (0.0, 0.0) if self.straight_done() else (math.copysign(0.15, self.straight[3]), 0.0)
        elif self.turn_target is not None and self.state != "following":
            err = wrap(self.turn_target - self.est[2])
            asked = (0.0, max(-self.w_max, min(self.w_max, 2.0 * err)))
        elif self.state == "following" and self.goal is not None:
            dx, dy = self.goal[0] - self.est[0], self.goal[1] - self.est[1]
            d = math.hypot(dx, dy)
            if d < 0.1:
                self.state = "succeeded"
            else:
                err = wrap(math.atan2(dy, dx) - self.est[2])
                # turn first, then drive: no forward creep while the heading is far off
                v = self.v_max * math.cos(err) * min(1.0, d) if abs(err) < 0.5 else 0.0
                asked = (v, max(-self.w_max, min(self.w_max, 2 * err)))
        cmd, verdict, reason = asked, "admit", None
        x, y, th = self.est
        ahead = (x + cmd[0] * 0.5 * math.cos(th), y + cmd[0] * 0.5 * math.sin(th))
        cap = None
        for z in self.speed_list:
            if _poly_contains(z["polygon"], x, y):
                cap = z["v_max"] if cap is None else min(cap, z["v_max"])
        if cmd[0] > 0 and self._occupied_at(*ahead, self.clearance):
            cmd, verdict, reason = (0.0, 0.0), "stopped", "collision"
        elif cap is not None and cmd[0] > cap:
            cmd, verdict = (cap, cmd[1]), "limited"
        if self.state == "following" and verdict == "stopped":
            self._stopped_s += 0.05
            if self._stopped_s >= 1.0:
                self.state = "blocked"
                self._seq += 1
                self._report = {"seq": self._seq, "at": self.est, "since_s": t, "cause": "guard_held",
                                "stop_reason": "collision", "blocked_at": ahead,
                                "options": [{"choice": c, "feasible": c != "reroute", "extra_m": None, "extra_s": None,
                                             "unknown_m": None, "path": None}
                                            for c in ("reroute", "wait", "resume", "abandon")]}
        else:
            self._stopped_s = 0.0
        mission = self._mission_tick(t)
        return TickOut(t=t, est=self.est, asked=asked, cmd=cmd, verdict=verdict, reason=reason, speed_cap=cap,
                       state=self.state, abort=self.abort_reason, owner="nav", replanned=False, fell_back=False,
                       scan=scan is not None, loc=self.localisation(),
                       blocked_raised=self.state == "blocked" and before != "blocked", mission=mission)

    def localisation(self) -> dict[str, Any]:
        return {"state": "ok", "quality": "tracking", "score": 0.9, "last_refusal": None, "adopted": 1,
                "updates": 1, "last_correction": {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0, "at_s": None}}

    # turn
    def start_turn(self, yaw: float) -> None:
        if self.state in GOAL_HELD:
            raise ValueError("a goal is held: cancel it before turning in place")
        self.turn_target = wrap(yaw)

    def turn_done(self) -> bool:
        return self.turn_target is None or abs(wrap(self.turn_target - self.est[2])) <= 0.03

    def stop_turn(self) -> None:
        self.turn_target = None

    # straight move
    def start_straight(self, dist_m: float) -> None:
        if self.state in GOAL_HELD:
            raise ValueError("a goal is held: cancel it before a straight move")
        self.turn_target = None
        self.straight = (self.est[0], self.est[1], self.est[2], float(dist_m))

    def straight_moved(self) -> float:
        if self.straight is None:
            return 0.0
        x0, y0, yaw0, dist = self.straight
        return math.copysign(1.0, dist) * ((self.est[0] - x0) * math.cos(yaw0) + (self.est[1] - y0) * math.sin(yaw0))

    def straight_done(self) -> bool:
        return self.straight is None or self.straight_moved() >= abs(self.straight[3]) - 0.02

    def stop_straight(self) -> None:
        self.straight = None

    def can_spin_at(self, pose) -> bool:
        return not self._occupied_at(pose[0], pose[1], self.clearance)

    # goals
    def refusal(self, goal) -> Optional[dict[str, Any]]:
        g = self.grid
        h, w = g.data.shape
        x, y = goal[0], goal[1]
        if not (g.origin[0] <= x < g.origin[0] + w * g.res and g.origin[1] <= y < g.origin[1] + h * g.res):
            return {"reason": "off_map", "why": "the goal is off the map", "nearest_free": None, "detail": {}}
        if any(math.hypot(x - cx, y - cy) <= cr for cx, cy, cr in self.keepouts):
            return {"reason": "in_keepout", "why": "the goal is in a keep-out", "nearest_free": None, "detail": {}}
        if self._occupied_at(x, y, self.clearance):
            near = self.nearest_free(x, y, 1.5)
            return {"reason": "occupied", "why": "the goal is occupied", "nearest_free":
                    None if near is None else [round(near[0], 3), round(near[1], 3)], "detail": {"at": [x, y]}}
        return None

    def plan_path(self, goal) -> np.ndarray:
        r = self.refusal(goal)
        if r is not None:
            raise Refused(r)
        return np.array([self.est[:2], goal[:2]], dtype=float)

    def send_goal(self, goal, t: float) -> None:
        self.turn_target = None
        self.straight = None
        self.goal = tuple(goal)
        self._path = np.array([self.est[:2], goal[:2]], dtype=float)
        self._rev += 1
        self.state = "following"
        self.abort_reason = None
        self._report = None

    def cancel(self) -> None:
        if self.state in GOAL_HELD:
            self.state = "canceled"
        self._report = None

    def report(self) -> Optional[dict[str, Any]]:
        return self._report

    def resolve(self, seq: int, choice: str, t: float) -> None:
        if choice not in ("reroute", "wait", "resume", "abandon"):
            raise ValueError(f"choice {choice!r} is not reroute, wait, resume or abandon")
        if self._report is None:
            raise ValueError("the goal is not blocked")
        if seq != self._report["seq"]:
            raise ValueError(f"seq {seq} is not the report in force ({self._report['seq']})")
        opt = {o["choice"]: o for o in self._report["options"]}[choice]
        if not opt["feasible"]:
            raise ValueError(f"{choice} cannot be taken now")
        self._report = None
        self._stopped_s = 0.0
        if choice == "abandon":
            self.state, self.abort_reason = "aborted", "given_up"
        else:
            self.state = "following"

    def status(self) -> dict[str, Any]:
        return {"state": self.state, "abort_reason": self.abort_reason, "blocked": self.state == "blocked",
                "holds_goal": self.state in GOAL_HELD,
                "cause": None if self._report is None else self._report["cause"], "goal": self.goal,
                "path": self._path, "path_left_m": path_left(self.est, self._path)}

    def path(self) -> np.ndarray:
        return self._path

    def path_revision(self) -> int:
        return self._rev

    def first_blocked(self, path) -> Optional[tuple[float, float]]:
        p = np.asarray(path)
        for a, b in zip(p[:-1], p[1:]):
            n = max(2, int(np.hypot(*(b - a)) / 0.05))
            for s in np.linspace(0, 1, n):
                q = a + s * (b - a)
                if self._occupied_at(q[0], q[1], self.clearance):
                    return float(q[0]), float(q[1])
        return None

    def unknown_m(self, path) -> float:
        return 0.0

    def frontiers(self, min_cells: int) -> list[dict[str, Any]]:
        return []

    def nearest_free(self, x: float, y: float, reach: float) -> Optional[tuple[float, float]]:
        step = self.grid.res
        for r in np.arange(step, reach + step, step):
            for a in np.linspace(0, 2 * math.pi, max(8, int(2 * math.pi * r / step)), endpoint=False):
                px, py = x + r * math.cos(a), y + r * math.sin(a)
                if not self._occupied_at(px, py, self.clearance):
                    return px, py
        return None

    # places
    def place_set(self, name: str, pose) -> dict[str, Any]:
        key = name.strip().lower()
        replaced = key in self.places
        self.places[key] = {"name": name.strip(), "x_m": pose[0], "y_m": pose[1], "yaw_deg": math.degrees(pose[2])}
        return {**self.places[key], "replaced": replaced}

    def place_pose(self, name: str):
        p = self.places.get(name.strip().lower())
        if p is None:
            raise KeyError(name)
        return p["x_m"], p["y_m"], math.radians(p["yaw_deg"])

    def place_list(self) -> list[dict[str, Any]]:
        return list(self.places.values())

    def place_remove(self, name: str) -> bool:
        return self.places.pop(name.strip().lower(), None) is not None

    # mission
    def mission_start(self, legs, t: float, params=None):
        self._legs = list(legs)
        self._leg = 0
        self._phase = "driving"
        self.mission = True
        self._records: list[dict[str, Any]] = []
        self.send_goal(legs[0]["goal"], t)
        return self.mission

    def mission_running(self) -> bool:
        return self.mission is not None and self._phase in ("driving", "dwelling")

    def _mission_tick(self, t: float) -> Optional[dict[str, Any]]:
        if self.mission is None:
            return None
        if self._phase == "driving" and self.state in ("succeeded", "aborted", "canceled"):
            ok = self.state == "succeeded"
            self._records.append({"leg": self._leg, "tries": 1, "end": "reached" if ok else "aborted",
                                  "abort_reason": self.abort_reason})
            if not ok:
                self._phase = "failed"
            else:
                self._phase = "dwelling"
                self._dwell_until = t + float(self._legs[self._leg].get("dwell_s", 0.0))
        elif self._phase == "dwelling" and t >= self._dwell_until:
            self._leg += 1
            if self._leg >= len(self._legs):
                self._phase = "done"
            else:
                self._phase = "driving"
                self.send_goal(self._legs[self._leg]["goal"], t)
        return {"phase": self._phase, "leg": self._leg if self._phase in ("driving", "dwelling", "failed") else None}

    def mission_cancel(self) -> None:
        # As the stack's: only a mission driving or dwelling ends, and only a driving one cancels
        # its goal; a mission done or failed stays as it ended.
        if self.mission is not None and self._phase in ("driving", "dwelling"):
            if self._phase == "driving":
                self.cancel()
            self._phase = "canceled"

    def mission_status(self) -> dict[str, Any]:
        if self.mission is None:
            return {"phase": "none", "leg": None, "records": []}
        return {"phase": self._phase, "leg": self._leg, "records": list(self._records)}

    # zones
    def set_speed_zones(self, zones) -> int:
        self.speed_list = [dict(z) for z in zones]
        self.zone_rev += 1
        return self.zone_rev

    def set_keepouts(self, circles) -> None:
        self.keepouts = [tuple(map(float, c)) for c in circles]
        self.zone_rev += 1


@dataclass
class FakeSplat:
    """A splat stand-in: a vertical gradient picture, a depth that grows toward the top, full
    alpha. Deterministic."""

    width: int = 64
    height: int = 36

    def render(self, view: Any = None):
        h, w = self.height, self.width
        ramp = np.linspace(0.2, 0.8, h)[:, None, None]
        rgb = np.broadcast_to(ramp, (h, w, 3)).astype(np.float32).copy()
        depth = np.linspace(8.0, 1.0, h)[:, None].repeat(w, 1).astype(np.float32)
        alpha = np.ones((h, w), dtype=np.float32)
        return rgb, depth, alpha


def room_logits(side: float = 6.0, res: float = 0.05, boxes: Sequence[Sequence[float]] = (),
                wall: int = 54, floor: int = -10) -> tuple[np.ndarray, tuple[float, float]]:
    """A square room of `side` metres centred on the origin with walls one cell thick all round
    and `(x0, y0, x1, y1)` boxes inside: `(logits, origin)`."""
    n = int(round(side / res))
    d = np.full((n, n), floor, dtype=np.int8)
    d[0, :] = d[-1, :] = d[:, 0] = d[:, -1] = wall
    origin = (-side / 2, -side / 2)
    xs = origin[0] + (np.arange(n) + 0.5) * res
    for x0, y0, x1, y1 in boxes:
        m = (xs[None, :] >= x0) & (xs[None, :] <= x1) & (xs[:, None] >= y0) & (xs[:, None] <= y1)
        d[m] = wall
    return d, origin


__all__ = ["FakePhysics", "FakeNav", "FakeSplat", "room_logits", "paint_discs"]
