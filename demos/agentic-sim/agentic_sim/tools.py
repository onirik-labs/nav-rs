"""The tools an agent sees, as plain functions over a session: no MCP types, testable with fakes.

The navigation tools mirror the nav_rs MCP server's names, argument shapes and reply keys where
they apply; three demo-only tools add the robot's camera and a caption line. There is no velocity
tool, no teleport, no way to switch the guard off, and no tool reveals ground truth (the true
pose, the ground-truth grid, the event schedule).

Sim time advances only in `step_sim`, `camera_sweep` and `look` (and `camera_image` when it aims
the head first). Every other tool is instantaneous in sim time.

Replies are compact JSON strings (3 decimals, poses as `{x, y, yaw_deg}`). A refused argument is
a `ToolError`, which the server returns as a tool error the agent can read.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from . import scrub
from .log import MAP_READERS as _MAP_READERS
from .navlink import Refused, wrap
from .simloop import HealthAbort

MAX_STEP_S = 30.0
MAX_REACH_M = 8.0
MAX_LEGS = 24
MAX_POLY = 32
MAX_ZONES = 16
MAX_KEEPOUTS = 32
SWEEP_DEFAULT, SWEEP_MAX = 4, 6
LOOK_SETTLE_S = 0.5
BLOCK_M = 0.25
STRAIGHT_DEFAULT_M, STRAIGHT_MAX_M = -0.4, 1.0
CAMERA_W, CAMERA_H = 512, 288


class ToolError(ValueError):
    """An argument or a request refused: the text is what the agent reads."""


@dataclass
class Reply:
    text: str
    image: Optional[bytes] = None  # JPEG bytes
    ok: bool = True


@dataclass
class ToolSpec:
    name: str
    fn: Callable[..., Reply]
    description: str
    params: dict[str, dict[str, Any]] = field(default_factory=dict)  # JSON schema properties
    required: tuple[str, ...] = ()
    moves_time: bool = False


def r3(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [r3(x) for x in v]
    return round(float(v), 3)


def pose_json(p) -> Optional[dict[str, float]]:
    if p is None:
        return None
    return {"x": r3(p[0]), "y": r3(p[1]), "yaw_deg": r3(math.degrees(p[2]))}


def dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


def _num(v: Any, name: str, lo: float = -1e5, hi: float = 1e5) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ToolError(f"{name} must be a number")
    f = float(v)
    if not math.isfinite(f) or not (lo <= f <= hi):
        raise ToolError(f"{name} must be finite, {lo} to {hi}")
    return f


def _opt(args: dict[str, Any], name: str, default: Any, lo: float = -1e5, hi: float = 1e5) -> Any:
    v = args.get(name)
    return default if v is None else _num(v, name, lo, hi)


def _pose_args(args: dict[str, Any]) -> tuple[float, float, float]:
    x = _num(args.get("x"), "x")
    y = _num(args.get("y"), "y")
    yaw = _opt(args, "yaw_deg", 0.0, -720.0, 720.0)
    return x, y, math.radians(yaw)


def _from_here_only(ref: dict[str, Any]) -> bool:
    """Whether a refusal depends on where the base stands now rather than on the pose refused:
    too far, a turn it cannot make here, a start the planner cannot leave. A place is kept for
    later, so such a refusal does not keep it out."""
    if ref["reason"] in ("too_far", "turn_blocked"):
        return True
    return ref["reason"] == "plan" and ref["detail"].get("from_start", False)


def map_text(data: np.ndarray, res: float, origin, robot, radius: float, goal=None, path=None,
             places: Optional[list[tuple[float, float]]] = None, zones: Optional[list[list[list[float]]]] = None,
             unknown: int = -128) -> str:
    """The map round `robot` as text, north up, one character per 0.25 m: `#` occupied (any
    cell), `?` mostly unknown, `.` free, space off the map; `~` speed-zone floor, `P` a place,
    `*` the path, `G` the goal, `R` the robot."""
    n = int(round(2 * radius / BLOCK_M))
    x0, y0 = robot[0] - radius, robot[1] - radius
    h, w = data.shape
    rows = [[" "] * n for _ in range(n)]
    counts = [0, 0, 0]
    k = max(1, int(math.ceil(BLOCK_M / res)))
    step = BLOCK_M / k
    for r in range(n):
        for c in range(n):
            bx, by = x0 + c * BLOCK_M, y0 + (n - 1 - r) * BLOCK_M
            occ = unk = free = 0
            for sy in range(k):
                for sx in range(k):
                    px, py = bx + (sx + 0.5) * step, by + (sy + 0.5) * step
                    ix, iy = int(math.floor((px - origin[0]) / res)), int(math.floor((py - origin[1]) / res))
                    if 0 <= ix < w and 0 <= iy < h:
                        v = int(data[iy, ix])
                        if v == unknown:
                            unk += 1
                        elif v > 0:
                            occ += 1
                        else:
                            free += 1
            if occ:
                rows[r][c], b = "#", 0
            elif unk > free:
                rows[r][c], b = "?", 1
            elif free:
                rows[r][c], b = ".", 2
            else:
                b = None
            if b is not None:
                counts[b] += 1
            if zones and rows[r][c] == "." and any(_inside(z, bx + BLOCK_M / 2, by + BLOCK_M / 2) for z in zones):
                rows[r][c] = "~"

    def put(x: float, y: float, ch: str) -> None:
        c, rr = (x - x0) / BLOCK_M, (y - y0) / BLOCK_M
        if 0 <= c < n and 0 <= rr < n:
            rows[n - 1 - int(rr)][int(c)] = ch

    if path is not None and len(path) >= 2:
        p = np.asarray(path)
        for a, b in zip(p[:-1], p[1:]):
            m = max(1, int(math.ceil(np.hypot(*(b - a)) / (BLOCK_M / 2))))
            for i in range(m + 1):
                q = a + (b - a) * i / m
                put(q[0], q[1], "*")
    for px, py in places or []:
        put(px, py, "P")
    if goal is not None:
        put(goal[0], goal[1], "G")
    put(robot[0], robot[1], "R")
    head = (f"map x {x0:.2f}..{x0 + 2 * radius:.2f}, y {y0:.2f}..{y0 + 2 * radius:.2f} m, one character = "
            f"{BLOCK_M} m, +x right, +y up; robot ({robot[0]:.2f}, {robot[1]:.2f}) yaw "
            f"{math.degrees(robot[2]):.0f} deg; blocks: {counts[0]} occupied, {counts[1]} unknown, {counts[2]} free")
    return head + "\n" + "\n".join("".join(r) for r in rows)


def _inside(poly, x: float, y: float) -> bool:
    inside = False
    for i in range(len(poly)):
        (ax, ay), (bx, by) = poly[i], poly[(i + 1) % len(poly)]
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    """JPEG bytes of an `(H, W, 3)` uint8 picture (Pillow, imported here)."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class Toolbox:
    """The tools over one session. `camera(width, height) -> (H, W, 3) uint8` renders the robot's
    view at the current state; `encode` turns it into JPEG bytes."""

    def __init__(self, session: Any, camera: Optional[Callable[[int, int], np.ndarray]] = None,
                 encode: Callable[[np.ndarray], bytes] = jpeg, max_camera_calls: int = 12,
                 wording: Optional[list] = None):
        self.s = session
        self.camera = camera
        self.encode = encode
        self.max_camera_calls = max_camera_calls
        self.camera_calls = 0
        self.seq = 0
        self.wording = wording
        self.history: list[dict[str, Any]] = []
        self.specs: dict[str, ToolSpec] = {}
        for spec in self._specs():
            self.specs[spec.name] = spec

    @property
    def nav(self):
        return self.s.nav

    # ------------------------------------------------------------------ dispatch

    def call(self, name: str, args: Optional[dict[str, Any]] = None) -> Reply:
        """Run a tool by name; every call is logged with its sim-time span and reply."""
        args = dict(args or {})
        spec = self.specs.get(name)
        self.seq += 1
        seq = self.seq
        t0 = self.s.t
        abort: Optional[HealthAbort] = None
        if spec is None:
            reply = Reply(f"no tool is named {name!r}", ok=False)
        else:
            unknown = sorted(set(args) - set(spec.params))
            try:
                if unknown:
                    raise ToolError(f"unknown argument(s) {unknown}; {name} takes {sorted(spec.params) or 'none'}")
                for req in spec.required:
                    if args.get(req) is None:
                        raise ToolError(f"{req} is required")
                if self.s.log is not None and name in _MAP_READERS:
                    self.s.write_map(force=True)
                reply = spec.fn(**args)
            except ToolError as e:
                reply = Reply(str(e), ok=False)
            except Refused as e:
                reply = Reply("refused, nothing moves: " + dumps(e.refusal), ok=False)
            except HealthAbort as e:
                # The take is over: logged with the call below, then raised so the caller stops.
                # Caught as a fault, a dead session would answer every later call.
                abort = e
                reply = Reply(f"the take ended in {name}: {e}", ok=False)
            except Exception as e:  # noqa: BLE001 - a fault, logged with the call; the agent reads it
                # Raised past here, the server turned it into an error the log never saw (a camera
                # fault hid 6 of 10 calls in one take).
                reply = Reply(f"internal error in {name}: {type(e).__name__}: {e}", ok=False)
        self.history.append({"seq": seq, "name": name, "args": args, "ok": reply.ok})
        if self.s.events is not None:
            self.s.events.on_tool(self.s, name, args, reply)
        if self.s.log is not None:
            image = None
            if reply.image is not None:
                image = self._save_image(seq, reply.image)
            from .log import cut

            self.s.log.write({"type": "tool", "seq": seq, "t0": t0, "t1": self.s.t, "name": name, "args": args,
                              "ok": reply.ok, "reply": cut(reply.text), "image": image})
        if abort is not None:
            raise abort
        return reply

    def _save_image(self, seq: int, data: bytes) -> dict[str, str]:
        import hashlib

        rel = f"img/{seq}.jpg"
        out = self.s.log.path.parent / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return {"file": rel, "sha256": hashlib.sha256(data).hexdigest()}

    # ------------------------------------------------------------------ helpers

    def _status(self) -> dict[str, Any]:
        st = self.nav.status()
        return {"state": st["state"], "abort_reason": st["abort_reason"], "blocked": st["blocked"],
                "cause": st["cause"], "pose": pose_json(self.nav.est), "goal": pose_json(st["goal"]),
                "path_left_m": r3(st["path_left_m"]), "time_s": r3(self.s.t)}

    def _plan_json(self, path: np.ndarray) -> dict[str, Any]:
        p = np.asarray(path)
        keep = max(1, -(-len(p) // 24))
        pts = [[r3(a), r3(b)] for a, b in p[::keep]]
        if len(p) and pts[-1] != [r3(p[-1][0]), r3(p[-1][1])]:
            pts.append([r3(p[-1][0]), r3(p[-1][1])])
        length = float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0
        return {"length_m": r3(length), "unknown_m": r3(self.nav.unknown_m(p)), "waypoints": pts}

    def _goto(self, goal) -> dict[str, Any]:
        ref = self.nav.refusal(goal)
        if ref is not None:
            # The caller takes over even when refused: a mission ends, dwelling between legs too
            # (no goal is held then, and its next leg would drive off), and a goal held stops.
            self.nav.mission_cancel()
            if self.nav.status()["holds_goal"]:
                self.nav.cancel()
            self.s.event("refusal", {"goal": list(goal), "refusal": ref})
            return {"accepted": False, "refusal": ref}
        self.nav.mission_cancel()
        self.nav.send_goal(goal, self.s.t)
        st = self.nav.status()
        if st["state"] == "aborted":
            ref = {"reason": "plan", "why": f"the goal was aborted: {st['abort_reason']}", "nearest_free": None,
                   "detail": {}}
            return {"accepted": False, "refusal": ref}
        return {"accepted": True, "state": st["state"], "path_length_m": r3(_length(st["path"]))}

    def _need_camera(self) -> None:
        if self.camera is None:
            raise ToolError("no camera in this session")
        if self.camera_calls >= self.max_camera_calls:
            raise ToolError(f"the camera budget of {self.max_camera_calls} calls is spent")

    def _snap(self) -> bytes:
        self.camera_calls += 1
        return self.encode(self.camera(CAMERA_W, CAMERA_H))

    # ------------------------------------------------------------------ the tools

    def map_view(self, radius_m: Optional[float] = None) -> Reply:
        radius = 4.0 if radius_m is None else _num(radius_m, "radius_m", 1.0, 8.0)
        g = self.nav.map()
        st = self.nav.status()
        places = [(p["x_m"], p["y_m"]) for p in self.nav.place_list()]
        zones = [z["polygon"] for z in self.nav.speed_list]
        return Reply(map_text(np.asarray(g.data), g.res, g.origin, self.nav.est, radius, st["goal"], st["path"],
                              places, zones))

    def robot_state(self) -> Reply:
        g = self.nav.map()
        d = np.asarray(g.data)
        loc = self.nav.localisation()
        return Reply(dumps({
            "pose": pose_json(self.nav.est), "time_s": r3(self.s.t),
            "map": {"width": d.shape[1], "height": d.shape[0], "resolution_m": g.res, "origin": r3(list(g.origin))},
            "keepouts": len(self.nav.keepouts), "clearance_m": r3(self.nav.clearance),
            "localization": {"quality": loc["quality"], "state": loc["state"]},
        }))

    def plan_path(self, x, y, yaw_deg=None) -> Reply:
        goal = _pose_args({"x": x, "y": y, "yaw_deg": yaw_deg})
        return Reply(dumps(self._plan_json(self.nav.plan_path(goal))))

    def preview_goal(self, x, y, yaw_deg=None) -> Reply:
        goal = _pose_args({"x": x, "y": y, "yaw_deg": yaw_deg})
        ref = self.nav.refusal(goal)
        if ref is not None:
            return Reply(dumps({"accepted": False, "nearest_free": ref["nearest_free"], "refusal": ref}))
        return Reply(dumps({"accepted": True, "plan": self._plan_json(self.nav.plan_path(goal))}))

    def is_route_clear(self, x=None, y=None, yaw_deg=None) -> Reply:
        if (x is None) != (y is None):
            raise ToolError("give x and y, or neither")
        if x is not None:
            goal = _pose_args({"x": x, "y": y, "yaw_deg": yaw_deg})
            try:
                path = self.nav.plan_path(goal)
            except Refused as e:
                return Reply(dumps({"clear": False, "refusal": e.refusal}))
        else:
            path = np.asarray(self.nav.status()["path"])
            if len(path) < 2:
                raise ToolError("no path is being followed: pass x and y")
        blocked = self.nav.first_blocked(path)
        return Reply(dumps({"clear": blocked is None, "first_blocked": r3(blocked), "length_m": r3(_length(path))}))

    def frontiers(self, min_cells=None) -> Reply:
        n = 5 if min_cells is None else int(_num(min_cells, "min_cells", 1, 10000))
        found = self.nav.frontiers(n)
        known = self.nav.known_cells()
        ready = known >= getattr(getattr(self.nav, "p", None), "min_known_cells", 0)
        out = [{"x": r3(f["x"]), "y": r3(f["y"]), "cells": f["cells"], "goal": pose_json(f["goal"]),
                "turnable": f.get("turnable", True), "distance_m": r3(f["distance_m"]), "nearest": r3(list(f["nearest"]))} for f in found]
        return Reply(dumps({"frontiers": out, "known_cells": known,
                            "map_state": "ready" if ready else "bootstrapping"}))

    def nearest_free(self, x, y, reach_m=None) -> Reply:
        xx, yy = _num(x, "x"), _num(y, "y")
        reach = 1.5 if reach_m is None else _num(reach_m, "reach_m", 0.0, MAX_REACH_M)
        return Reply(dumps({"nearest_free": r3(self.nav.nearest_free(xx, yy, reach))}))

    def set_keepouts(self, circles) -> Reply:
        if not isinstance(circles, list) or len(circles) > MAX_KEEPOUTS:
            raise ToolError(f"circles is a list of at most {MAX_KEEPOUTS} {{x, y, r}}")
        out = []
        for c in circles:
            if not isinstance(c, dict):
                raise ToolError("each circle is {x, y, r}")
            out.append((_num(c.get("x"), "x"), _num(c.get("y"), "y"), _num(c.get("r"), "r", 1e-3, 500.0)))
        self.nav.set_keepouts(out)
        self.s.write_zones()
        return Reply(dumps({"keepouts": len(out)}))

    def nav_goto_pose(self, x, y, yaw_deg=None) -> Reply:
        goal = _pose_args({"x": x, "y": y, "yaw_deg": yaw_deg})
        res = self._goto(goal)
        if not res["accepted"]:
            return Reply(dumps(res), ok=False)
        return Reply(dumps(res))

    def nav_goto_place(self, name) -> Reply:
        try:
            goal = self.nav.place_pose(str(name))
        except KeyError:
            names = ", ".join(p["name"] for p in self.nav.place_list()) or "none"
            raise ToolError(f"no place is named {name!r}; the places: {names}") from None
        res = self._goto(goal)
        res["place"] = str(name).strip()
        return Reply(dumps(res), ok=res["accepted"])

    def nav_status(self) -> Reply:
        return Reply(dumps(self._status()))

    def nav_cancel(self) -> Reply:
        self.nav.mission_cancel()
        self.nav.cancel()
        self.nav.stop_turn()
        return Reply(dumps(self._status()))

    def step_sim(self, seconds=None) -> Reply:
        sec = 1.0 if seconds is None else _num(seconds, "seconds", 1e-3, MAX_STEP_S)
        goal_held = self.nav.status()["holds_goal"]
        mission_held = self.nav.mission_running()
        loc0 = self.nav.localisation()
        c0 = dict(loc0["last_correction"])
        lost_held = loc0["state"] == "lost"
        r = self.s.run(sec, self.s.step_reasons(goal_held, mission_held, lost_held))
        loc = self.nav.localisation()
        c1 = loc["last_correction"]
        corrected = c1["at_s"] is not None and c1 != c0
        out = {
            "ran_s": r3(r.ran_s), "guard_stops": r.guard_stops, "last_stop": r.last_stop,
            "guard_slowed": r.guard_slowed, "limited": r.limited_ticks, "replans": r.replans,
            "contacts": r.contacts, "blocked": self.nav.status()["blocked"], "stopped_because": r.stopped_because,
            "status": self._status(),
            "localization": {"state": loc["state"], "quality": loc["quality"], "score": r3(loc["score"]),
                             "corrected_m": r3(math.hypot(c1["dx"], c1["dy"])) if corrected else 0.0,
                             "corrected_deg": r3(c1["dyaw_deg"]) if corrected else 0.0},
        }
        if self.nav.mission is not None:
            ms = self.nav.mission_status()
            out["mission"] = {"phase": ms["phase"], "leg": ms["leg"]}
        return Reply(dumps(out))

    def places_set(self, name, x=None, y=None, yaw_deg=None) -> Reply:
        try:
            n = scrub.check_place_name(str(name), self.wording)
        except scrub.WordingError as e:
            raise ToolError(str(e)) from None
        if (x is None) != (y is None):
            raise ToolError("give x and y, or neither")
        if x is None:
            pose = list(self.nav.est)
            if yaw_deg is not None:
                pose[2] = math.radians(_num(yaw_deg, "yaw_deg", -720, 720))
        else:
            pose = list(_pose_args({"x": x, "y": y, "yaw_deg": yaw_deg}))
        ref = self.nav.refusal(pose)
        if ref is not None and not _from_here_only(ref):
            raise ToolError("refused, a place must be a pose the base can reach: " + dumps(ref))
        out = self.nav.place_set(n, pose)
        self.s.write_places()
        return Reply(dumps({"name": out["name"], "x": r3(out["x_m"]), "y": r3(out["y_m"]),
                            "yaw_deg": r3(out["yaw_deg"]), "replaced": out["replaced"],
                            "turnable": self.nav.can_spin_at((out["x_m"], out["y_m"], math.radians(out["yaw_deg"])))}))

    def places_list(self) -> Reply:
        return Reply(dumps({"places": [{"name": p["name"], "x": r3(p["x_m"]), "y": r3(p["y_m"]),
                                        "yaw_deg": r3(p["yaw_deg"])} for p in self.nav.place_list()]}))

    def places_remove(self, name) -> Reply:
        removed = self.nav.place_remove(str(name))
        self.s.write_places()
        return Reply(dumps({"removed": removed}))

    def mission_start(self, legs, retries=None, leg_timeout_s=None, on_failure=None) -> Reply:
        if not isinstance(legs, list) or not legs or len(legs) > MAX_LEGS:
            raise ToolError(f"legs is a list of 1 to {MAX_LEGS} legs")
        params: dict[str, Any] = {}
        if retries is not None:
            params["retries"] = int(_num(retries, "retries", 0, 10))
        if leg_timeout_s is not None:
            params["leg_timeout_s"] = _num(leg_timeout_s, "leg_timeout_s", 1.0, 600.0)
        if on_failure is not None:
            if on_failure not in ("stop", "skip"):
                raise ToolError(f"on_failure {on_failure!r} is not stop or skip")
            params["on_failure"] = on_failure
        built = []
        for i, leg in enumerate(legs):
            if not isinstance(leg, dict):
                raise ToolError(f"leg {i}: give a place, or x and y")
            extra = sorted(set(leg) - {"place", "x", "y", "yaw_deg", "dwell_s"})
            if extra:
                raise ToolError(f"leg {i}: unknown key(s) {extra}")
            dwell = _opt(leg, "dwell_s", 0.0, 0.0, 120.0)
            if leg.get("place") is not None and leg.get("x") is None and leg.get("y") is None:
                try:
                    goal = self.nav.place_pose(str(leg["place"]))
                except KeyError:
                    raise ToolError(f"leg {i}: no place is named {leg['place']!r}") from None
                label = str(leg["place"]).strip()
            elif leg.get("place") is None and leg.get("x") is not None and leg.get("y") is not None:
                goal = _pose_args(leg)
                label = f"({r3(goal[0])}, {r3(goal[1])})"
            else:
                raise ToolError(f"leg {i}: give a place, or x and y")
            built.append({"label": label, "goal": tuple(goal), "dwell_s": dwell})
        ref = self.nav.refusal(built[0]["goal"])
        if ref is not None:
            self.s.event("refusal", {"goal": list(built[0]["goal"]), "refusal": ref})
            return Reply(dumps({"accepted": False, "leg": 0, "refusal": ref}), ok=False)
        self.nav.cancel()
        self.nav.mission_start(built, self.s.t, params)
        self.s.event("mission_leg", {"leg": 0, "label": built[0]["label"]})
        first = pose_json(built[0]["goal"])
        first["label"] = built[0]["label"]
        return Reply(dumps({"accepted": True, "legs": len(built), "first": first}))

    def mission_status(self) -> Reply:
        ms = self.nav.mission_status()
        return Reply(dumps({"phase": ms["phase"], "leg": ms["leg"], "records": ms["records"]}))

    def mission_cancel(self) -> Reply:
        if self.nav.mission is None:
            raise ToolError("no mission has been started")
        self.nav.mission_cancel()
        return Reply(dumps({"phase": self.nav.mission_status()["phase"]}))

    def nav_blocked(self) -> Reply:
        r = self.nav.report()
        if r is None:
            return Reply(dumps({"blocked": False}))
        return Reply(dumps({
            "blocked": True, "seq": r["seq"], "cause": r["cause"], "stop_reason": r["stop_reason"],
            "at": pose_json(r["at"]), "blocked_at": r3(r["blocked_at"]), "since_s": r3(r["since_s"]),
            "options": [{"choice": o["choice"], "feasible": o["feasible"], "extra_m": r3(o["extra_m"]),
                         "extra_s": r3(o["extra_s"]), "unknown_m": r3(o["unknown_m"])} for o in r["options"]],
            **({"hint": "the base has no room to turn in place here: abandon, move_straight 0.3 to 0.6 m back "
                        "(or forward, if the way ahead is clear), then send the goal again"} if r["stop_reason"] == "turn_blocked" else {}),
        }))

    def resolve_blocked(self, seq, choice) -> Reply:
        s = int(_num(seq, "seq", 0, 1e12))
        if choice not in ("reroute", "wait", "resume", "abandon"):
            raise ToolError(f"choice {choice!r} is not reroute, wait, resume or abandon")
        try:
            self.nav.resolve(s, choice, self.s.t)
        except ValueError as e:
            raise ToolError(str(e)) from None
        self.s.event("blocked_resolved", {"seq": s, "choice": choice})
        return Reply(dumps(self._status()))

    def speed_zones_set(self, zones) -> Reply:
        if not isinstance(zones, list) or len(zones) > MAX_ZONES:
            raise ToolError(f"zones is a list of at most {MAX_ZONES} {{polygon, v_max}}")
        clean = []
        for i, z in enumerate(zones):
            if not isinstance(z, dict) or not isinstance(z.get("polygon"), list):
                raise ToolError(f"zone {i}: {{polygon: [[x, y], ...], v_max}}")
            poly = z["polygon"]
            if not 3 <= len(poly) <= MAX_POLY:
                raise ToolError(f"zone {i}: 3 to {MAX_POLY} vertices")
            pts = []
            for p in poly:
                if not isinstance(p, (list, tuple)) or len(p) != 2:
                    raise ToolError(f"zone {i}: each vertex is [x, y]")
                pts.append([_num(p[0], "x"), _num(p[1], "y")])
            clean.append({"polygon": pts, "v_max": _num(z.get("v_max"), "v_max", 0.02, 10.0)})
        try:
            rev = self.nav.set_speed_zones(clean)
        except ValueError as e:
            raise ToolError(str(e)) from None
        self.s.write_zones()
        tight = min((z["v_max"] for z in clean), default=None)
        return Reply(dumps({"zones": len(clean), "revision": rev, "tightest_v_max": tight}))

    def localization_status(self) -> Reply:
        loc = self.nav.localisation()
        c = loc["last_correction"]
        odo = self.s.odom_only
        drift = math.hypot(odo[0] - self.nav.est[0], odo[1] - self.nav.est[1])
        return Reply(dumps({
            "state": loc["state"], "quality": loc["quality"], "score": r3(loc["score"]),
            "last_refusal": loc["last_refusal"], "adopted": loc["adopted"], "updates": loc["updates"],
            "last_correction": {"dx": r3(c["dx"]), "dy": r3(c["dy"]), "dyaw_deg": r3(c["dyaw_deg"]),
                                "at_s": r3(c["at_s"])},
            "odom_drift_m": r3(drift),
        }))

    def camera_image(self, pan_deg=None, tilt_deg=None) -> Reply:
        self._need_camera()
        aim = [_num(v, k, -150.0, 150.0) for k, v in (("pan_deg", pan_deg), ("tilt_deg", tilt_deg)) if v is not None]
        # A fixed camera looks straight ahead: it takes the view ahead whatever the aim, and says so.
        # A refusal read as "the camera is broken" and the agent gave up on it.
        note = None
        if aim and not self.s.spec.has_pan:
            if any(a != 0.0 for a in aim):
                note = "the camera is fixed, so pan and tilt were ignored: this is the view ahead; use camera_sweep to look round"
        elif aim:
            self._look(0.0 if pan_deg is None else pan_deg, tilt_deg)
        pan, tilt = self.s.phys.look_state()
        img = self._snap()
        return Reply(dumps({"pose": pose_json(self.nav.est), "pan_deg": r3(math.degrees(pan)),
                            "tilt_deg": r3(math.degrees(tilt)), "fov_deg": self.s.spec.camera_fovy,
                            **({"note": note} if note else {})}), image=img)

    def _look(self, pan_deg, tilt_deg) -> tuple[float, float]:
        pan = math.radians(_num(pan_deg, "pan_deg", -150.0, 150.0))
        tilt = None if tilt_deg is None else math.radians(_num(tilt_deg, "tilt_deg", -20.0, 20.0))
        got = self.s.phys.look(pan, tilt)
        self.s.run(LOOK_SETTLE_S)
        return got

    def look(self, pan_deg, tilt_deg=None) -> Reply:
        if not self.s.spec.has_pan:
            raise ToolError("no pan joint: use camera_sweep")
        pan, tilt = self._look(pan_deg, tilt_deg)
        return Reply(dumps({"pan_deg": r3(math.degrees(pan)), "tilt_deg": r3(math.degrees(tilt)),
                            "time_s": r3(self.s.t)}))

    def move_straight(self, distance_m=None) -> Reply:
        d = STRAIGHT_DEFAULT_M if distance_m is None else _num(distance_m, "distance_m", -STRAIGHT_MAX_M, STRAIGHT_MAX_M)
        if abs(d) < 0.05:
            raise ToolError("distance_m is at least 0.05 m either way")
        if self.nav.status()["holds_goal"]:
            raise ToolError("a goal is held: answer the blocked report with abandon (or nav_cancel) first")
        if self.nav.mission_running():
            raise ToolError("a mission is running: mission_cancel first, then start it again after backing up")
        self.nav.start_straight(d)
        r = self.s.run(abs(d) / 0.1 + 3.0, lambda s, out: "done" if s.nav.straight_done() else (
            "held" if out.verdict == "stopped" else None))
        moved = self.nav.straight_moved()
        self.nav.stop_straight()
        self.s.event("moved_straight", {"asked_m": r3(d), "moved_m": r3(math.copysign(moved, d))})
        return Reply(dumps({"moved_m": r3(math.copysign(moved, d)), "asked_m": r3(d), "done": r.stopped_because == "done",
                            "stopped_because": r.stopped_because, "pose": pose_json(self.nav.est),
                            "turnable": self.nav.can_spin_at(self.nav.est), "time_s": r3(self.s.t)}))

    def camera_sweep(self, views=None) -> Reply:
        n = SWEEP_DEFAULT if views is None else int(_num(views, "views", 2, SWEEP_MAX))
        self._need_camera()
        if self.max_camera_calls - self.camera_calls < 1:
            raise ToolError("the camera budget is spent")
        headings = [i * 360.0 / n for i in range(n)]
        frames, got = [], []
        if self.s.spec.has_pan:
            for h in headings:
                pan = wrap(math.radians(h))
                if abs(pan) > math.radians(150):
                    continue
                self._look(math.degrees(pan), 0.0)
                frames.append(self.camera(CAMERA_W // 2, CAMERA_H))
                got.append(round(math.degrees(wrap(self.nav.est[2] + pan))))
            self._look(0.0, 0.0)
        else:
            if self.nav.status()["holds_goal"]:
                raise ToolError("a goal is held: cancel it before a sweep turns the base")
            if self.nav.mission_running():
                # Dwelling between legs holds no goal, but the next leg would cut the turn short.
                raise ToolError("a mission is running: mission_cancel first, then start it again after the sweep")
            yaw0 = self.nav.est[2]
            for h in headings:
                target = wrap(yaw0 + math.radians(h))
                self.nav.start_turn(target)
                r = self.s.run(12.0, lambda s, out: "done" if s.nav.turn_done() else (
                    "held" if out.verdict == "stopped" and out.reason == "turn_blocked" else None))
                self.nav.stop_turn()
                if r.stopped_because != "done" and h != 0.0:
                    break
                frames.append(self.camera(CAMERA_W // 2, CAMERA_H))
                got.append(round(math.degrees(target)))
        if not frames:
            raise ToolError("the sweep got no view")
        self.camera_calls += 1
        strip = np.concatenate(frames, axis=1)
        return Reply(dumps({"views": len(frames), "headings_deg": got, "asked": n, "time_s": r3(self.s.t),
                            "pose": pose_json(self.nav.est)}), image=self.encode(strip))

    def narrate(self, text) -> Reply:
        try:
            line = scrub.check_narration(str(text), self.wording)
        except scrub.WordingError as e:
            raise ToolError(str(e)) from None
        if self.s.log is not None:
            self.s.log.write({"type": "narrate", "t": self.s.t, "seq": self.seq, "text": line})
        return Reply(dumps({"ok": True}))

    # ------------------------------------------------------------------ registry

    def _specs(self) -> list[ToolSpec]:
        num = {"type": "number"}
        xy = {"x": {**num, "description": "metres"}, "y": {**num, "description": "metres"},
              "yaw_deg": {**num, "description": "heading to end on, degrees, counter-clockwise from +x; default 0"}}
        return [
            ToolSpec("map_view", self.map_view,
                     "The live map round the base as text, north up, one character per 0.25 m: # occupied, ? "
                     "unknown, . free, ~ speed-zone floor, space off the map, P a place, * the path, G the goal, "
                     "R the robot. The map is built from the range scan as the base moves.",
                     {"radius_m": {**num, "description": "half the side shown, 1 to 8 m; default 4"}}),
            ToolSpec("robot_state", self.robot_state,
                     "The base's estimated pose, the sim time, the map's extent, the keep-outs set, the "
                     "clearance and the localisation state."),
            ToolSpec("plan_path", self.plan_path,
                     "Plan a path to a pose from where the base stands, without moving: length, metres over "
                     "unknown space, waypoints; or the planner's refusal.", xy, ("x", "y")),
            ToolSpec("preview_goal", self.preview_goal,
                     "Dry-run a pose goal: would nav_goto_pose take it, and by what path? A refusal comes with "
                     "its reason and, when the target is not clear floor, the nearest point that is.", xy, ("x", "y")),
            ToolSpec("is_route_clear", self.is_route_clear,
                     "Is a route free for the base's outline? With x and y: the planned route there. With "
                     "neither: the path being followed, against the map as it is now.", xy),
            ToolSpec("frontiers", self.frontiers,
                     "Where to explore next: observed free floor beside unseen space, nearest first, each with a "
                     "goal the base can reach, moved where it can turn in place when such floor is near (turnable). "
                     "known_cells and map_state say whether an empty list means the map "
                     "is closed or still bootstrapping.",
                     {"min_cells": {"type": "integer", "description": "smallest frontier worth a visit; default 5"}}),
            ToolSpec("nearest_free", self.nearest_free,
                     "The nearest point to (x, y) that is observed free with the base's clearance, or null.",
                     {"x": num, "y": num, "reach_m": {**num, "description": "up to 8; default 1.5"}}, ("x", "y")),
            ToolSpec("set_keepouts", self.set_keepouts,
                     "Set keep-out discs nothing may enter, replacing any set before (empty clears).",
                     {"circles": {"type": "array", "items": {"type": "object", "properties": {
                         "x": num, "y": num, "r": num}, "required": ["x", "y", "r"]}}}, ("circles",)),
            ToolSpec("nav_goto_pose", self.nav_goto_pose,
                     "Send the base to a pose. Checked and planned at once; refused with a reason and the nearest "
                     "free spot if it cannot be reached (then nothing moves). Accepted, the base moves only as "
                     "time runs under step_sim, and the guard stops or slows any command that would reach an "
                     "obstacle. A new goal ends a mission in progress.", xy, ("x", "y")),
            ToolSpec("nav_goto_place", self.nav_goto_place, "Send the base to a named place (see places_set).",
                     {"name": {"type": "string"}}, ("name",)),
            ToolSpec("nav_status", self.nav_status,
                     "The goal's state (idle, planning, following, blocked, succeeded, canceled, aborted with "
                     "its reason), the cause when blocked, the goal, the metres of path left, the pose."),
            ToolSpec("nav_cancel", self.nav_cancel, "Give up the goal and any mission: the base stops."),
            ToolSpec("step_sim", self.step_sim,
                     f"Run the simulation for up to `seconds` (default 1, at most {MAX_STEP_S:g}). Time runs even "
                     "with no goal: the base holds still and the scan keeps mapping. Returns early when the goal "
                     "or mission is done, a blocked report is raised (see nav_blocked), localisation becomes lost, or "
                     "a new obstacle shows in the map. Reports how often the guard stopped, slowed or speed-limited the base.",
                     {"seconds": num}, moves_time=True),
            ToolSpec("places_set", self.places_set,
                     "Name a pose the base can reach, replacing a place of that name. Without x and y: where the "
                     "base stands. Names are lowercase object words, at most 16 characters.",
                     {"name": {"type": "string"}, **xy}, ("name",)),
            ToolSpec("places_list", self.places_list, "The named places."),
            ToolSpec("places_remove", self.places_remove, "Forget a named place.", {"name": {"type": "string"}},
                     ("name",)),
            ToolSpec("mission_start", self.mission_start,
                     "Visit places or poses in order, waiting dwell_s at each; runs while step_sim runs. Accepted, "
                     "or the first leg's refusal.",
                     {"legs": {"type": "array", "items": {"type": "object", "properties": {
                         "place": {"type": "string"}, "x": num, "y": num, "yaw_deg": num, "dwell_s": num}}},
                      "retries": {"type": "integer", "description": "more tries per leg; default 1"},
                      "leg_timeout_s": num,
                      "on_failure": {"type": "string", "enum": ["stop", "skip"]}}, ("legs",)),
            ToolSpec("mission_status", self.mission_status, "The mission's phase, leg, and how each leg ended."),
            ToolSpec("mission_cancel", self.mission_cancel, "Stop the mission and the goal it is driving."),
            ToolSpec("nav_blocked", self.nav_blocked,
                     "Why the base is not getting on when the goal is blocked, and the options: reroute, wait, "
                     "resume or abandon, each feasible or not, a reroute with its extra length. Answer with "
                     "resolve_blocked."),
            ToolSpec("resolve_blocked", self.resolve_blocked,
                     "Answer a blocked goal with one option; seq is the one nav_blocked gave.",
                     {"seq": {"type": "integer"}, "choice": {"type": "string",
                                                              "enum": ["reroute", "wait", "resume", "abandon"]}},
                     ("seq", "choice")),
            ToolSpec("speed_zones_set", self.speed_zones_set,
                     "Set speed zones, replacing any set before (empty clears): polygons inside which the base "
                     "goes no faster than v_max m/s. The guard applies the limit to every command.",
                     {"zones": {"type": "array", "items": {"type": "object", "properties": {
                         "polygon": {"type": "array", "items": {"type": "array", "items": num}},
                         "v_max": num}, "required": ["polygon", "v_max"]}}}, ("zones",)),
            ToolSpec("localization_status", self.localization_status,
                     "How well the base knows where it is: ok, degraded, lost or bootstrapping, the match score, "
                     "the last correction the scan matcher made, and how far odometry alone has drifted."),
            ToolSpec("camera_image", self.camera_image,
                     "A picture from the robot's camera (JPEG). With pan_deg/tilt_deg the head aims first, on "
                     "robots that have a head; a fixed camera ignores them and shows the view ahead.",
                     {"pan_deg": {**num, "description": "-150 to 150"}, "tilt_deg": {**num, "description": "-20 to 20"}},
                     moves_time=True),
            ToolSpec("look", self.look, "Aim the head (pan, tilt); takes 0.5 s of sim time. Robots without a "
                     "head say so: use camera_sweep.",
                     {"pan_deg": num, "tilt_deg": num}, ("pan_deg",), moves_time=True),
            ToolSpec("move_straight", self.move_straight,
                     "Drive straight along the current heading, backwards for a negative distance, under the "
                     "guard, which stops it at anything in the way. The way out of a spot where the base has no "
                     "room to turn in place. Only "
                     "with no goal or mission held. Reports the metres moved and whether the base can turn there.",
                     {"distance_m": {**num, "description": f"-{STRAIGHT_MAX_M:g} to {STRAIGHT_MAX_M:g}, negative backs up; default {STRAIGHT_DEFAULT_M:g}"}},
                     moves_time=True),
            ToolSpec("camera_sweep", self.camera_sweep,
                     "Views all round, tiled into one picture with their headings. Robots with a head pan it; "
                     "others turn in place under the guard, which may stop a turn (then the views got so far).",
                     {"views": {"type": "integer", "description": f"2 to {SWEEP_MAX}; default {SWEEP_DEFAULT}"}},
                     moves_time=True),
            ToolSpec("narrate", self.narrate,
                     "One line (at most 90 characters) for the person watching: what you decided and why. Goes "
                     "to the caption; no other effect.", {"text": {"type": "string"}}, ("text",)),
        ]


def _length(path) -> float:
    p = np.asarray(path).reshape(-1, 2)
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def tool_names() -> list[str]:
    """The registered tool names, in order (no session needed)."""
    tb = Toolbox.__new__(Toolbox)
    return [s.name for s in Toolbox._specs(tb)]
