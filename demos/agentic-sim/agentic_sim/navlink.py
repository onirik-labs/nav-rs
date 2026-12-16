"""The one module that imports nav_rs: everything the demo asks of the stack goes through here.

One `NavLink` holds the live map (built from range scans), the scan localiser, the navigator and
its host loop, the guard, goal checks, named places, the mission sequencer, keep-outs and speed
zones. `tick()` is one 20 Hz control tick in the order of the nav_rs host contract: crop, serve
the plan request, the navigator's proposal, one guard pass, the verdict told back. The twist it
returns is the guard's output and nothing else.

Times are sim seconds from the session start. Poses are `(x, y, theta)` in the map frame, which
is the world frame of the aligned scene.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

try:  # the compiled extension, installed into the demo's venv as a wheel (`just demo-setup`)
    import nav_rs

    IMPORT_ERROR: Optional[str] = None
except ImportError as e:  # pragma: no cover - depends on the host
    nav_rs = None  # type: ignore[assignment]
    IMPORT_ERROR = str(e)

# Integrator stamps must look like host-epoch nanoseconds; sim time is added to this fixed base.
# It is a constant, never a clock reading, and it is never logged.
STAMP_BASE_NS = 1_600_000_000_000_000_000
# A straight move (`start_straight`): its top speed, m/s, and how close to its distance is done, m.
STRAIGHT_V = 0.15
STRAIGHT_TOL_M = 0.02
# The crop a turn-room check (`can_spin_at`) reads: 32 cells of 5 cm cover the Go2-W's turning
# circle (0.46 m) with the inflation round it.
SPIN_CROP_CELLS = 32
# Straight lead-ins `_plan` tries, m, when a path would open with a turn the guard holds.
LEAD_IN_M = (0.35, 0.6)
# ...and the sharpest bend onto the rest of the path after one, rad: MPPI bends on arcs, not in place.
LEAD_IN_BEND_RAD = math.radians(60.0)
# How far `refusal` looks for a spot with room to turn when a goal has none, m.
TURN_ROOM_REACH_M = 0.8

# What each capability the demo uses needs from the extension: the names it must export.
REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "pose_math": ("compose", "inverse", "between"),
    "navigator": ("Navigator",),
    "guard": ("guard",),
    "goal_check": ("check_goal", "GoalRefusal", "nearest_free"),
    "places": ("Places",),
    "mission": ("Mission",),
    "speed_zones": ("SpeedZones",),
    "localizer": ("Localizer",),
    "mapper": ("Mapper", "RangeScan"),
    "turn_in_place": ("guard",),
}
# The capabilities the demo cannot run without (it is about them: no fallback).
NEEDED = ("navigator", "guard", "goal_check", "places", "mission", "speed_zones", "localizer", "mapper")


def caps() -> dict[str, bool]:
    """Which capabilities the installed extension provides."""
    if nav_rs is None:
        return {k: False for k in REQUIREMENTS}
    return {k: all(hasattr(nav_rs, n) for n in names) for k, names in REQUIREMENTS.items()}


def require() -> None:
    """`RuntimeError` unless every capability in `NEEDED` is present: the demo is about them."""
    if nav_rs is None:
        raise RuntimeError(f"nav_rs is not importable ({IMPORT_ERROR}); install it with `just demo-setup`")
    missing = [k for k in NEEDED if not caps()[k]]
    if missing:
        raise RuntimeError(f"nav_rs {nav_rs.__version__} lacks {', '.join(missing)}")


def version() -> Optional[str]:
    return None if nav_rs is None else nav_rs.__version__


def diff_drive_odometry(radius: float, track: float, ticks_per_rev: int):
    """`f(t_s, (left, right)) -> (x, y, theta)`: nav_rs's tick integrator for a two-wheel base,
    from where it started, on cumulative ticks."""
    integ = nav_rs.Integrator.diff_drive(radius, track, ticks_per_rev)

    def update(t: float, ticks: Sequence[int]) -> tuple[float, float, float]:
        return tuple(integ.update(STAMP_BASE_NS + int(round(t * 1e9)), [int(v) for v in ticks]).pose)

    return update


def logits() -> tuple[int, int, int]:
    """`(wall, floor, unknown)` logits as the extension writes them: read off a tiny `room`, so
    the demo never hard-codes the stack's constants."""
    g = nav_rs.room(1.0, 0.05, [(-0.1, -0.1, 0.1, 0.1)])
    d = np.asarray(g.data)
    return int(d.max()), int(d.min()), int(nav_rs.GRID_UNKNOWN)


def compose(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return nav_rs.compose(tuple(a), tuple(b))


def between(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return nav_rs.between(tuple(a), tuple(b))


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def in_polygon(poly: Sequence[Sequence[float]], x: float, y: float) -> bool:
    """Whether `(x, y)` is inside `poly` (even-odd crossings of a ray toward +x)."""
    inside = False
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def footprint_radius(fp: dict[str, float]) -> float:
    """The circumscribed radius of a footprint dict (a disc or a box about the turn centre)."""
    if "radius_m" in fp:
        return float(fp["radius_m"])
    xs = (abs(fp["x_min_m"]), abs(fp["x_max_m"]))
    ys = (abs(fp["y_min_m"]), abs(fp["y_max_m"]))
    return math.hypot(max(xs), max(ys))


class Refused(Exception):
    """A goal or a plan refused; `refusal` is the dict the tools report."""

    def __init__(self, refusal: dict[str, Any]):
        super().__init__(refusal.get("why", "refused"))
        self.refusal = refusal


@dataclass
class Extent:
    """The live map's cells: `width` x `height` of `res` metres, lower-left corner `origin`."""

    origin: tuple[float, float]
    width: int
    height: int
    res: float = 0.05


@dataclass
class LinkParams:
    """Everything handed to nav_rs, as dicts of its own parameter names. `None` fields take the
    extension's defaults with the footprint filled in."""

    footprint: dict[str, float]
    limits: dict[str, float]
    controller: str = "rpp"
    dt: float = 0.05
    crop_cells: int = 80
    crop_every: int = 2
    unknown_policy: str = "Forbid"
    inflation_radius_m: float = 0.6
    on_block: str = "ask"
    navigator: dict[str, Any] = field(default_factory=dict)
    mapper: dict[str, Any] = field(default_factory=dict)
    # The simulated scan (240 beams, 1 cm noise) is sharper than the extension's defaults assume:
    # with `tol_m` 0.30 and a 3.3 cm fine step the match dithers a step either way and the error
    # random-walks into the map (Go2-W smoke: mean 0.12 m off the truth); 0.15 m and a 1.7 cm
    # step hold it at 0.07 m.
    localize: dict[str, Any] = field(default_factory=lambda: {"tol_m": 0.15, "fine_div": 6})
    goal_check: dict[str, Any] = field(default_factory=dict)
    mission: dict[str, Any] = field(default_factory=dict)
    min_known_cells: int = 2000
    reference_every_s: float = 2.0
    lost_after_s: float = 2.0
    # A scan is integrated only when the match of the same update confirmed the correction in
    # force (`since_confirmed == 0`): a slipped scan placed from a drifting estimate would bend
    # the map the localiser matches against, and it would then "confirm" the wrong pose.
    # Unconfirmed for more than `degraded_after` updates reads `degraded`, not `ok`.
    degraded_after: int = 2
    # While unconfirmed the matcher searches this much wider window `(xy_m, yaw_rad)` round the
    # held correction: a one-sided slip turns the dead reckoning by tens of degrees in a couple of
    # seconds, past the extension's default window, and the pose could never be found again.
    recover_window: tuple[float, float] = (1.0, math.radians(45.0))
    turn_tol_rad: float = 0.03
    turn_gain: float = 2.0


@dataclass
class TickOut:
    """One control tick: what the navigator asked, what the guard let through, and why."""

    t: float
    est: tuple[float, float, float]
    asked: tuple[float, float]
    cmd: tuple[float, float]
    verdict: str
    reason: Optional[str]
    speed_cap: Optional[float]
    state: str
    abort: Optional[str]
    owner: str
    replanned: bool
    fell_back: bool
    scan: bool
    loc: dict[str, Any]
    blocked_raised: bool
    mission: Optional[dict[str, Any]]


class NavLink:
    """The stack, as the session drives it. See the module docstring."""

    # Set in `__init__`; a class default too, for links the tests build piecewise.
    straight: Optional[tuple[float, float, float, float]] = None

    def __init__(self, params: LinkParams, extent: Extent, start: Sequence[float]):
        require()
        self.p = params
        self.extent = extent
        self.start = tuple(float(v) for v in start)
        self.wall, self.floor, self.unknown = logits()
        fp = params.footprint
        self.clearance = footprint_radius(fp)
        self.cost_params = {
            **nav_rs.default_params("cost"),
            "footprint": fp,
            "unknown_policy": params.unknown_policy,
            "inflation_radius_m": params.inflation_radius_m,
        }
        self.plan_params = {**nav_rs.default_params("plan"), "footprint": fp}
        self.guard_params = {
            **nav_rs.default_params("guard"),
            "footprint": fp,
            "unknown_policy": params.unknown_policy,
        }
        self.follow_params = nav_rs.default_params("follow")
        self.nav_params = {**nav_rs.default_params("navigator"), **params.navigator, "on_block": params.on_block}
        self.goal_params = {**nav_rs.default_params("goal_check"), **params.goal_check}
        self.loc_params = {**nav_rs.default_params("localize"), **params.localize}
        self.mapper = nav_rs.Mapper(
            extent.res,
            extent.width,
            extent.height,
            origin=extent.origin,
            params={**nav_rs.default_params("mapper"), **params.mapper},
        )
        kw = dict(limits=params.limits, footprint=fp, dt=params.dt, follow=self.follow_params)
        if params.controller == "mppi":
            mppi = nav_rs.default_params("mppi")
            # Backing out costs 8 per metre, not 20: at 20 against 12 for progress a long base
            # wedged beside a box keeps asking to turn, the guard refuses (`turn_blocked`) and it
            # never leaves (Go2-W smoke: mission failed in 3 of 3 takes; at 8 done in all).
            mppi["weights"]["reverse"] = 8.0
            kw["mppi"] = mppi
        self.nav = nav_rs.Navigator(self.nav_params, controller=params.controller, **kw)
        self.places = nav_rs.Places()
        self.mission = None
        self.mission_params = {**nav_rs.default_params("mission"), **params.mission}
        self.speed = nav_rs.SpeedZones([], revision=0)
        self.speed_list: list[dict[str, Any]] = []
        self.keepouts: list[tuple[float, float, float]] = []
        self._cost_cache: Optional[tuple[int, Any, Any]] = None
        self.zone_rev = 0
        # map, localiser, crop
        self.map_rev = 0
        self._map_cache: Optional[tuple[int, Any]] = None
        self._plan_cache: Optional[tuple[tuple[int, int], Any]] = None
        self.loc = None
        self.loc_state = "bootstrapping"
        self.loc_status: dict[str, Any] = {}
        self.corr0 = self.start  # map <- odom while the odometry starts at the origin
        self.last_reference_t = -1e9
        self.lost_since: Optional[float] = None
        self.since_confirmed = 0
        self.held_for_loc = False
        self.last_correction = {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0, "at_s": None}
        self.crop = None
        self.crop_seq = 0
        self.crop_t = 0.0
        self.ticks = 0
        self.odom = (0.0, 0.0, 0.0)
        self.est = self.start
        self.goal_rev0 = 0
        # The path revision at the end of the last tick: a reroute adopted between ticks (a
        # resolved blocked report) is a replan too, seen on the next tick.
        self.tick_rev = 0
        self.turn_target: Optional[float] = None
        # A straight move (`start_straight`): the start pose and the signed distance along its heading.
        self.straight: Optional[tuple[float, float, float, float]] = None
        self.now = 0.0

    # ----------------------------------------------------------------- map and localisation

    def known_cells(self) -> int:
        d = np.asarray(self.map().data)
        return int(np.count_nonzero(d != self.unknown))

    def map(self):
        """The live map (cached per revision)."""
        if self._map_cache is None or self._map_cache[0] != self.map_rev:
            self._map_cache = (self.map_rev, self.mapper.map)
        return self._map_cache[1]

    def plan_grid(self):
        """The live map with the keep-out discs painted in as walls: what plans and goal checks
        read."""
        key = (self.map_rev, self.zone_rev)
        if self._plan_cache is None or self._plan_cache[0] != key:
            self._plan_cache = (key, self.walled(self.map()))
        return self._plan_cache[1]

    def walled(self, g):
        """`g` with the keep-out discs painted in as walls; `g` itself with none."""
        if not self.keepouts:
            return g
        d = np.array(g.data, dtype=np.int8, copy=True)
        paint_discs(d, g.res, g.origin, self.keepouts, self.wall)
        return nav_rs.LogitGrid(d, g.res, origin=g.origin)

    def compose_start(self, odom: Sequence[float]) -> tuple[float, float, float]:
        """The dead-reckoned pose in the map frame: odometry alone, no scan correction."""
        return compose(self.start, odom)

    def correction(self) -> tuple[float, float, float]:
        return self.loc.correction if self.loc is not None else self.corr0

    def estimate(self, odom: Sequence[float]) -> tuple[float, float, float]:
        return compose(self.correction(), odom)

    def scan_object(self, ranges: np.ndarray, angle_min: float, angle_step: float, max_range: float):
        return nav_rs.RangeScan(np.asarray(ranges, dtype=np.float64), angle_min, angle_step, max_range)

    def integrate_scan(self, sensor_pose: Sequence[float], scan) -> int:
        seen = self.mapper.integrate(tuple(sensor_pose), scan)
        self.map_rev += 1
        return seen

    def localise(self, scan_points_base: np.ndarray, odom: Sequence[float], t: float) -> None:
        """One scan matched against the live map; the localiser's state after it."""
        if self.loc is None:
            if self.known_cells() < self.p.min_known_cells:
                return
            try:
                self.loc = nav_rs.Localizer(self.map(), self.loc_params, correction=self.corr0)
                self.last_reference_t = t
            except ValueError:
                return  # not enough walls yet: still bootstrapping
        elif t - self.last_reference_t >= self.p.reference_every_s:
            try:
                self.loc.set_reference(self.map())
                self.last_reference_t = t
            except ValueError:
                pass
        before = self.loc.correction
        window = tuple(self.p.recover_window) if self.since_confirmed > 0 else None
        status = self.loc.update(np.asarray(scan_points_base, dtype=np.float64), tuple(odom), window)
        self.since_confirmed = int(status["since_confirmed"])
        self.loc_status = dict(status)
        after = self.loc.correction
        if before != after:
            d = between(before, after)
            self.last_correction = {
                "dx": d[0],
                "dy": d[1],
                "dyaw_deg": math.degrees(d[2]),
                "at_s": t,
            }
        q = status["quality"]
        if q == "lost":
            self.lost_since = t if self.lost_since is None else self.lost_since
        else:
            self.lost_since = None
        if self.lost_since is not None and t - self.lost_since >= self.p.lost_after_s:
            self.loc_state = "lost"
        elif q == "tracking" and self.since_confirmed <= self.p.degraded_after:
            self.loc_state = "ok"
        else:
            self.loc_state = "degraded" if self.loc is not None else "bootstrapping"

    def mapping_allowed(self) -> bool:
        """Whether a scan may be integrated now: before the localiser exists (bootstrap builds
        the map it needs), else only right after a match that confirmed the correction in force.
        Never while lost."""
        if self.loc is None:
            return True
        return self.loc_state != "lost" and self.since_confirmed == 0

    def localisation(self) -> dict[str, Any]:
        s = self.loc_status
        return {
            "state": self.loc_state,
            "quality": s.get("quality"),
            "score": s.get("last_score"),
            "last_refusal": s.get("last_refusal"),
            "adopted": s.get("adopted", 0),
            "updates": s.get("updates", 0),
            "last_correction": dict(self.last_correction),
        }

    # ----------------------------------------------------------------- the control tick

    def _crop(self, t: float) -> None:
        if self.crop is None or self.ticks % self.p.crop_every == 0:
            x, y, _ = self.est
            self.crop = nav_rs.crop_costmap(self.plan_grid(), x, y, self.p.crop_cells, self.cost_params)
            self.crop_seq += 1
            self.crop_t = t

    def _serve(self, t: float) -> None:
        req = self.nav.plan_request(t)
        if req is None:
            return
        grid = self.plan_grid()
        if req.get("clear_around_m"):
            # The keep-outs go in after the clearing: a zone is not a speck, no clearing lifts it.
            grid = self.walled(nav_rs.clear_around(self.map(), self.est[0], self.est[1], req["clear_around_m"]))
        try:
            path = self._plan(grid, self.est, req["goal"])
            self.nav.plan_result(
                req["seq"], path, self.est, t, self.crop, self.crop_seq, unknown_m=nav_rs.unknown_m(self.map(), path)
            )
        except nav_rs.PlanError as e:
            self.nav.plan_result(req["seq"], None, self.est, t, self.crop, self.crop_seq, error=e)

    def _plan(self, grid, start, goal):
        if self.p.controller == "rpp":
            return nav_rs.plan(grid, tuple(start), tuple(goal), plan=self.plan_params, follow=self.follow_params,
                               v_max=self.p.limits["v_max"], cost=self.cost_params)
        # On a LogitGrid `nav_rs.plan` always takes the turning planner, which charges and checks
        # the in-place turns an RPP follower makes (`Turns::rpp`). MPPI turns on arcs: the long
        # Go2-W outline was refused (`turn_blocked`) wherever it could not spin, though MPPI could
        # drive on. On a CostGrid (keep-outs are painted in already, no zones) `turning=False`
        # is plain A*.
        key = id(grid)
        if self._cost_cache is None or self._cost_cache[0] != key:
            self._cost_cache = (key, grid, nav_rs.costmap(grid, self.cost_params))
        cost = self._cost_cache[2]

        def plain(frm):
            return nav_rs.plan(cost, tuple(frm), tuple(goal), plan=self.plan_params, follow=self.follow_params,
                               v_max=self.p.limits["v_max"], turning=False)

        path = plain(start)
        if self.crop is None or self.opening_refusal(path) is None:
            return path
        # The path opens with a turn in place the guard would hold (see `opening_refusal`). Lead
        # it in straight off the nose first: the carrot then sits dead ahead, MPPI keeps the step
        # and bends onto the rest on arcs. Taken only if the lead-in is clear and its opening is
        # not held; else the plain path stands and `refusal` says why.
        x, y, yaw = start
        for d in LEAD_IN_M:
            lead = (x + d * math.cos(yaw), y + d * math.sin(yaw), yaw)
            try:
                rest = np.asarray(plain(lead))
            except nav_rs.PlanError:
                continue
            if abs(wrap(_heading_along(rest, float(self.follow_params["lookahead_min_m"])) - yaw)) > LEAD_IN_BEND_RAD:
                continue  # a sharp bend after the lead-in would only take the nose deeper in
            cand = np.vstack([[x, y], rest])
            if nav_rs.first_blocked(cand, cost, self.p.footprint) is None and self.opening_refusal(cand) is None:
                return cand
        return path

    def _guard(self, cmd, turn_to):
        age_ms = int(round((self.now - self.crop_t) * 1000.0))
        return nav_rs.guard(
            tuple(cmd),
            self.est,
            self.crop,
            self.guard_params,
            self.p.limits,
            age_ms=age_ms,
            turn_to=turn_to,
            keepouts=self.keepouts or None,
            speed_zones=self.speed if len(self.speed) else None,
        )

    def tick(self, odom: Sequence[float], t: float, scan=None, scan_points: Optional[np.ndarray] = None,
             sensor_offset: Sequence[float] = (0.0, 0.0, 0.0)) -> TickOut:
        """One control tick at sim time `t` with the dead-reckoned `odom` pose. With a scan:
        localise, then map from the estimate only if this scan's match confirmed it (see
        `mapping_allowed`)."""
        self.now = t
        self.odom = tuple(odom)
        state_before = self.nav.state
        # A blocked navigator issues a fresh report (seq + 1) when a `wait` runs out, still
        # blocked: that is raised as well, not only the change into `blocked`.
        seq_before = self._report_seq()
        rev0 = self.tick_rev
        if scan is not None:
            self.localise(scan_points if scan_points is not None else scan.points(), odom, t)
            self.est = self.estimate(odom)
            if self.mapping_allowed():
                self.integrate_scan(compose(self.est, sensor_offset), scan)
        else:
            self.est = self.estimate(odom)
        # A lost localiser holds the goal until it recovers: each tick, so a goal sent while lost
        # is held as well and never driven on the lost estimate.
        if self.loc_state == "lost":
            if self.nav.state in ("planning", "following"):
                self.nav.pause()
                self.held_for_loc = True
        elif self.held_for_loc:
            self.nav.resume(t)
            self.held_for_loc = False
        self._crop(t)
        self._serve(t)
        if self.straight is not None and self.nav.state not in ("planning", "following"):
            asked, turn_to, fell_back = self._straight_cmd(), None, False
        elif self.turn_target is not None and self.nav.state not in ("planning", "following"):
            asked, turn_to, fell_back = self._turn_cmd(), self.turn_target, False
        else:
            step = self.nav.tick(self.est, t, self.crop, crop_seq=self.crop_seq)
            asked, turn_to, fell_back = tuple(step.cmd), step.turn_to, bool(step.fell_back)
        g = self._guard(asked, turn_to)
        self.nav.judged(g.verdict, g.reason, t)
        mission = self._mission_tick(t)
        self.ticks += 1
        rev = self.tick_rev = self.nav.path_revision
        cap = self.speed.limit_at(self.est[0], self.est[1]) if len(self.speed) else None
        state = self.nav.state
        return TickOut(
            t=t,
            est=self.est,
            asked=asked,
            cmd=tuple(g.cmd),
            verdict=g.verdict,
            reason=g.reason,
            speed_cap=cap,
            state=state,
            abort=self.nav.abort_reason,
            owner="straight" if self.straight is not None else "turn" if self.turn_target is not None else "nav",
            replanned=rev > rev0 and rev > self.goal_rev0 + 1,
            fell_back=fell_back,
            scan=scan is not None,
            loc=self.localisation(),
            blocked_raised=state == "blocked" and (state_before != "blocked" or self._report_seq() != seq_before),
            mission=mission,
        )

    # ----------------------------------------------------------------- turn in place

    def _turn_cmd(self) -> tuple[float, float]:
        err = wrap(self.turn_target - self.est[2])
        w_max = self.p.limits["w_max"]
        w = max(-w_max, min(w_max, self.p.turn_gain * err))
        if abs(w) < 0.15 and abs(err) > self.p.turn_tol_rad:
            w = math.copysign(0.15, err)
        return (0.0, w)

    def start_turn(self, yaw: float) -> None:
        """Turn in place to `yaw` on the following ticks: a pure turn twist, guarded every tick
        with the heading it stops at. Only with no goal held."""
        if self.nav.holds_goal:
            raise ValueError("a goal is held: cancel it before turning in place")
        self.turn_target = wrap(float(yaw))

    def turn_done(self) -> bool:
        return self.turn_target is None or abs(wrap(self.turn_target - self.est[2])) <= self.p.turn_tol_rad

    def stop_turn(self) -> None:
        self.turn_target = None

    # ----------------------------------------------------------------- straight move

    def _straight_left(self) -> float:
        x0, y0, yaw0, dist = self.straight
        along = (self.est[0] - x0) * math.cos(yaw0) + (self.est[1] - y0) * math.sin(yaw0)
        return abs(dist) - math.copysign(1.0, dist) * along

    def _straight_cmd(self) -> tuple[float, float]:
        left = self._straight_left()
        if left <= STRAIGHT_TOL_M:
            return (0.0, 0.0)
        v = min(STRAIGHT_V, max(0.05, 1.5 * left))
        yaw0, dist = self.straight[2], self.straight[3]
        w = max(-0.3, min(0.3, 1.5 * wrap(yaw0 - self.est[2])))
        return (math.copysign(v, dist), w)

    def start_straight(self, dist_m: float) -> None:
        """Drive `dist_m` along the current heading (negative: backwards) on the following ticks,
        held on the heading, guarded every tick. Only with no goal held. The way out of a spot
        where the long base cannot turn in place (see `opening_refusal`)."""
        if self.nav.holds_goal:
            raise ValueError("a goal is held: cancel it before a straight move")
        self.turn_target = None
        self.straight = (self.est[0], self.est[1], self.est[2], float(dist_m))

    def straight_done(self) -> bool:
        return self.straight is None or self._straight_left() <= STRAIGHT_TOL_M

    def straight_moved(self) -> float:
        if self.straight is None:
            return 0.0
        return abs(self.straight[3]) - self._straight_left()

    def stop_straight(self) -> None:
        self.straight = None

    # ----------------------------------------------------------------- turning room

    def can_spin_at(self, pose: Sequence[float]) -> bool:
        """Whether the footprint can turn in place at `pose` on the map as it is: the guard's own
        turn check (`turn_blocked`) on a crop round that pose."""
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        crop = nav_rs.crop_costmap(self.plan_grid(), x, y, SPIN_CROP_CELLS, self.cost_params)
        g = nav_rs.guard((0.0, 0.5), (x, y, yaw), crop, self.guard_params, self.p.limits, age_ms=0,
                         keepouts=self.keepouts or None)
        return not (g.verdict == "stopped" and g.reason == "turn_blocked")

    def turnable_near(self, x: float, y: float, yaw: float, reach: float = 0.6) -> Optional[tuple[float, float]]:
        """The nearest point within `reach` of (x, y), observed free with the clearance, where the
        base can turn in place; None if there is none."""
        if self.can_spin_at((x, y, yaw)):
            return (x, y)
        grid = self.plan_grid()
        for r in np.arange(0.1, reach + 1e-9, 0.1):
            for a in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
                px, py = x + r * math.cos(a), y + r * math.sin(a)
                if nav_rs.known_free(grid, px, py, self.clearance) and self.can_spin_at((px, py, yaw)):
                    return (float(px), float(py))
        return None

    def opening_refusal(self, path) -> Optional[dict[str, Any]]:
        """A refusal if `path` opens with a turn in place the guard would hold, else None.

        MPPI hands a path's opening turn to RPP (`MppiFollower`, `would_align`) on the word that
        the turning planner checked it. `_plan` plans with `turning=False`, so nobody did: from a
        spot where the long base cannot spin, RPP asked the same turn every tick, the guard held
        it (`turn_blocked`) and MPPI, which could back out, never got a step (Go2-W live takes:
        pinned beside a box for 60 s and more, in 4 of 4). Refused here, the agent reads why and
        drives out straight first (`move_straight`). The crate now keeps such an opening with MPPI,
        which arcs out by itself; the refusal stays, so the agent still hears why and chooses."""
        if self.p.controller != "mppi":
            return None
        pts = np.asarray(path, dtype=float).reshape(-1, 2)
        if len(pts) < 2:
            return None
        # RPP's carrot from rest: lookahead_min along the path, which starts at the estimate.
        err = wrap(_heading_along(pts, float(self.follow_params["lookahead_min_m"])) - self.est[2])
        aligned = float(self.follow_params["aligned_rad"])
        if abs(err) <= aligned:
            return None
        to = wrap(self.est[2] + err - math.copysign(aligned, err))
        w = math.copysign(float(self.follow_params["w_min_rot"]), err)
        g = nav_rs.guard((0.0, w), self.est, self.crop, self.guard_params, self.p.limits, age_ms=0, turn_to=to,
                         keepouts=self.keepouts or None)
        if not (g.verdict == "stopped" and g.reason == "turn_blocked"):
            return None
        return {
            "reason": "turn_blocked",
            "why": (f"that path starts with a {abs(math.degrees(err)):.0f} deg turn in place, and the base has "
                    "no room to turn here: move_straight first (0.3 to 0.6 m back, or forward if clear), or "
                    "pick a goal straight ahead"),
            "nearest_free": None,
            "detail": {"turn_deg": round(math.degrees(err), 1)},
        }

    # ----------------------------------------------------------------- goals

    def refusal(self, goal: Sequence[float]) -> Optional[dict[str, Any]]:
        """`None` if `goal` would be taken, else the typed refusal as a dict."""
        grid = self.plan_grid()
        try:
            nav_rs.check_goal(
                tuple(goal),
                self.est,
                grid,
                footprint=self.p.footprint,
                params=self.goal_params,
                keepouts=self.keepouts or None,
            )
        except nav_rs.GoalRefusal as e:
            return {
                "reason": e.reason,
                "why": str(e),
                "nearest_free": _r3pair(e.nearest_free),
                "detail": _jsonable(e.detail),
            }
        try:
            path = self._plan(grid, self.est, goal)
        except nav_rs.PlanError as e:
            near = None
            if not nav_rs.known_free(grid, goal[0], goal[1], self.clearance):
                near = nav_rs.nearest_free(grid, goal[0], goal[1], self.clearance, self.goal_params["hint_reach_m"])
            return {
                "reason": "plan",
                "why": f"the planner refused: {e}",
                "nearest_free": _r3pair(near),
                "detail": {"name": str(e), "code": int(e.code), "from_start": bool(e.from_start)},
            }
        opening = self.opening_refusal(path)
        if opening is not None:
            return opening
        # A goal where the long base cannot turn in place is a trap: it gets there, and every
        # next goal opens with a turn the guard holds (Go2-W live takes ended pinned in such a
        # pocket, front and back clear by 0.3 m). Refused with the nearest spot that has room.
        if self.p.controller == "mppi" and not self.can_spin_at(goal):
            near = self.turnable_near(goal[0], goal[1], goal[2], reach=TURN_ROOM_REACH_M)
            return {
                "reason": "no_turn_room",
                "why": "the base would have no room to turn in place there"
                       + ("" if near is None else f"; nearest spot with room ({near[0]:.2f}, {near[1]:.2f})"),
                "nearest_free": _r3pair(near),
                "detail": {},
            }
        return None

    def plan_path(self, goal: Sequence[float]) -> np.ndarray:
        """A path from the estimate; `Refused` with the planner's reason if there is none."""
        try:
            return np.asarray(self._plan(self.plan_grid(), self.est, goal))
        except nav_rs.PlanError as e:
            raise Refused(self.plan_error(e)) from None

    def plan_error(self, e: BaseException) -> Optional[dict[str, Any]]:
        if nav_rs is not None and isinstance(e, nav_rs.PlanError):
            return {"reason": "plan", "why": f"the planner refused: {e}", "nearest_free": None,
                    "detail": {"name": str(e), "code": int(e.code), "from_start": bool(e.from_start)}}
        return None

    def send_goal(self, goal: Sequence[float], t: float) -> None:
        self.stop_turn()
        self.stop_straight()
        self.nav.set_goal(tuple(goal), t)
        self.goal_rev0 = self.nav.path_revision
        self._crop(t)
        self._serve(t)

    def cancel(self) -> None:
        self.nav.cancel()

    def report(self) -> Optional[dict[str, Any]]:
        return self.nav.report

    def _report_seq(self) -> Optional[int]:
        r = self.nav.report if self.nav.state == "blocked" else None
        return None if r is None else int(r["seq"])

    def resolve(self, seq: int, choice: str, t: float) -> None:
        self.nav.resolve(int(seq), choice, t)

    def status(self) -> dict[str, Any]:
        path = np.asarray(self.nav.path)
        return {
            "state": self.nav.state,
            "abort_reason": self.nav.abort_reason,
            "blocked": self.nav.state == "blocked",
            # A paused goal is held too (it resumes): a refusal must cancel it and a manual move
            # must wait for it.
            "holds_goal": self.nav.holds_goal,
            "cause": self.nav.cause,
            "goal": self.nav.goal,
            "path": path,
            "path_left_m": path_left(self.est, path),
        }

    def path_revision(self) -> int:
        return int(self.nav.path_revision)

    def first_blocked(self, path: np.ndarray) -> Optional[tuple[float, float]]:
        cost = nav_rs.costmap(self.plan_grid(), self.cost_params)
        return nav_rs.first_blocked(path, cost, self.p.footprint)

    def unknown_m(self, path: np.ndarray) -> float:
        return float(nav_rs.unknown_m(self.map(), path))

    def frontiers(self, min_cells: int) -> list[dict[str, Any]]:
        out = []
        # Each goal moves to the nearest floor where the base can turn in place (up to 0.6 m): only
        # 8.5 of the 31 m2 of the default room let the Go2-W spin, and a frontier goal in a tight
        # gap was where the live takes wedged. `turnable` says whether one was found. Read on the
        # map with the keep-outs painted in, as every goal check is: no frontier inside a zone.
        for f in nav_rs.frontiers(self.plan_grid(), self.est, clearance=self.clearance, min_cells=min_cells):
            goal = tuple(f.goal)
            spot = self.turnable_near(goal[0], goal[1], goal[2])
            if spot is not None:
                goal = (spot[0], spot[1], goal[2])
            out.append({"x": f.x, "y": f.y, "cells": f.cells, "goal": goal, "turnable": spot is not None,
                        "distance_m": f.distance_m, "nearest": tuple(f.nearest)})
        return out

    def nearest_free(self, x: float, y: float, reach: float) -> Optional[tuple[float, float]]:
        return nav_rs.nearest_free(self.plan_grid(), x, y, self.clearance, reach)

    # ----------------------------------------------------------------- places

    def place_set(self, name: str, pose: Sequence[float]) -> dict[str, Any]:
        replaced = self.places.find(name) is not None
        self.places.set(name, tuple(pose))
        p = dict(self.places.find(name))
        p["replaced"] = replaced
        return p

    def place_pose(self, name: str) -> tuple[float, float, float]:
        return self.places.pose(name)

    def place_list(self) -> list[dict[str, Any]]:
        return [dict(p) for p in self.places.as_list()]

    def place_remove(self, name: str) -> bool:
        return bool(self.places.remove(name))

    # ----------------------------------------------------------------- mission

    def mission_start(self, legs: list[dict[str, Any]], t: float, params: Optional[dict[str, Any]] = None):
        """`legs`: `{"label", "goal": (x, y, theta), "dwell_s"}`. Starts the first leg."""
        self.stop_turn()
        m = nav_rs.Mission(legs, {**self.mission_params, **(params or {})})
        self.mission = m
        self._apply(m.start(t), t)
        return m

    def _apply(self, cmd, t: float) -> None:
        what, pose = cmd
        if what == "goto":
            self.send_goal(pose, t)
        elif what == "cancel":
            self.nav.cancel()

    def mission_running(self) -> bool:
        return self.mission is not None and self.mission.phase["phase"] in ("driving", "dwelling")

    def _mission_tick(self, t: float) -> Optional[dict[str, Any]]:
        if self.mission is None:
            return None
        if self.mission_running():
            self._apply(self.mission.tick(self.nav, t), t)
        return dict(self.mission.phase)

    def mission_cancel(self) -> None:
        if self.mission is not None:
            self._apply(self.mission.cancel(), self.now)

    def mission_status(self) -> dict[str, Any]:
        if self.mission is None:
            return {"phase": "none", "leg": None, "records": []}
        return {**dict(self.mission.phase), "records": [dict(r) for r in self.mission.records]}

    # ----------------------------------------------------------------- zones

    def set_speed_zones(self, zones: list[dict[str, Any]]) -> int:
        rev = self.speed.revision + 1
        self.speed = nav_rs.SpeedZones([(z["polygon"], z["v_max"]) for z in zones], revision=rev)
        self.speed_list = [dict(z) for z in zones]
        self.zone_rev += 1
        return rev

    def set_keepouts(self, circles: list[tuple[float, float, float]]) -> None:
        self.keepouts = [tuple(map(float, c)) for c in circles]
        self.zone_rev += 1


def paint_discs(data: np.ndarray, res: float, origin: Sequence[float], discs, value: int) -> None:
    """Set the cells whose centre lies within each `(x, y, r)` disc to `value`, in place."""
    h, w = data.shape
    xs = origin[0] + (np.arange(w) + 0.5) * res
    ys = origin[1] + (np.arange(h) + 0.5) * res
    for x, y, r in discs:
        mask = (xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2 <= r * r
        data[mask] = value


def path_left(pose: Sequence[float], path: np.ndarray) -> float:
    """Metres of `path` still ahead of `pose` (from its projection on the nearest segment)."""
    path = np.asarray(path, dtype=float).reshape(-1, 2)
    if len(path) < 2:
        return 0.0
    p = np.array(pose[:2])
    a, b = path[:-1], path[1:]
    d = b - a
    l2 = np.maximum((d * d).sum(1), 1e-12)
    tt = np.clip(((p - a) * d).sum(1) / l2, 0.0, 1.0)
    q = a + tt[:, None] * d
    i = int(np.argmin(np.hypot(*(p - q).T)))
    rest = np.hypot(*np.diff(path[i + 1 :], axis=0).T).sum() if len(path) > i + 2 else 0.0
    return float(np.hypot(*(b[i] - q[i])) + rest)


def _r3pair(p):
    return None if p is None else [round(float(p[0]), 3), round(float(p[1]), 3)]


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, float):
        return round(v, 3)
    return v


def _heading_along(pts, dist: float) -> float:
    """The bearing from the first point of `pts` to the point `dist` metres along it."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    acc = 0.0
    for i in range(len(pts) - 1):
        L = float(np.hypot(*(pts[i + 1] - pts[i])))
        if acc + L >= dist and L > 0:
            p = pts[i] + (dist - acc) / L * (pts[i + 1] - pts[i])
            return math.atan2(p[1] - pts[0][1], p[0] - pts[0][0])
        acc += L
    return math.atan2(pts[-1][1] - pts[0][1], pts[-1][0] - pts[0][0])
