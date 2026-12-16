"""The session: physics, sensing and the nav tick on one sim clock.

A `Session` owns a `Physics` (MuJoCo on the GPU host, `fakes.FakePhysics` in tests), the encoders
and the slip model, the range scan, the `NavLink` (or `fakes.FakeNav`), the event engine and the
log. Sim time advances only in `Session.tick()`; the tools call `run()` for `step_sim` and the two
camera tools that move something. So a run is a pure function of the seed and the tool calls.

One nav tick (20 Hz; physics substeps in between):

    1 physics   substeps of the robot's low-level law, holding the last admitted twist (ramped
                up at the base's limits, followed down at once; asserted to lie between 0 and
                the guard's output, so the wheels never get more than the guard gave)
    2 sense     encoder ticks (+ slip) -> dead-reckoned odometry; every 2nd tick a range scan
    3 localise  inside NavLink.tick: the scan matched against the live map, the estimate
    4 map       inside NavLink.tick: the scan integrated from the estimate unless lost
    5-7         crop, plan request, navigator proposal, one guard pass, the verdict told back
    8 act       the guard's twist becomes the low-level target
    9 events    state-keyed triggers
   10 log       one tick record, map/path/zones records when their revision changed
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Sequence

import numpy as np

from . import sensors
from .robots.base import RobotSpec
from .robots.lowlevel import Ramp, within


class Physics(Protocol):
    """What the session needs from a simulator. Poses are `(x, y, yaw)` in the world frame."""

    dt_phys: float

    def advance(self, substeps: int, cmd: tuple[float, float]) -> None: ...

    def true_pose(self) -> tuple[float, float, float]: ...

    def wheel_angles(self) -> tuple[float, float]: ...

    def gyro_z(self) -> float: ...

    def scan(self, angles: np.ndarray, max_range: float) -> np.ndarray: ...

    def qpos(self) -> list[float]: ...

    def contact_obstacle(self) -> bool: ...

    def health(self) -> Optional[str]: ...

    def drop_prop(self, kind: str, x: float, y: float, yaw: float, length: Optional[float] = None) -> None: ...

    def lift_prop(self, kind: str) -> None: ...

    def look(self, pan: float, tilt: Optional[float]) -> tuple[float, float]: ...

    def look_state(self) -> tuple[float, float]: ...


@dataclass
class SessionConfig:
    dt_nav: float = 0.05
    scan_every: int = 2
    beams: int = 240
    max_range: float = 6.0
    scan_sigma: float = 0.01
    scan_dropout: float = 0.01
    gyro_sigma: float = 0.002
    bootstrap_s: float = 1.0
    max_sim_s: float = 420.0
    slip_duration_s: float = 2.0


@dataclass
class RunResult:
    ran_s: float = 0.0
    guard_stops: int = 0
    last_stop: Optional[str] = None
    guard_slowed: int = 0
    limited_ticks: int = 0
    replans: int = 0
    contacts: int = 0
    stopped_because: Optional[str] = None


class HealthAbort(RuntimeError):
    """The take failed: the base fell, a NaN appeared, or an invariant broke."""


class Session:
    """See the module docstring."""

    def __init__(self, physics: Physics, nav: Any, spec: RobotSpec, cfg: Optional[SessionConfig] = None,
                 seed: int = 7, log: Any = None, events: Any = None, odometry: Any = None):
        # A fresh config per session: a shared default would carry one session's edits into the next.
        cfg = SessionConfig() if cfg is None else cfg
        self.phys = physics
        self.nav = nav
        self.spec = spec
        self.cfg = cfg
        self.seed = seed
        self.log = log
        self.events = events
        self.t = 0.0
        self.i = 0
        self.substeps = max(1, int(round(cfg.dt_nav / physics.dt_phys)))
        self.ramp = Ramp(spec.limits["v_max"], spec.limits["w_max"], spec.limits["a_lin"], spec.limits["a_ang"])
        self.admitted = (0.0, 0.0)
        self.sent = (0.0, 0.0)  # what the wheels got on the last tick
        self.encoders = sensors.Encoders(spec.ticks_per_rev)
        self.gyro = sensors.GyroYaw(seed=seed + 11, sigma=cfg.gyro_sigma)
        self.dist_odom = sensors.DistanceYawOdometry()
        self.noise = sensors.ScanNoise(seed=seed + 23, sigma=cfg.scan_sigma, dropout=cfg.scan_dropout,
                                       max_range=cfg.max_range)
        self.angle_min, self.angle_step, self.angles = sensors.beam_angles(cfg.beams)
        # wheel odometry: the nav_rs integrator through the link (diff drive), or distance + gyro
        self.odometry = odometry
        self.odom = (0.0, 0.0, 0.0)
        self.odom_only = tuple(nav.start)
        self.last: Any = None
        self.counters = {"verdicts": {}, "contacts": 0, "replans": 0, "refusals": 0, "corrections": 0,
                         "ticks": 0}
        self.last_logged = {"path": -1, "zones": -1, "places": None}
        self.event_seen = False  # set by the events when the stack's map shows an injected prop
        self.hooks: list[Callable[["Session", Any], None]] = []
        self.ended = False
        self.last_loc_state: Optional[str] = None

    # ----------------------------------------------------------------- one tick

    def _sense(self) -> tuple[tuple[float, float, float], Optional[np.ndarray]]:
        wl, wr = self.phys.wheel_angles()
        tl, tr = self.encoders.update(wl, wr, self.t)
        gz = self.phys.gyro_z()
        if self.spec.odometry == "distance_gyro":
            yaw = self.gyro.update(gz, self.cfg.dt_nav)
            dist = 2.0 * math.pi * self.spec.wheel_radius * (tl + tr) / 2.0 / self.spec.ticks_per_rev
            odom = self.dist_odom.update(dist, yaw)
        else:
            odom = self.odometry(self.t, (tl, tr))
        ranges = None
        if self.i % self.cfg.scan_every == 0:
            ranges = self.noise.apply(self.phys.scan(self.angles, self.cfg.max_range))
        return odom, ranges

    def tick(self) -> Any:
        if self.ended:
            raise HealthAbort("the session has ended")
        cmd = self.ramp.step(self.admitted, self.cfg.dt_nav)
        guard = tuple(self.last.cmd) if self.last is not None else (0.0, 0.0)
        if not (within(cmd[0], guard[0]) and within(cmd[1], guard[1])):
            why = f"the wheels would get {cmd}, the guard gave {guard}"
            self.event("health_abort", {"why": why})
            self.ended = True
            raise HealthAbort(why)
        self.sent = cmd
        self.phys.advance(self.substeps, cmd)
        self.t = round(self.t + self.cfg.dt_nav, 9)
        odom, ranges = self._sense()
        self.odom = odom
        self.odom_only = self.nav.compose_start(odom)
        scan = None
        if ranges is not None:
            scan = self.nav.scan_object(ranges, self.angle_min, self.angle_step, self.cfg.max_range)
        out = self.nav.tick(odom, self.t, scan)
        if out.verdict is None:
            raise HealthAbort("a tick without a verdict")
        self.admitted = tuple(out.cmd)
        self.last = out
        contact = self.phys.contact_obstacle()
        why = self.phys.health()
        qpos = self.phys.qpos()
        if why is None and not all(math.isfinite(v) for v in qpos):
            why = "nan in qpos"
        c = self.counters
        c["ticks"] += 1
        c["verdicts"][out.verdict] = c["verdicts"].get(out.verdict, 0) + 1
        c["contacts"] += int(contact)
        c["replans"] += int(out.replanned)
        if out.loc["last_correction"]["at_s"] == self.t:
            c["corrections"] += 1
        # what the stack itself raised, logged whether or not events are injected
        if out.blocked_raised:
            r = self.nav.report()
            self.event("blocked_raised", {"report": None if r is None else {
                "seq": r["seq"], "cause": r["cause"], "options": [o["choice"] for o in r["options"] if o["feasible"]]}})
        loc_state = out.loc.get("state")
        if loc_state == "lost" and self.last_loc_state != "lost":
            self.event("loc_lost", {})
        self.last_loc_state = loc_state
        if self.events is not None:
            self.events.poll(self, out)
        for h in self.hooks:
            h(self, out)
        self._log_tick(out, qpos, contact)
        self.i += 1
        if why is not None:
            self.event("health_abort", {"why": why})
            self.ended = True
            raise HealthAbort(why)
        return out

    def _log_tick(self, out: Any, qpos: list[float], contact: bool) -> None:
        if self.log is None:
            return
        rev = self.nav.path_revision()
        if rev != self.last_logged["path"]:
            st = self.nav.status()
            self.log.write({"type": "path", "rev": rev, "t": self.t, "pts": np.asarray(st["path"]).tolist(),
                            "goal": list(st["goal"]) if st["goal"] is not None else None})
            self.last_logged["path"] = rev
        if self.log.map_due(self.t, self.nav.map_rev):
            self.write_map()
        self.log.write({
            "type": "tick", "i": self.i, "t": self.t, "qpos": qpos, "true": list(self.phys.true_pose()),
            "est": list(out.est), "odom_only": list(self.odom_only), "asked": list(out.asked),
            "cmd": list(out.cmd), "verdict": out.verdict, "reason": out.reason, "speed_cap": out.speed_cap,
            "state": out.state, "abort": out.abort, "owner": out.owner,
            "loc": {"q": out.loc.get("score"), "state": out.loc.get("state"), "ok": out.loc.get("state") == "ok",
                    "corr": [out.loc["last_correction"]["dx"], out.loc["last_correction"]["dy"],
                             out.loc["last_correction"]["dyaw_deg"]]},
            "scan": out.scan, "path_rev": rev, "map_rev": self.nav.map_rev, "zone_rev": self.nav.zone_rev,
            "replanned": out.replanned, "contact_obstacle": contact, "fell_back": out.fell_back,
            "look": list(self.phys.look_state()),
        })

    def write_map(self, force: bool = False) -> None:
        if self.log is None or not self.log.map_due(self.t, self.nav.map_rev, force=force):
            return
        g = self.nav.map()
        self.log.write_map(self.t, self.nav.map_rev, np.asarray(g.data), g.res, g.origin)

    def write_zones(self) -> None:
        if self.log is not None:
            self.log.write({"type": "zones", "rev": self.nav.zone_rev, "t": self.t, "speed": self.nav.speed_list,
                            "keepouts": [{"x": x, "y": y, "r": r} for x, y, r in self.nav.keepouts]})

    def write_places(self) -> None:
        if self.log is not None:
            self.log.write({"type": "places", "t": self.t,
                            "places": {p["name"]: [p["x_m"], p["y_m"], math.radians(p["yaw_deg"])]
                                       for p in self.nav.place_list()}})

    def event(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "refusal":
            self.counters["refusals"] += 1
        if self.log is not None:
            self.log.write({"type": "event", "t": self.t, "kind": kind, "data": data})

    # ----------------------------------------------------------------- running time

    def bootstrap(self) -> None:
        """Mapping at rest at the start pose (the pose is known there), so the first tool call
        already sees a disc of map out to the scan range."""
        for _ in range(int(round(self.cfg.bootstrap_s / self.cfg.dt_nav))):
            self.tick()

    def run(self, seconds: float, until: Optional[Callable[["Session", Any], Optional[str]]] = None) -> RunResult:
        """Tick for up to `seconds` of sim time, or until `until` names a reason to stop."""
        r = RunResult()
        n = int(round(seconds / self.cfg.dt_nav))
        t0 = self.t
        for _ in range(n):
            if self.t >= self.cfg.max_sim_s:
                r.stopped_because = "sim_time_cap"
                break
            out = self.tick()
            if out.verdict == "stopped":
                r.guard_stops += 1
                r.last_stop = out.reason
            elif out.verdict == "slowed":
                r.guard_slowed += 1
            elif out.verdict == "limited":
                r.limited_ticks += 1
            r.replans += int(out.replanned)
            r.contacts += int(self.phys.contact_obstacle())
            why = until(self, out) if until is not None else None
            if why:
                r.stopped_because = why
                break
        r.ran_s = self.t - t0
        return r

    def step_reasons(self, goal_held: bool, mission_held: bool,
                     lost_held: bool = False) -> Callable[["Session", Any], Optional[str]]:
        """The early returns of `step_sim`: the goal or the mission is done, a blocked report is
        raised, localisation becomes lost, an injected prop shows in the stack's own map. The flags
        say what was held when the step began; with `lost_held` (lost already) only a fresh loss
        after a recovery returns, so a lost base still gets the step's time to recover in."""
        def until(s: "Session", out: Any) -> Optional[str]:
            nonlocal lost_held
            if out.blocked_raised:
                return "blocked"
            lost = out.loc.get("state") == "lost"
            if lost and not lost_held:
                return "localization_lost"
            lost_held = lost
            if s.event_seen:
                s.event_seen = False
                return "event_seen"
            if mission_held:
                phase = (out.mission or {}).get("phase")
                return f"mission_{phase}" if phase in ("done", "failed", "canceled") else None
            if goal_held and out.state in ("succeeded", "aborted", "canceled"):
                return f"goal_{out.state}"
            return None

        return until

    def end_record(self) -> None:
        if self.log is not None:
            ms = self.nav.mission_status()
            self.log.write({"type": "end", "t": self.t, "ticks": self.counters["ticks"],
                            "counters": {**self.counters, "mission": ms.get("phase")}})


# ----------------------------------------------------------------------------- MuJoCo (GPU host)


def yaw_of_quat(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class MujocoPhysics:  # pragma: no cover - needs mujoco
    """`Physics` over a MuJoCo model built by a robot adapter. World obstacles and props are geom
    group 1: the range scan sees only them, the offscreen renderer hides them (props are drawn
    by setting the group flag per render call)."""

    def __init__(self, robot: Any, xml_text: str, start: Sequence[float], contact_force_n: float = 1.0):
        import mujoco

        self.mj = mujoco
        self.robot = robot
        self.model = mujoco.MjModel.from_xml_string(xml_text)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.dt_phys = float(m.opt.timestep)
        self.base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, robot.spec.base_body)
        j = m.body_jntadr[self.base_id]
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"body {robot.spec.base_body!r} has no free joint")
        self.free_q = m.jnt_qposadr[j]
        robot.bind(m, self.data)
        x, y, yaw = start
        self.data.qpos[self.free_q : self.free_q + 2] = (x, y)
        self.data.qpos[self.free_q + 3 : self.free_q + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        mujoco.mj_forward(m, self.data)
        robot.settle(m, self.data)
        root = m.body_rootid
        self.robot_geoms = {g for g in range(m.ngeom) if root[m.geom_bodyid[g]] == self.base_id}
        self.world_geoms = {g for g in range(m.ngeom) if m.geom_group[g] == 1}
        self.props = {}
        for name in ("prop_box", "prop_barrier"):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if b >= 0:
                g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name + "_geom")
                self.props[name] = (m.jnt_qposadr[m.body_jntadr[b]], m.jnt_dofadr[m.body_jntadr[b]], g)
        self.parked = {name: self.data.qpos[q : q + 7].copy() for name, (q, _, _) in self.props.items()}
        self.contact_force_n = contact_force_n
        self._force = np.zeros(6)

    def advance(self, substeps: int, cmd: tuple[float, float]) -> None:
        for _ in range(substeps):
            self.robot.low_level(self.model, self.data, cmd, self.dt_phys)
            self.mj.mj_step(self.model, self.data)

    def true_pose(self) -> tuple[float, float, float]:
        p = self.data.xpos[self.base_id]
        return float(p[0]), float(p[1]), yaw_of_quat(self.data.xquat[self.base_id])

    def wheel_angles(self) -> tuple[float, float]:
        return self.robot.wheel_angles(self.model, self.data)

    def gyro_z(self) -> float:
        return self.robot.gyro_z(self.model, self.data)

    def scan(self, angles: np.ndarray, max_range: float) -> np.ndarray:
        x, y, yaw = self.true_pose()
        return sensors.mujoco_scan(self.model, self.data, (x, y, self.robot.spec.scan_height), yaw, angles, max_range)

    def qpos(self) -> list[float]:
        return self.data.qpos.tolist()

    def contact_obstacle(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.robot_geoms and b in self.world_geoms) or (b in self.robot_geoms and a in self.world_geoms):
                self.mj.mj_contactForce(self.model, self.data, i, self._force)
                if abs(self._force[0]) > self.contact_force_n:
                    return True
        return False

    def health(self) -> Optional[str]:
        return self.robot.health(self.model, self.data)

    def drop_prop(self, kind: str, x: float, y: float, yaw: float, length: Optional[float] = None) -> None:
        name = "prop_box" if kind == "box" else "prop_barrier"
        qadr, dadr, g = self.props[name]
        m = self.model
        if kind != "box" and length is not None:
            m.geom_size[g, 0] = length / 2.0
            m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
        h = float(m.geom_size[g, 2])
        # 0.3 m, not the spec's 0.8: from 0.8 m a barrier shorter than its gap bounces off the
        # box edges and lands on its side, 0.25 m tall, under the 0.30 m scan plane.
        self.data.qpos[qadr : qadr + 3] = (x, y, 0.3 + h)
        self.data.qpos[qadr + 3 : qadr + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        self.data.qvel[dadr : dadr + 6] = 0.0
        self.mj.mj_forward(m, self.data)

    def lift_prop(self, kind: str) -> None:
        name = "prop_box" if kind == "box" else "prop_barrier"
        qadr, dadr, _ = self.props[name]
        self.data.qpos[qadr : qadr + 7] = self.parked[name]
        self.data.qvel[dadr : dadr + 6] = 0.0
        self.mj.mj_forward(self.model, self.data)

    def look(self, pan: float, tilt: Optional[float]) -> tuple[float, float]:
        return self.robot.look(pan, tilt)

    def look_state(self) -> tuple[float, float]:
        return float(getattr(self.robot, "pan", 0.0)), float(getattr(self.robot, "tilt", 0.0))

    def gesture(self, kind: str) -> None:
        g = getattr(self.robot, "gesture", None)
        if g is not None:
            g(kind)


# ----------------------------------------------------------------------------- opening a session


def latest_world(scene: str) -> Path:  # pragma: no cover - GPU host
    from . import paths

    cands = sorted(paths.worlds_dir().glob(f"{scene}-*/world.npz"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"no world bundle for scene {scene!r}: run python -m agentic_sim.world --scene {scene}")
    return cands[-1].parent


def assets_used(robot_name: str, scene_asset: str, standin: bool = False) -> list[str]:
    """The asset ids a take loads: the scene's, then the robot model's (none for a stand-in or
    the built-in companion base)."""
    used = [scene_asset]
    if robot_name == "go2w":
        used.append("go2w")
    elif not (standin or robot_name == "companion"):
        used.append("reachy-mini")
    return used


def take_publishable(robot_name: str, used: Sequence[str], assets: dict[str, dict[str, Any]],
                     standin: bool = False) -> bool:
    """Whether media made from the take may be published: every asset it used is marked
    publishable, and it is not the Reachy take on the real model (that model is not)."""
    return all(assets[i].get("publishable") is True for i in used) and not (robot_name == "reachy" and not standin)


def open_session(robot_name: str, scene: str, seed: int, run_dir: Path, standin: bool = False,
                 camera: bool = True, controller: Optional[str] = None) -> tuple[Session, Any]:  # pragma: no cover
    """Build everything for a take: the world, the robot's model, the physics, the stack, the
    events and the log; map at rest at the start; return the session and its camera (or None)."""
    from . import fetch_assets, navlink, paths, robots, world as world_mod
    from .events import EventEngine
    from .log import SCHEMA, LogWriter

    navlink.require()
    scenes = fetch_assets.load_scenes()
    sc = scenes[scene]
    table = fetch_assets.load_assets()
    assets = fetch_assets.by_id(table)
    wdir = latest_world(scene)
    world = world_mod.load(wdir)
    robot = robots.make(robot_name, standin)
    adir = paths.assets_dir()
    world_xml = (wdir / "world.xml").read_text(encoding="utf-8")
    used = assets_used(robot_name, sc["asset"], standin)
    if robot_name == "go2w":
        a = assets["go2w"]
        vdir = adir / "go2w"
        xml = robot.build_xml(world_xml, (vdir / a["model"]).read_text(encoding="utf-8"), vdir,
                              vdir / "assets" / "wheel.stl")
    elif standin or robot_name == "companion":
        xml = robot.build_xml(world_xml)
    else:
        a = assets["reachy-mini"]
        vdir = adir / "reachy-mini"
        model_path = world_mod.find_file(vdir, a["model"])
        xml = robot.build_xml(world_xml, model_path.read_text(encoding="utf-8"), model_path.parent)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "model.xml").write_text(xml, encoding="utf-8")
    phys = MujocoPhysics(robot, xml, world.start)
    spec = robot.spec
    params = navlink.LinkParams(footprint=spec.footprint, limits=spec.limits, controller=controller or spec.controller)
    ext = navlink.Extent(world.spec.origin, world.spec.width, world.spec.height, world.spec.res)
    start = phys.true_pose()
    link = navlink.NavLink(params, ext, start)
    odo = None if spec.odometry == "distance_gyro" else navlink.diff_drive_odometry(spec.wheel_radius, spec.track,
                                                                                    spec.ticks_per_rev)
    log = LogWriter(run_dir / "log.jsonl")
    events = EventEngine(world.labels, world.spec)
    cfg = SessionConfig()
    s = Session(phys, link, spec, cfg, seed=seed, log=log, events=events, odometry=odo)
    publishable = take_publishable(robot_name, used, assets, standin)
    log.write({
        "type": "header", "schema": SCHEMA, "robot": spec.name, "scene": scene, "seed": seed,
        "nav_rs": navlink.version(), "publishable": publishable,
        "params": {"footprint": spec.footprint, "limits": spec.limits, "controller": params.controller,
                   "camera": spec.camera, "chase_back_m": spec.chase_back_m, "chase_up_m": spec.chase_up_m,
                   "cost": link.cost_params, "guard": link.guard_params, "navigator": link.nav_params,
                   "localize": link.loc_params, "goal_check": link.goal_params},
        "assets": [{"id": i, "sha256": assets[i].get("sha256"), "licence": assets[i]["licence"]} for i in used],
        "world": world.summary(), "dt_phys": phys.dt_phys, "dt_nav": cfg.dt_nav, "nq": int(phys.model.nq),
        "qpos0": phys.qpos(), "cameras": {spec.camera: spec.camera_fovy}, "caps": navlink.caps(),
        "map_from_world": [0.0, 0.0, 0.0], "start": list(start),
    })
    (run_dir / "render.json").write_text(json.dumps({
        "world_dir": str(wdir), "splat": str(world_mod.find_file(adir / sc["asset"], sc.get("checkpoint") or sc["splat"])),
        "rasterize_mode": sc.get("rasterize_mode", "antialiased"),
        "credits": [assets[i]["attribution"] for i in used],
    }, indent=1), encoding="utf-8")
    s.write_zones()
    s.bootstrap()
    cam = None
    if camera:
        from . import splat

        sr = splat.SplatRenderer(json.loads((run_dir / "render.json").read_text())["splat"], world.transform,
                                 sc.get("rasterize_mode", "antialiased"))
        cam = splat.live_camera(s, sr)
    return s, cam
