"""A small expressive head (Reachy Mini, or a primitive stand-in) on a modelled diff-drive base.

Every number is a parameter (`DiffBaseParams`, `ReachyParams`) with a generic default. The head's
own geoms never collide; a capsule envelope round it does. `look(pan, tilt)` turns the upper body
(pan) and pitches the head through the six platform actuators, from a table built once per model
by "IK by settling": in a scratch copy, the platform's gains are zeroed, the head welded to a
mocap body at each pitch, the model stepped for a second and the six joint angles read back. If
the table fails its residual check, tilt is disabled and pan still works.

mujoco is imported inside the functions that need it (GPU host).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .. import mjcf
from .base import RobotSpec
from .lowlevel import clamp, diff_wheels


@dataclass
class ReachyParams:
    base: mjcf.DiffBaseParams = field(default_factory=mjcf.DiffBaseParams)
    prefix: str = "rm_"
    standin: bool = False
    pan_limit: float = 2.6
    tilt_limit: float = 0.35
    tilt_step: float = 0.05
    tilt_residual_max: float = 0.02
    head_body: str = "xl_330"
    pan_joint: str = "yaw_body"
    v_max: float = 0.35
    w_max: float = 1.2
    a_lin: float = 0.6
    a_ang: float = 2.5
    footprint_r: float = 0.20


def spec_of(p: ReachyParams = ReachyParams()) -> RobotSpec:
    return RobotSpec(
        name="companion" if p.standin else "reachy",
        footprint={"radius_m": p.footprint_r},
        limits={"v_max": p.v_max, "w_max": p.w_max, "a_lin": p.a_lin, "a_ang": p.a_ang},
        wheel_radius=p.base.wheel_r,
        track=2 * p.base.half_track,
        scan_height=p.base.scan_height,
        camera="eye_camera" if p.standin else p.prefix + "eye_camera",
        controller="rpp",
        has_pan=True,
        chase_back_m=2.2,
        chase_up_m=1.3,
        slip_scales=(1.25, 1.0),
        base_body="base",
    )


class ReachyBase:
    """The robot adapter (see `robots.base.Robot`)."""

    def __init__(self, params: ReachyParams = ReachyParams()):
        self.p = params
        self.spec = spec_of(params)
        self.pan = 0.0
        self.tilt = 0.0
        self.tilt_table: Optional[dict[str, Any]] = None
        self.gesture_until = 0.0
        self.gesture_kind: Optional[str] = None
        self.t = 0.0

    # ------------------------------------------------------------------ model

    def build_xml(self, world_xml: Optional[str], vendor_xml: Optional[str] = None,
                  vendor_dir: Optional[Path] = None) -> str:
        m = mjcf.diff_base(self.spec.name, self.p.base)
        if self.p.standin or vendor_xml is None:
            mjcf.standin_head(m, "top_plate", self.p.base.plate_t)
        else:
            part = mjcf.split_vendor(vendor_xml, self.p.prefix, vendor_dir)
            mjcf.merge_under(m, "top_plate", part)
            # a mocap target and a weld, inactive, for the tilt table
            wb = m.find("worldbody")
            mjcf.sub(wb, "body", name="tilt_target", mocap="true", pos="0 0 -3")
            eq = mjcf._section(m, "equality")
            mjcf.sub(eq, "weld", name="tilt_weld", body1=self.p.prefix + self.p.head_body, body2="tilt_target",
                     active="false")
        if world_xml:
            mjcf.add_world(m, world_xml)
        return mjcf.to_text(m)

    def bind(self, model, data) -> None:  # pragma: no cover - GPU host
        import mujoco

        self.mj = mujoco
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        self.wheel_q = [model.jnt_qposadr[jid(f"{s}_wheel_joint")] for s in ("left", "right")]
        self.wheel_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_wheel_vel") for s in ("left", "right")]
        self.gyro_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
        self.base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        pre = "" if self.p.standin else self.p.prefix
        self.act = {}
        for a in range(model.nu):
            j = model.actuator_trnid[a, 0]
            if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                self.act[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)] = a
        self.pan_act = self.act.get(pre + self.p.pan_joint)
        self.pitch_act = self.act.get("head_pitch") if self.p.standin else None
        self.stewart = sorted(a for n, a in self.act.items() if "stewart" in n)
        self.antennas = [self.act.get(pre + f"{s}_antenna") for s in ("left", "right")]

    def settle(self, model, data) -> None:  # pragma: no cover - GPU host
        mujoco = self.mj
        for _ in range(int(1.0 / model.opt.timestep)):
            self.low_level(model, data, (0.0, 0.0), model.opt.timestep)
            mujoco.mj_step(model, data)
        if not self.p.standin and self.stewart:
            self.tilt_table = build_tilt_table(model, data, self)

    # ------------------------------------------------------------------ control

    def low_level(self, model, data, cmd, dt) -> None:
        wl, wr = diff_wheels(cmd[0], cmd[1], self.p.base.wheel_r, self.p.base.half_track)
        data.ctrl[self.wheel_act[0]] = clamp(wl, -self.p.base.wheel_ctrl, self.p.base.wheel_ctrl)
        data.ctrl[self.wheel_act[1]] = clamp(wr, -self.p.base.wheel_ctrl, self.p.base.wheel_ctrl)
        if self.pan_act is not None:
            data.ctrl[self.pan_act] = self.pan
        if self.pitch_act is not None:
            data.ctrl[self.pitch_act] = self.tilt
        if self.tilt_table is not None and self.tilt_table.get("ok"):
            for a, q in zip(self.stewart, tilt_targets(self.tilt_table, self.tilt)):
                data.ctrl[a] = q
        self.t += dt
        g = _gesture_targets(self.gesture_kind, self.t - (self.gesture_until - 1.0)) if self.t < self.gesture_until else (0.0, 0.0)
        for a, q in zip(self.antennas, g):
            if a is not None:
                data.ctrl[a] = q

    def wheel_angles(self, model, data) -> tuple[float, float]:
        return float(data.qpos[self.wheel_q[0]]), float(data.qpos[self.wheel_q[1]])

    def gyro_z(self, model, data) -> float:
        return float(data.sensordata[self.gyro_adr + 2])

    def health(self, model, data) -> Optional[str]:
        q = data.xquat[self.base_id]
        up = 1 - 2 * (q[1] ** 2 + q[2] ** 2)
        return None if up > math.cos(0.3) else "the base tipped over"

    def look(self, pan: float, tilt: Optional[float]) -> tuple[float, float]:
        self.pan = clamp(pan, -self.p.pan_limit, self.p.pan_limit)
        if tilt is not None and (self.p.standin or (self.tilt_table or {}).get("ok")):
            self.tilt = clamp(tilt, -self.p.tilt_limit, self.p.tilt_limit)
        return self.pan, self.tilt

    def gesture(self, kind: str) -> None:
        self.gesture_kind = kind
        self.gesture_until = self.t + 1.0


def _gesture_targets(kind: Optional[str], s: float) -> tuple[float, float]:
    """Antenna targets `(left, right)` at `s` seconds into a one-second gesture."""
    if kind == "flick":
        a = 0.6 * math.sin(2 * math.pi * 2 * s)
        return a, -a
    if kind == "droop":
        return -0.8, 0.8
    if kind == "twitch":
        return 0.5 * math.sin(2 * math.pi * 4 * s), 0.0
    return 0.0, 0.0


def tilt_targets(table: dict[str, Any], pitch: float) -> list[float]:
    ps = np.asarray(table["pitch"])
    qs = np.asarray(table["q"])
    return [float(np.interp(pitch, ps, qs[:, k])) for k in range(qs.shape[1])]


def build_tilt_table(model, data, robot: ReachyBase, cache_dir: Optional[Path] = None) -> dict[str, Any]:  # pragma: no cover
    """IK by settling (see the module docstring); cached as JSON per model hash."""
    import mujoco

    from .. import paths

    key = hashlib.sha256(model.names.tobytes() + np.asarray(model.body_pos).tobytes()).hexdigest()[:16]
    cache = (cache_dir or paths.assets_dir()) / f"tilt-table-{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    p = robot.p
    head = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, p.prefix + p.head_body)
    weld = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "tilt_weld")
    mocap = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tilt_target")]
    joints = [model.actuator_trnid[a, 0] for a in robot.stewart]
    gains = model.actuator_gainprm[robot.stewart].copy(), model.actuator_biasprm[robot.stewart].copy()
    out = {"pitch": [], "q": [], "residual": []}
    try:
        model.actuator_gainprm[robot.stewart] = 0
        model.actuator_biasprm[robot.stewart] = 0
        for pitch in np.arange(-p.tilt_limit, p.tilt_limit + 1e-9, p.tilt_step):
            d = mujoco.MjData(model)
            d.qpos[:] = data.qpos
            mujoco.mj_forward(model, d)
            pos0, quat0 = d.xpos[head].copy(), d.xquat[head].copy()
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, np.array([0.0, 1.0, 0.0]), pitch)
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, quat0, dq)
            d.mocap_pos[mocap], d.mocap_quat[mocap] = pos0, q
            d.eq_active[weld] = 1
            for _ in range(int(1.0 / model.opt.timestep)):
                mujoco.mj_step(model, d)
            rel = np.zeros(4)
            neg = np.zeros(4)
            mujoco.mju_negQuat(neg, quat0)
            mujoco.mju_mulQuat(rel, neg, d.xquat[head])
            got = 2 * math.atan2(rel[2], rel[0])
            out["pitch"].append(float(pitch))
            out["q"].append([float(d.qpos[model.jnt_qposadr[j]]) for j in joints])
            out["residual"].append(abs(got - pitch))
    finally:
        model.actuator_gainprm[robot.stewart], model.actuator_biasprm[robot.stewart] = gains
    out["ok"] = bool(out["residual"]) and max(out["residual"]) <= p.tilt_residual_max
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out
