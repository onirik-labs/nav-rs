"""A wheeled quadruped with its legs held in a stance, driven skid-steer.

Legs: `tau = kp (q* - q) - kd qdot + qfrc_bias`, clipped to each motor's range: the bias term is
MuJoCo's own gravity and Coriolis force, so the legs do not sag. Wheels: a speed loop on each
torque motor. Yaw: the wheelbase is longer than the track, so yaw does not follow the
kinematics; the yaw rate is closed on the gyro (`YawRatePI`) and turned into side speeds with an
effective track `chi * track`. Zero command brakes all four wheels.

Distance odometry comes from the wheels, yaw from the gyro (`RobotSpec.odometry = distance_gyro`).
mujoco is imported inside the functions that need it (GPU host).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .. import mjcf
from .base import RobotSpec
from .lowlevel import YawRatePI, leg_pd, skid_wheels, wheel_torque

LEGS = ("FL", "FR", "RL", "RR")
LEFT, RIGHT = ("FL", "RL"), ("FR", "RR")


@dataclass
class Go2wParams:
    stance: tuple[float, float, float] = (0.0, 0.6088, -1.2176)  # hip, thigh, calf (rad)
    # Turning in place scrubs the wheels sideways (wheelbase longer than track); the lateral wheel
    # force bends the legs about the hips. At kp 80 a 1 rad/s spin saturates the hip motors and
    # rolls the base over (1.6 rad); at 250 the roll peaks at 0.04 rad, no motor saturates.
    kp_leg: float = 250.0
    kd_leg: float = 8.0
    kv_wheel: float = 1.5
    wheel_torque: float = 15.0
    track: float = 0.284
    chi: float = 1.5
    kp_w: float = 0.8
    ki_w: float = 2.0
    i_cap: float = 1.0
    wheel_r: float = 0.09  # replaced by the wheel mesh's bounding box at build
    wheel_hw: float = 0.02
    ride_height: float = 0.36
    max_tilt: float = 0.15
    max_height_err: float = 0.05
    v_max: float = 0.6
    w_max: float = 1.0
    a_lin: float = 0.8
    a_ang: float = 2.0
    footprint: tuple[float, float, float, float] = (-0.40, 0.40, -0.23, 0.23)
    scan_height: float = 0.30
    base_body: str = "base_link"
    wheel_friction: Optional[float] = None


def spec_of(p: Go2wParams = Go2wParams()) -> RobotSpec:
    x0, x1, y0, y1 = p.footprint
    return RobotSpec(
        name="go2w",
        footprint={"x_min_m": x0, "x_max_m": x1, "y_min_m": y0, "y_max_m": y1},
        limits={"v_max": p.v_max, "w_max": p.w_max, "a_lin": p.a_lin, "a_ang": p.a_ang},
        wheel_radius=p.wheel_r,
        track=p.chi * p.track,
        odometry="distance_gyro",
        scan_height=p.scan_height,
        camera="front_cam",
        controller="mppi",
        has_pan=False,
        chase_back_m=2.6,
        chase_up_m=1.1,
        slip_scales=(1.5, 1.5),
        base_body=p.base_body,
    )


class Go2w:
    """The robot adapter (see `robots.base.Robot`)."""

    def __init__(self, params: Go2wParams = Go2wParams()):
        self.p = params
        self.spec = spec_of(params)
        self.pi = YawRatePI(params.kp_w, params.ki_w, params.i_cap)
        self.settled_h: Optional[float] = None

    def build_xml(self, world_xml: Optional[str], vendor_xml: str, vendor_dir: Optional[Path] = None,
                  wheel_mesh: Optional[Path] = None) -> str:
        centre = (0.0, 0.0, 0.0)
        if wheel_mesh is not None and Path(wheel_mesh).exists():
            lo, hi = mjcf.stl_bbox(wheel_mesh)
            self.p.wheel_r, self.p.wheel_hw = mjcf.wheel_cylinder(lo, hi, axis=1)
            self.spec.wheel_radius = self.p.wheel_r
            centre = tuple((lo + hi) / 2.0)  # the vendor's wheel sits 5 cm along its axis
        root = mjcf.edit_wheeled_quadruped(vendor_xml, vendor_dir, self.p.wheel_r, self.p.wheel_hw, self.p.base_body,
                                           wheel_centre=centre)
        if world_xml:
            mjcf.add_world(root, world_xml)
        return mjcf.to_text(root)

    def bind(self, model, data) -> None:  # pragma: no cover - GPU host
        import mujoco

        self.mj = mujoco
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        act_of = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
        self.legs = []
        for leg in LEGS:
            for k, part in enumerate(("hip", "thigh", "calf")):
                j = jid(f"{leg}_{part}_joint")
                self.legs.append((model.jnt_qposadr[j], model.jnt_dofadr[j], act_of[j], self.p.stance[k]))
        self.wheels = {}
        for leg in LEGS:
            j = jid(f"{leg}_wheel_joint")
            self.wheels[leg] = (model.jnt_qposadr[j], model.jnt_dofadr[j], act_of[j])
        self.lo = model.actuator_ctrlrange[:, 0].copy()
        self.hi = model.actuator_ctrlrange[:, 1].copy()
        self.gyro_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
        self.base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.p.base_body)
        if self.p.wheel_friction is not None:
            for g in range(model.ngeom):
                if "wheel" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""):
                    model.geom_friction[g, 0] = self.p.wheel_friction

    def settle(self, model, data) -> None:  # pragma: no cover - GPU host
        mujoco = self.mj
        for qadr, _, _, q in self.legs:
            data.qpos[qadr] = q
        data.qpos[2] = self.p.ride_height + self.p.wheel_r + 0.02
        mujoco.mj_forward(model, data)
        for _ in range(int(1.0 / model.opt.timestep)):
            self.low_level(model, data, (0.0, 0.0), model.opt.timestep)
            mujoco.mj_step(model, data)
        self.settled_h = float(data.xpos[self.base_id][2])

    def low_level(self, model, data, cmd, dt) -> None:
        for qadr, dadr, a, q in self.legs:
            data.ctrl[a] = leg_pd(q, data.qpos[qadr], data.qvel[dadr], self.p.kp_leg, self.p.kd_leg,
                                  data.qfrc_bias[dadr], self.lo[a], self.hi[a])
        v, w = cmd
        w_eff = self.pi.step(v, w, self.gyro_z(model, data), dt)
        left, right = skid_wheels(v, w_eff, self.p.chi * self.p.track, self.p.wheel_r)
        for leg, (qadr, dadr, a) in self.wheels.items():
            target = 0.0 if (v == 0.0 and w == 0.0) else (left if leg in LEFT else right)
            data.ctrl[a] = wheel_torque(target, data.qvel[dadr], self.p.kv_wheel, self.p.wheel_torque)

    def wheel_angles(self, model, data) -> tuple[float, float]:
        q = {leg: float(data.qpos[self.wheels[leg][0]]) for leg in LEGS}
        return (q["FL"] + q["RL"]) / 2.0, (q["FR"] + q["RR"]) / 2.0

    def gyro_z(self, model, data) -> float:
        return float(data.sensordata[self.gyro_adr + 2])

    def health(self, model, data) -> Optional[str]:
        w, x, y, z = data.xquat[self.base_id]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        if abs(roll) > self.p.max_tilt or abs(pitch) > self.p.max_tilt:
            return f"the base tilted (roll {roll:.3f}, pitch {pitch:.3f} rad)"
        if self.settled_h is not None and abs(float(data.xpos[self.base_id][2]) - self.settled_h) > self.p.max_height_err:
            return "the base left its ride height"
        return None

    def look(self, pan: float, tilt: Optional[float]) -> tuple[float, float]:
        return 0.0, 0.0

    @staticmethod
    def stance_check(p: Go2wParams = Go2wParams(), thigh_m: float = 0.213, calf_m: float = 0.2264) -> tuple[float, float]:
        """Wheel centre `(ahead, below)` of the hip in the stance, planar leg geometry."""
        _, th, ca = p.stance
        x = -thigh_m * math.sin(th) - calf_m * math.sin(th + ca)
        z = -thigh_m * math.cos(th) - calf_m * math.cos(th + ca)
        return float(x), float(-z)


__all__ = ["Go2w", "Go2wParams", "spec_of"]
