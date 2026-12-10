"""The two-wheel base on a floor, in MuJoCo: each wheel touches the floor under its hub, and the
base turns as far as its wheels say (the odometry's track). Skipped where mujoco is missing."""

import math

import pytest

from agentic_sim import mjcf
from agentic_sim.occupancy import GridSpec

mujoco = pytest.importorskip("mujoco")

P = mjcf.DiffBaseParams()


def model_and_data():
    m = mjcf.diff_base("companion")
    mjcf.add_world(m, mjcf.world_xml([], GridSpec((-3.0, -3.0), 120, 120, 0.05)))
    model = mujoco.MjModel.from_xml_string(mjcf.to_text(m))
    data = mujoco.MjData(model)
    for _ in range(500):  # settle on the floor
        mujoco.mj_step(model, data)
    return model, data


def yaw(data):
    q = data.body("base").xquat
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def test_each_wheel_touches_the_floor_under_its_hub():
    model, data = model_and_data()
    base = data.body("base")
    rot = base.xmat.reshape(3, 3)
    ys = {}
    for c in data.contact[: data.ncon]:
        names = {model.geom(c.geom1).name, model.geom(c.geom2).name}
        for side in ("left", "right"):
            if f"{side}_wheel_geom" in names:
                ys[side] = (rot.T @ (c.pos - base.xpos))[1]
    assert ys["left"] == pytest.approx(P.half_track, abs=2e-3)
    assert ys["right"] == pytest.approx(-P.half_track, abs=2e-3)


@pytest.mark.parametrize("v, w", [(0.0, 1.0), (0.3, 0.6)])
def test_the_base_turns_as_far_as_its_wheels_say(v, w):
    model, data = model_and_data()
    jl, jr = (model.joint(f"{s}_wheel_joint").qposadr[0] for s in ("left", "right"))
    al, ar = (model.actuator(f"{s}_wheel_vel").id for s in ("left", "right"))
    l0, r0, prev, turned = data.qpos[jl], data.qpos[jr], yaw(data), 0.0
    for _ in range(int(3.0 / model.opt.timestep)):
        data.ctrl[al] = (v - w * P.half_track) / P.wheel_r
        data.ctrl[ar] = (v + w * P.half_track) / P.wheel_r
        mujoco.mj_step(model, data)
        y = yaw(data)
        turned += (y - prev + math.pi) % (2 * math.pi) - math.pi
        prev = y
    said = P.wheel_r * ((data.qpos[jr] - r0) - (data.qpos[jl] - l0)) / (2 * P.half_track)
    # a cylinder touching at its rim edges turned 0.94 (spin) and 0.84 (arc) of this
    assert turned / said > 0.95, turned / said


def test_the_base_stops_turning_with_its_wheels():
    # Spin up to 1.2 rad/s and back to rest at the base's 2.5 rad/s^2: each phase turns the base
    # as far as its wheels say. Without the wheels' armature the stop turned it 4 deg for 16.5.
    model, data = model_and_data()
    jl, jr = (model.joint(f"{s}_wheel_joint").qposadr[0] for s in ("left", "right"))
    al, ar = (model.actuator(f"{s}_wheel_vel").id for s in ("left", "right"))
    dt, w = model.opt.timestep, 0.0
    for target in (1.2, 0.0):
        l0, r0, prev, turned = data.qpos[jl], data.qpos[jr], yaw(data), 0.0
        for _ in range(int(1.5 / dt)):
            w += max(-2.5 * dt, min(2.5 * dt, target - w))
            data.ctrl[al] = -w * P.half_track / P.wheel_r
            data.ctrl[ar] = w * P.half_track / P.wheel_r
            mujoco.mj_step(model, data)
            y = yaw(data)
            turned += (y - prev + math.pi) % (2 * math.pi) - math.pi
            prev = y
        said = P.wheel_r * ((data.qpos[jr] - r0) - (data.qpos[jl] - l0)) / (2 * P.half_track)
        assert abs(math.degrees(turned - said)) < 2.0, (target, math.degrees(turned), math.degrees(said))
