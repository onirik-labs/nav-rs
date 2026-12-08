"""Camera conventions: a MuJoCo camera (looks along -z, +y up) converted to OpenCV world-to-camera
(z forward, y down), the pinhole intrinsics, and the same camera moved into a scaled, rotated
splat frame. Pinned on known points. numpy only."""

import math

import numpy as np
import pytest

from agentic_sim import splat
from agentic_sim.compose import Camera
from agentic_sim.world import Similarity, euler_xyz, rot_z


def mujoco_camera_looking_along_x(height):
    """A MuJoCo camera at (0, 0, height) looking along world +x with world +z up: its x axis is
    world -y (screen right), its y axis world +z (screen up), its z axis world -x (it looks along -z)."""
    xmat = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # columns: cam x, y, z
    return xmat, np.array([0.0, 0.0, height])


def test_intrinsics_from_fovy():
    cam = Camera(640, 480, 90.0, np.eye(3), np.zeros(3))
    assert cam.fy == pytest.approx(240.0)
    K = cam.K
    assert K[0, 0] == K[1, 1] == pytest.approx(240.0)
    assert (K[0, 2], K[1, 2]) == (320.0, 240.0)


def test_mujoco_to_opencv_on_known_points():
    xmat, pos = mujoco_camera_looking_along_x(1.0)
    R, t = splat.mujoco_to_cv(xmat, pos)
    assert np.linalg.det(R) == pytest.approx(1.0)
    cam = Camera(640, 480, 60.0, R, t)
    # straight ahead, 3 m: the image centre, depth 3
    uv, z = cam.project(np.array([[3.0, 0.0, 1.0]]))
    assert uv[0] == pytest.approx([320.0, 240.0]) and z[0] == pytest.approx(3.0)
    # to the left (+y) is left in the picture (smaller u), above (+z) is up (smaller v)
    uv, _ = cam.project(np.array([[3.0, 0.5, 1.0], [3.0, 0.0, 1.5]]))
    assert uv[0, 0] < 320.0 and uv[0, 1] == pytest.approx(240.0)
    assert uv[1, 1] < 240.0 and uv[1, 0] == pytest.approx(320.0)
    # the exact pixel: u = cx - fy * y / x
    assert uv[0, 0] == pytest.approx(320.0 - cam.fy * 0.5 / 3.0)


def test_look_at_agrees_with_the_mujoco_conversion():
    xmat, pos = mujoco_camera_looking_along_x(1.0)
    R1, t1 = splat.mujoco_to_cv(xmat, pos)
    R2, t2 = splat.look_at(pos, pos + np.array([1.0, 0.0, 0.0]))
    assert R1 == pytest.approx(R2, abs=1e-12) and t1 == pytest.approx(t2, abs=1e-12)


def test_camera_in_the_splat_frame_sees_the_same_pixel_and_scaled_depth():
    # p_world = s Rs p_splat + ts
    s, Rs, ts = 0.4313, euler_xyz([0.1, -0.2, 0.7]), np.array([1.0, -2.0, 0.3])
    T = Similarity(s, Rs, ts)
    R, t = splat.look_at([0.5, 0.2, 1.1], [3.0, 1.0, 0.4])
    cam_w = Camera(512, 288, 80.0, R, t)
    Rsp, tsp = splat.into_splat_frame(R, t, s, Rs, ts)
    cam_s = Camera(512, 288, 80.0, Rsp, tsp)
    rng = np.random.default_rng(0)
    p_splat = rng.uniform(-3, 3, (20, 3))
    p_world = T.apply(p_splat)
    uv_w, z_w = cam_w.project(p_world)
    uv_s, z_s = cam_s.project(p_splat)
    assert uv_s == pytest.approx(uv_w, abs=1e-9)
    assert z_s * s == pytest.approx(z_w, abs=1e-9), "rendered depth times s is metric depth"


def test_floor_rays_hit_z_zero():
    R, t = splat.look_at([0.0, 0.0, 1.0], [2.0, 0.0, 0.0])
    cam = Camera(64, 36, 80.0, R, t)
    hit, d = cam.rays_floor()
    down = np.isfinite(d)
    assert down[-1].all() and not down[0].any(), "bottom rows see the floor, the top row the sky"
    assert np.abs(hit[down][:, 2]).max() < 1e-9
    # the depth reported is the optical-axis depth of the hit point
    uv, z = cam.project(hit[down].reshape(-1, 3))
    assert z == pytest.approx(d[down].ravel(), rel=1e-9)


def test_rot_z_turns_x_to_y():
    assert rot_z(math.pi / 2) @ np.array([1.0, 0, 0]) == pytest.approx([0, 1.0, 0], abs=1e-12)
