"""Compositing the robot over the splat on synthetic depth pairs: in front, behind, through a hole
in the splat; the feather ring; the contact shadow only on pixels whose splat depth is the
floor's. numpy only."""

import numpy as np
import pytest

from agentic_sim import compose, splat
from agentic_sim.compose import Camera

H, W = 24, 32


def layers(depth_s=2.0, alpha=1.0, depth_m=1.0):
    rgb_s = np.full((H, W, 3), 0.2, dtype=np.float32)
    rgb_m = np.full((H, W, 3), 0.9, dtype=np.float32)
    ds = np.full((H, W), depth_s, dtype=np.float32)
    al = np.full((H, W), alpha, dtype=np.float32)
    dm = np.full((H, W), depth_m, dtype=np.float32)
    mask = np.zeros((H, W), dtype=bool)
    mask[6:18, 8:24] = True
    return rgb_s, ds, al, rgb_m, dm, mask


def test_robot_in_front_shows_behind_hides():
    rgb_s, ds, al, rgb_m, dm, mask = layers(depth_s=2.0, depth_m=1.0)
    out = compose.composite(rgb_s, ds, al, rgb_m, dm, mask)
    assert out[12, 16] == pytest.approx([0.9] * 3), "inside the mask, in front: the robot"
    assert out[0, 0] == pytest.approx([0.2] * 3), "outside the mask: the splat"
    rgb_s, ds, al, rgb_m, dm, mask = layers(depth_s=1.0, depth_m=2.0)
    out = compose.composite(rgb_s, ds, al, rgb_m, dm, mask)
    assert out[12, 16] == pytest.approx([0.2] * 3), "behind furniture: hidden"


def test_a_hole_in_the_splat_lets_the_robot_through():
    rgb_s, ds, al, rgb_m, dm, mask = layers(depth_s=1.0, alpha=0.1, depth_m=2.0)
    f = compose.front_mask(mask, dm, ds, al)
    assert f[12, 16] and not f[0, 0]


def test_depth_tolerance_lets_touching_surfaces_win():
    rgb_s, ds, al, rgb_m, dm, mask = layers(depth_s=1.0, depth_m=1.02)
    assert compose.front_mask(mask, dm, ds, al, eps=0.03)[12, 16]
    assert not compose.front_mask(mask, dm, ds, al, eps=0.01)[12, 16]


def test_feather_is_one_pixel_wide():
    m = np.zeros((10, 10), dtype=bool)
    m[2:8, 2:8] = True
    f = compose.feather(m)
    assert f[5, 5] == 1.0 and f[0, 0] == 0.0
    assert f[2, 5] == 0.5 and f[3, 5] == 1.0
    assert set(np.unique(f)) == {0.0, 0.5, 1.0}


def test_shadow_darkens_floor_pixels_only():
    R, t = splat.look_at([-2.0, 0.0, 1.5], [0.0, 0.0, 0.0])
    cam = Camera(W, H, 60.0, R, t)
    hit, d_floor = cam.rays_floor()
    depth_on_floor = np.where(np.isfinite(d_floor), d_floor, 50.0)
    w = compose.shadow_weight(cam, depth_on_floor, [(0.0, 0.0, 0.3, 0.2, 0.0)])
    assert w.min() < 0.75 and w.min() >= 1.0 - 0.35 - 1e-6, "up to 35 % darker"
    # the darkest pixel looks at the footprint's centre
    iv, iu = np.unravel_index(np.argmin(w), w.shape)
    assert np.hypot(*hit[iv, iu, :2]) < 0.2
    # furniture in front of the floor (splat depth much shorter): no shadow painted on it
    w2 = compose.shadow_weight(cam, depth_on_floor * 0.5, [(0.0, 0.0, 0.3, 0.2, 0.0)])
    assert (w2 == 1.0).all()


def test_ambient_and_u8():
    rgb = np.zeros((4, 4, 3), dtype=np.float32)
    rgb[..., 0] = 0.8
    assert compose.ambient_from(rgb) == pytest.approx((0.8, 0.25, 0.25))
    u8 = compose.to_u8(np.array([[[-0.1, 0.5, 1.2]]]))
    assert u8.dtype == np.uint8 and u8.tolist() == [[[0, 128, 255]]]
