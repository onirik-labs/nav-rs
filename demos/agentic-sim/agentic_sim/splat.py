"""Rendering the scene: gsplat for the splat, MuJoCo for the robot and props, `compose` to put them
together. torch, gsplat and mujoco are imported inside the functions that use them (GPU host);
the camera math is numpy and tested anywhere.

Conventions: MuJoCo cameras look along -z with +y up; gsplat wants an OpenCV world-to-camera
(z forward, y down): `R_cv = R_gl diag(1, -1, -1)` on the camera's axes. The splat stays in its
own frame: the camera is moved into it (`p_splat = (R^T (p_world - t)) / s`), and the rendered
depth is multiplied by `s`. No spherical harmonic is ever rotated.
"""

from __future__ import annotations

import threading
from typing import Any, Optional, Sequence

import numpy as np

from .compose import Camera

FLIP = np.diag([1.0, -1.0, -1.0])


def mujoco_to_cv(cam_xmat: np.ndarray, cam_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera `(R, t)` in the OpenCV convention from a MuJoCo camera's world rotation
    (columns = the camera's x, y, z axes in the world) and position."""
    R_wc = np.asarray(cam_xmat, dtype=float).reshape(3, 3) @ FLIP  # camera axes, OpenCV-style
    R = R_wc.T
    t = -R @ np.asarray(cam_pos, dtype=float)
    return R, t


def look_at(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0, 0, 1)) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV world-to-camera `(R, t)` for a camera at `eye` looking at `target`."""
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ eye


def into_splat_frame(R: np.ndarray, t: np.ndarray, s: float, Rs: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same camera expressed against splat coordinates, where `p_world = s Rs p_splat + ts`.
    Depths it renders are in splat units: multiply by `s`."""
    # p_cam = R p_world + t = R (s Rs p + ts) + t = s (R Rs) p + (R ts + t); divide by s
    return R @ Rs, (R @ ts + t) / s


class SplatRenderer:  # pragma: no cover - needs torch + gsplat (GPU host)
    """A gsplat scene loaded once (in a background thread, so the MCP handshake is immediate)."""

    def __init__(self, path: str, transform: Any, rasterize_mode: str = "antialiased", device: str = "cuda"):
        self.path, self.T, self.mode, self.device = path, transform, rasterize_mode, device
        self._ready = threading.Event()
        self._err: Optional[BaseException] = None
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            import torch

            from . import ply

            g = ply.read(self.path)
            dev = self.device
            self.means = torch.as_tensor(g.means, device=dev)
            self.quats = torch.as_tensor(g.quats, device=dev)
            self.scales = torch.as_tensor(g.scales, device=dev)
            self.opac = torch.as_tensor(g.opacity, device=dev)
            if g.sh_degree:
                self.colors = torch.as_tensor(np.concatenate([g.sh0[:, None, :], g.shN], axis=1), device=dev)
                self.sh_degree: Optional[int] = g.sh_degree
            else:
                self.colors = torch.as_tensor(g.rgb(), device=dev)
                self.sh_degree = None
        except BaseException as e:  # surfaced on the first render
            self._err = e
        finally:
            self._ready.set()

    def render(self, cam: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`(rgb 0..1, depth metres, alpha)` for a camera given in world coordinates."""
        self._ready.wait()
        if self._err is not None:
            raise RuntimeError(f"splat failed to load: {self._err}")
        import torch
        from gsplat.rendering import rasterization

        R, t = into_splat_frame(cam.R, cam.t, self.T.s, self.T.R, self.T.t)
        view = np.eye(4)
        view[:3, :3], view[:3, 3] = R, t
        vm = torch.as_tensor(view, dtype=torch.float32, device=self.device)[None]
        K = torch.as_tensor(cam.K, dtype=torch.float32, device=self.device)[None]
        with torch.no_grad():
            out, alpha, _ = rasterization(self.means, self.quats, self.scales, self.opac, self.colors, vm, K,
                                          cam.width, cam.height, sh_degree=self.sh_degree, near_plane=0.01,
                                          render_mode="RGB+ED", rasterize_mode=self.mode)
        o = out[0].float().cpu().numpy()
        return np.clip(o[..., :3], 0, 1), o[..., 3] * self.T.s, alpha[0, ..., 0].float().cpu().numpy()


class MujocoView:  # pragma: no cover - needs mujoco (GPU host)
    """MuJoCo's picture, depth and robot/prop mask from a camera, with the world boxes hidden."""

    def __init__(self, model, width: int, height: int):
        import mujoco

        self.mj = mujoco
        self.model = model
        # The offscreen framebuffer defaults to 640 x 480, under the render's 896 px chase view.
        # Only rendering reads it, so raising it changes no physics.
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
        self.r = mujoco.Renderer(model, height=height, width=width)
        # Depth and segmentation get their own context without multisampling: MSAA averages the
        # flat segment-id colours at geom edges into ids no geom has, and MuJoCo's remap then
        # fails (`IndexError: index 570 is out of bounds for axis 0 with size 563` at some poses).
        samples = int(model.vis.quality.offsamples)
        model.vis.quality.offsamples = 0
        try:
            self.rs = mujoco.Renderer(model, height=height, width=width)
        finally:
            model.vis.quality.offsamples = samples
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 1
        self.opt.geomgroup[3] = 0  # collision-only geoms
        self.props = {g for g in range(model.ngeom)
                      if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("prop_")}
        self.world = {g for g in range(model.ngeom) if model.geom_group[g] == 1} - self.props

    def _scene(self, r, data, camera: Any) -> None:
        r.update_scene(data, camera=camera, scene_option=self.opt)
        # hide the world boxes, keep props
        for i in range(r.scene.ngeom):
            g = r.scene.geoms[i]
            if g.objid in self.world:
                g.rgba[3] = 0.0

    def render(self, data, camera: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._scene(self.r, data, camera)
        rgb = self.r.render().astype(np.float32) / 255.0
        r = self.rs
        self._scene(r, data, camera)
        try:
            r.enable_depth_rendering()
            depth = r.render().copy()
        finally:
            r.disable_depth_rendering()
        try:
            r.enable_segmentation_rendering()
            seg = r.render()
        finally:
            r.disable_segmentation_rendering()
        ids, types = seg[..., 0], seg[..., 1]
        geom = types == int(self.mj.mjtObj.mjOBJ_GEOM)
        mask = geom & (ids >= 0) & ~np.isin(ids, list(self.world)) & (ids != 0)
        return rgb, depth, mask


def free_camera(eye, target, fovy: float, width: int, height: int):  # pragma: no cover - mujoco
    """A MuJoCo free camera at `eye` looking at `target`, and its OpenCV `Camera`."""
    import mujoco

    eye, target = np.asarray(eye, float), np.asarray(target, float)
    d = target - eye
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = target
    cam.distance = float(np.linalg.norm(d))
    cam.azimuth = float(np.degrees(np.arctan2(d[1], d[0])))
    cam.elevation = float(np.degrees(np.arcsin(d[2] / np.linalg.norm(d))))
    R, t = look_at(eye, target)
    return cam, Camera(width, height, fovy, R, t)


def robot_camera(model, data, name: str, width: int, height: int) -> Camera:  # pragma: no cover - mujoco
    import mujoco

    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    R, t = mujoco_to_cv(data.cam_xmat[cid], data.cam_xpos[cid])
    return Camera(width, height, float(model.cam_fovy[cid]), R, t)


def live_camera(session: Any, splat: SplatRenderer, encode_width: int = 512) -> Any:  # pragma: no cover
    """`camera(width, height) -> uint8 picture` from the robot's camera at the session's state:
    what the camera tools return to the agent."""
    from . import compose

    views: dict[tuple[int, int], MujocoView] = {}

    def camera(width: int, height: int) -> np.ndarray:
        phys = session.phys
        name = session.spec.camera
        key = (width, height)
        if key not in views:
            views[key] = MujocoView(phys.model, width, height)
        cam = robot_camera(phys.model, phys.data, name, width, height)
        rgb_s, depth_s, alpha = splat.render(cam)
        rgb_m, depth_m, mask = views[key].render(phys.data, name)
        return compose.to_u8(compose.composite(rgb_s, depth_s, alpha, rgb_m, depth_m, mask))

    return camera


def contact_sheet(splat_path, world: Any, out_png, scene: dict[str, Any], views: int = 8) -> None:  # pragma: no cover
    """Eight views from the start pose round the room, tiled, for a look at the scene."""
    from PIL import Image

    sr = SplatRenderer(str(splat_path), world.transform, scene.get("rasterize_mode", "antialiased"))
    x, y, _ = world.start
    tiles = []
    for k in range(views):
        a = 2 * np.pi * k / views
        R, t = look_at((x, y, 1.0), (x + np.cos(a), y + np.sin(a), 0.8))
        rgb, _, _ = sr.render(Camera(384, 216, 70.0, R, t))
        tiles.append((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    top, bottom = np.concatenate(tiles[: views // 2], 1), np.concatenate(tiles[views // 2 :], 1)
    Image.fromarray(np.concatenate([top, bottom], 0)).save(out_png)
