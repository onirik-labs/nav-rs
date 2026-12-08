"""Compositing the MuJoCo robot over the splat, pure numpy.

    front  = mask & (depth_m < where(alpha > 0.5, depth_s, inf) + eps)
    out    = where(front, rgb_m, rgb_s)
    edges  = a 1-pixel feather on the mask boundary
    shadow = under each footprint ellipse on z = 0, rgb_s darkened by up to `strength` with a
             Gaussian falloff, only where the splat's depth agrees with the floor's

Pictures are float32 in 0..1, `(H, W, 3)`; depths are metres along the optical axis, `(H, W)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def front_mask(mask_m: np.ndarray, depth_m: np.ndarray, depth_s: np.ndarray, alpha_s: np.ndarray,
               eps: float = 0.03) -> np.ndarray:
    """Pixels where the MuJoCo geometry is in front of the splat (or the splat is a hole)."""
    ds = np.where(alpha_s > 0.5, depth_s, np.inf)
    return mask_m & (depth_m < ds + eps)


def feather(front: np.ndarray) -> np.ndarray:
    """A soft weight: 1 inside, 0.5 on the 1-pixel boundary ring, 0 outside."""
    f = front.astype(np.float32)
    pad = np.pad(f, 1, mode="edge")
    neigh = (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]) / 4.0
    edge = (f > 0) & (neigh < 1.0)
    out = f.copy()
    out[edge] = 0.5
    return out


@dataclass
class Camera:
    """Pinhole intrinsics and a world-to-camera transform in the OpenCV convention (x right,
    y down, z forward)."""

    width: int
    height: int
    fovy_deg: float
    R: np.ndarray  # world -> camera rotation
    t: np.ndarray  # world -> camera translation

    @property
    def fy(self) -> float:
        return (self.height / 2.0) / np.tan(np.radians(self.fovy_deg) / 2.0)

    @property
    def K(self) -> np.ndarray:
        f = self.fy
        return np.array([[f, 0, self.width / 2.0], [0, f, self.height / 2.0], [0, 0, 1.0]])

    def project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates `(N, 2)` and depths `(N,)` of world points `(N, 3)`."""
        c = np.asarray(p) @ self.R.T + self.t
        uv = c @ self.K.T
        return uv[:, :2] / uv[:, 2:3], c[:, 2]

    def rays_floor(self) -> tuple[np.ndarray, np.ndarray]:
        """Per pixel, the world point where its ray meets z = 0, and the depth there (inf if the
        ray does not go down)."""
        v, u = np.mgrid[0 : self.height, 0 : self.width]
        pix = np.stack([u + 0.5, v + 0.5, np.ones_like(u, dtype=float)], axis=-1)
        d_cam = pix @ np.linalg.inv(self.K).T
        d_world = d_cam @ self.R  # R^T applied per row
        origin = -self.R.T @ self.t
        dz = d_world[..., 2]
        s = np.where(dz < -1e-9, -origin[2] / np.where(dz == 0, 1, dz), np.inf)
        hit = origin + d_world * s[..., None]
        return hit, s  # depth along z_cam is s since d_cam has z = 1


def shadow_weight(cam: Camera, depth_s: np.ndarray, footprints: Sequence[tuple[float, float, float, float, float]],
                  agree_m: float = 0.05, strength: float = 0.35) -> np.ndarray:
    """A darkening factor per pixel (1 = none) for footprint ellipses `(x, y, a, b, yaw)` on the
    floor, applied only where the splat's depth is the floor's (never on furniture)."""
    hit, d_floor = cam.rays_floor()
    out = np.ones(depth_s.shape, dtype=np.float32)
    on_floor = np.isfinite(d_floor) & (np.abs(depth_s - d_floor) < agree_m)
    for x, y, a, b, yaw in footprints:
        dx, dy = hit[..., 0] - x, hit[..., 1] - y
        c, s = np.cos(yaw), np.sin(yaw)
        u, w = (dx * c + dy * s) / a, (-dx * s + dy * c) / b
        r2 = u * u + w * w
        dark = strength * np.exp(-0.5 * r2 * 2.0)
        out = np.where(on_floor, np.minimum(out, 1.0 - dark), out)
    return out


def composite(rgb_s: np.ndarray, depth_s: np.ndarray, alpha_s: np.ndarray, rgb_m: np.ndarray, depth_m: np.ndarray,
              mask_m: np.ndarray, shade: np.ndarray | None = None, eps: float = 0.03) -> np.ndarray:
    """The robot over the splat, feathered, the splat optionally shaded (`shadow_weight`)."""
    base = rgb_s if shade is None else rgb_s * shade[..., None]
    w = feather(front_mask(mask_m, depth_m, depth_s, alpha_s, eps))[..., None]
    return np.clip(w * rgb_m + (1.0 - w) * base, 0.0, 1.0).astype(np.float32)


def ambient_from(rgb_s: np.ndarray, floor: float = 0.25) -> tuple[float, float, float]:
    """An ambient light for MuJoCo from the splat's mean colour, so the robot sits in its tone."""
    m = rgb_s.reshape(-1, 3).mean(axis=0)
    return tuple(float(max(floor, v)) for v in m)


def to_u8(rgb: np.ndarray) -> np.ndarray:
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
