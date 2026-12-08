"""Gaussian splat readers (and writers, for tests): the 3DGS `.ply` layout, `.splat` 32-byte
records, and a gsplat checkpoint `.pt` (torch, imported lazily).

Every reader returns a `Gaussians` with activated values: opacity in 0..1 (the `.ply` and `.pt`
store logits), scales in metres (they store logs), quaternions `(w, x, y, z)`, colours as the DC
spherical-harmonic term (`sh0`, `(N, 3)`) and the rest (`shN`, `(N, K, 3)`, possibly empty). World
building needs only means, opacity and scales.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

SH_C0 = 0.28209479177387814
_PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
              "char": "i1", "int8": "i1", "ushort": "u2", "uint16": "u2", "short": "i2", "int16": "i2",
              "uint": "u4", "uint32": "u4", "int": "i4", "int32": "i4"}


@dataclass
class Gaussians:
    means: np.ndarray
    opacity: np.ndarray
    scales: np.ndarray
    quats: np.ndarray
    sh0: np.ndarray
    shN: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 3), dtype=np.float32))
    sh_degree: Optional[int] = 0

    def __len__(self) -> int:
        return len(self.means)

    def rgb(self) -> np.ndarray:
        """Base colour in 0..1 from the DC term."""
        return np.clip(self.sh0 * SH_C0 + 0.5, 0.0, 1.0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _header(f) -> tuple[int, list[tuple[str, str]], int]:
    if f.readline().strip() != b"ply":
        raise ValueError("not a ply file")
    count, props, fmt_ok, in_vertex = 0, [], False, False
    while True:
        line = f.readline()
        if not line:
            raise ValueError("ply header has no end_header")
        s = line.decode("ascii", "replace").strip()
        if s.startswith("format"):
            if "binary_little_endian" not in s:
                raise ValueError(f"only binary little-endian ply is read, not {s!r}")
            fmt_ok = True
        elif s.startswith("element"):
            _, name, n = s.split()
            in_vertex = name == "vertex"
            if in_vertex:
                count = int(n)
        elif s.startswith("property") and in_vertex:
            parts = s.split()
            if parts[1] == "list":
                raise ValueError("list properties are not part of the 3DGS layout")
            props.append((parts[2], "<" + _PLY_TYPES[parts[1]]))
        elif s == "end_header":
            if not fmt_ok:
                raise ValueError("ply header has no format line")
            return count, props, f.tell()


def read_ply(path: Path | str) -> Gaussians:
    with open(path, "rb") as f:
        n, props, _ = _header(f)
        dt = np.dtype(props)
        v = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
    names = v.dtype.names

    def cols(prefix: str) -> list[str]:
        out = [c for c in names if c.startswith(prefix)]
        return sorted(out, key=lambda c: int(c[len(prefix):]))

    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    opacity = sigmoid(v["opacity"].astype(np.float64)).astype(np.float32) if "opacity" in names else np.ones(n, np.float32)
    scales = np.exp(np.stack([v[c] for c in cols("scale_")], axis=1)).astype(np.float32)
    quats = np.stack([v[c] for c in cols("rot_")], axis=1).astype(np.float32)
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
    sh0 = np.stack([v[c] for c in cols("f_dc_")], axis=1).astype(np.float32)
    rest = cols("f_rest_")
    if rest:
        k = len(rest) // 3
        # stored channel-major: all of R, then G, then B
        shN = np.stack([v[c] for c in rest], axis=1).reshape(n, 3, k).transpose(0, 2, 1).astype(np.float32)
        degree = int(round(np.sqrt(k + 1))) - 1
    else:
        shN, degree = np.zeros((n, 0, 3), np.float32), 0
    return Gaussians(means, opacity, scales, quats, sh0, shN, degree)


def write_ply(path: Path | str, g: Gaussians) -> None:
    n = len(g)
    k = g.shN.shape[1] if g.shN.size else 0
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    fields += [f"f_rest_{i}" for i in range(3 * k)]
    fields += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.zeros(n, dtype=[(f, "<f4") for f in fields])
    arr["x"], arr["y"], arr["z"] = g.means.T
    for i in range(3):
        arr[f"f_dc_{i}"] = g.sh0[:, i]
        arr[f"scale_{i}"] = np.log(g.scales[:, i])
    if k:
        flat = g.shN.transpose(0, 2, 1).reshape(n, 3 * k)
        for i in range(3 * k):
            arr[f"f_rest_{i}"] = flat[:, i]
    arr["opacity"] = logit(g.opacity)
    for i in range(4):
        arr[f"rot_{i}"] = g.quats[:, i]
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    head += "".join(f"property float {f}\n" for f in fields) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        f.write(arr.tobytes())


SPLAT_DTYPE = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
assert SPLAT_DTYPE.itemsize == 32


def read_splat(path: Path | str) -> Gaussians:
    raw = Path(path).read_bytes()
    if len(raw) % 32:
        raise ValueError(f"{path}: {len(raw)} bytes is not a whole number of 32-byte records")
    v = np.frombuffer(raw, dtype=SPLAT_DTYPE)
    rgba = v["rgba"].astype(np.float32) / 255.0
    q = (v["rot"].astype(np.float32) - 128.0) / 128.0
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    sh0 = (rgba[:, :3] - 0.5) / SH_C0
    return Gaussians(v["pos"].astype(np.float32), rgba[:, 3], v["scale"].astype(np.float32), q, sh0,
                     np.zeros((len(v), 0, 3), np.float32), None)


def write_splat(path: Path | str, g: Gaussians) -> None:
    v = np.zeros(len(g), dtype=SPLAT_DTYPE)
    v["pos"] = g.means
    v["scale"] = g.scales
    rgb = g.rgb()
    v["rgba"] = np.clip(np.round(np.concatenate([rgb, g.opacity[:, None]], axis=1) * 255.0), 0, 255).astype(np.uint8)
    v["rot"] = np.clip(np.round(g.quats * 128.0 + 128.0), 0, 255).astype(np.uint8)
    Path(path).write_bytes(v.tobytes())


def read_pt(path: Path | str) -> Gaussians:  # pragma: no cover - needs torch (GPU host)
    import torch

    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    s = ckpt["splats"] if "splats" in ckpt else ckpt

    def a(name: str) -> np.ndarray:
        return s[name].detach().float().cpu().numpy()

    shN = a("shN") if "shN" in s else np.zeros((len(a("means")), 0, 3), np.float32)
    k = shN.shape[1]
    return Gaussians(a("means"), sigmoid(a("opacities")), np.exp(a("scales")), a("quats"),
                     a("sh0").reshape(-1, 3), shN, int(round(np.sqrt(k + 1))) - 1)


def read(path: Path | str) -> Gaussians:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".ply":
        return read_ply(p)
    if suffix == ".splat":
        return read_splat(p)
    if suffix == ".pt":
        return read_pt(p)
    raise ValueError(f"{p.name}: not a .ply, .splat or .pt")
