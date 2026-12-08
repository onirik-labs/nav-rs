"""The world builder: from a splat (and the scene's collision mesh, when it has one) to an aligned
metric frame, a ground-truth occupancy grid, the MuJoCo collision boxes and a start pose.

Frame modes (`scenes.toml: frame`):
- `given`: a similarity `(s, R, t)` from the scene's metadata, checked: the floor of the gaussian
  centres within 3 cm of z = 0, its normal within 2 degrees of +z, and the splat's obstacle mask
  overlapping the mesh's with IoU at least 0.6.
- `ransac`: the floor plane by RANSAC on the gaussian centres (the support plane: almost every
  candidate on one side of it), gravity-aligned and moved to z = 0, then a yaw that puts the
  dominant wall direction on an axis.
- `identity`: trust the file.

Scale: `given` from the metadata; else `scenes.toml: scale`, else the ceiling heuristic (the
highest dense horizontal layer is put at `assumed_ceiling_m`), marked `assumed_ceiling`.

The ground-truth grid is never handed to the stack: it places the collision boxes, the events and
the picture's faint reference layer. The stack's map is built live from the range scan.

    python -m agentic_sim.world --scene default
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import occupancy
from .occupancy import FLOOR, OBSTACLE, VOID, Bands, GridSpec


# ----------------------------------------------------------------------------- geometry


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_xyz(e: Sequence[float]) -> np.ndarray:
    """A rotation from MuJoCo-style `xyz` Euler angles (moving axes: x, then y, then z)."""
    return rot_x(e[0]) @ rot_y(e[1]) @ rot_z(e[2])


def rotation_to_z(n: Sequence[float]) -> np.ndarray:
    """The rotation taking the unit vector `n` onto +z (Rodrigues)."""
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    c = float(n @ z)
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = v / s
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * kx + (1 - c) * (kx @ kx)


@dataclass
class Similarity:
    """`p_world = s R p + t`."""

    s: float = 1.0
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def apply(self, p: np.ndarray) -> np.ndarray:
        return self.s * (np.asarray(p) @ self.R.T) + self.t

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.s * self.R
        m[:3, 3] = self.t
        return m

    def then(self, other: "Similarity") -> "Similarity":
        """`other` after `self`."""
        return Similarity(other.s * self.s, other.R @ self.R, other.s * (other.R @ self.t) + other.t)


@dataclass
class Plane:
    normal: np.ndarray  # unit, pointing up (to the side most candidates are on)
    d: float  # n . p + d = 0
    inliers: np.ndarray


def fit_plane(p: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane through `p` (N, 3): the normal is the smallest eigenvector of the 3 x 3
    scatter matrix, so memory stays O(N) (a full SVD of the N x 3 matrix would build N x N)."""
    c = p.mean(axis=0)
    q = p - c
    _, vecs = np.linalg.eigh(q.T @ q)
    n = vecs[:, 0]
    return n, -float(n @ c)


def ransac_floor(points: np.ndarray, seed: int = 0, iters: int = 2000, thresh_frac: float = 0.01,
                 min_side: float = 0.97, min_cover: float = 0.15, max_planes: int = 5,
                 score_max: int = 20000, chunk: int = 64, min_low: float = 0.5) -> tuple[Plane, list[dict]]:
    """The support plane of `points`: a RANSAC plane with at least `min_side` of the points on one
    side (that side is up), inliers covering `min_cover` of the points' horizontal box, and at
    least `min_low` of the points strictly between it and the opposite extreme in the half next
    to it (furniture stands on the floor, not on the ceiling). Planes that fail (table tops,
    ceilings, walls) are removed and the search repeats.

    Memory is bounded whatever the splat size: hypotheses are scored on a fixed random subsample
    of at most `score_max` points, `chunk` hypotheses at a time (a `score_max` x `chunk` block),
    and only the winner is re-fitted and checked against every point."""
    rng = np.random.default_rng(seed)
    diag = float(np.linalg.norm(points.max(0) - points.min(0)))
    thresh = thresh_frac * diag
    remaining = np.ones(len(points), dtype=bool)
    tried: list[dict] = []
    for _ in range(max_planes):
        idx = np.nonzero(remaining)[0]
        if len(idx) < 3:
            break
        if len(idx) > score_max:
            idx = np.sort(rng.choice(idx, score_max, replace=False))
        P = points[idx]
        best_n, best_d, best_count = None, 0.0, -1
        done = 0
        while done < iters:
            k = min(chunk, iters - done)
            done += k
            tri = P[rng.integers(0, len(P), size=(k, 3))]  # (k, 3 points, xyz)
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            nn = np.linalg.norm(n, axis=1)
            ok = nn > 1e-12
            if not ok.any():
                continue
            n = n[ok] / nn[ok, None]
            d = -np.einsum("ij,ij->i", n, tri[ok, 0])
            counts = np.count_nonzero(np.abs(P @ n.T + d) < thresh, axis=0)
            j = int(np.argmax(counts))
            if int(counts[j]) > best_count:
                best_n, best_d, best_count = n[j], float(d[j]), int(counts[j])
        if best_n is None:
            break
        inl = np.abs(P @ best_n + best_d) < thresh
        n, d = fit_plane(P[inl])
        dist = points @ n + d
        above, below = np.mean(dist > thresh), np.mean(dist < -thresh)
        if below > above:
            n, d, dist = -n, -d, -dist
        inliers_all = np.abs(dist) < thresh
        side = float(np.mean(dist > -thresh))
        R = rotation_to_z(n)
        flat = points @ R.T
        ext = np.ptp(flat[:, :2], axis=0)
        iext = np.ptp(flat[inliers_all][:, :2], axis=0) if inliers_all.any() else np.zeros(2)
        cover = float(np.prod(iext) / max(np.prod(ext), 1e-12))
        # A ceiling is a support plane too (everything lies below it). Tell them apart by where
        # the mass between the two extreme planes sits: walls are symmetric, furniture stands on
        # the floor, so seen from the floor most of it is in the lower half.
        top = float(np.quantile(dist, 0.995))
        mid = (dist > thresh) & (dist < top - thresh)
        low = float(np.mean(dist[mid] < 0.5 * top)) if mid.any() else 1.0
        tried.append({"normal": n.round(4).tolist(), "side": round(side, 4), "cover": round(cover, 4),
                      "low": round(low, 4), "inliers": int(inliers_all.sum())})
        if side >= min_side and cover >= min_cover and low >= min_low:
            return Plane(n, d, inliers_all), tried
        remaining &= ~inliers_all
    raise ValueError(f"no floor plane found; planes tried: {tried}")


def floor_alignment(points: np.ndarray, plane: Plane) -> Similarity:
    """The rigid motion putting `plane` at z = 0 with its normal on +z."""
    R = rotation_to_z(plane.normal)
    # a point on the plane goes to z = 0
    p0 = -plane.d * plane.normal
    t = -(R @ p0)
    t[:2] = 0.0
    return Similarity(1.0, R, t)


def dominant_yaw(mask: np.ndarray) -> float:
    """The wall direction modulo 90 degrees, from the gradient of an obstacle mask (radians,
    in -pi/4 .. pi/4)."""
    m = mask.astype(float)
    gy, gx = np.gradient(m)
    mag = np.hypot(gx, gy)
    sel = mag > 0
    if not sel.any():
        return 0.0
    ang = np.arctan2(gy[sel], gx[sel]) * 4.0  # fold modulo 90 degrees
    c, s = (mag[sel] * np.cos(ang)).sum(), (mag[sel] * np.sin(ang)).sum()
    return float(math.atan2(s, c) / 4.0)


def ceiling_height(z: np.ndarray, bin_m: float, obstacle_floor: Optional[float] = None,
                   dense: float = 3.0) -> Optional[float]:
    """The highest dense horizontal layer above 1.5 x the median obstacle height, or `None`.

    `z` are heights in an aligned frame (floor at 0) in any unit: nothing here assumes metres.
    A layer is a `bin_m` histogram bin holding at least `dense` x the median non-empty bin; the
    obstacle height is the median of the points outside every dense layer (walls, furniture
    sides), so table tops sit below the threshold and the ceiling above it. The height returned
    is the mean of the points within one bin of the chosen layer."""
    floor_cut = 2.0 * bin_m if obstacle_floor is None else obstacle_floor
    zs = z[z > floor_cut]
    if len(zs) == 0 or bin_m <= 0:
        return None
    edges = np.arange(floor_cut, float(zs.max()) + 2 * bin_m, bin_m)
    hist, edges = np.histogram(zs, bins=edges)
    nz = hist[hist > 0]
    if len(nz) == 0:
        return None
    is_dense = hist >= dense * float(np.median(nz))
    which = np.clip(np.searchsorted(edges, zs, side="right") - 1, 0, len(hist) - 1)
    spread = zs[~is_dense[which]]
    lo = 1.5 * float(np.median(spread)) if len(spread) else 0.0
    for i in np.nonzero(is_dense)[0][::-1]:
        centre = 0.5 * (edges[i] + edges[i + 1])
        if centre > lo:
            near = zs[np.abs(zs - centre) <= bin_m]
            return float(near.mean())
    return None


# ----------------------------------------------------------------------------- mesh


def load_obj(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of a Wavefront OBJ (polygons fanned into triangles)."""
    vs, fs = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                vs.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(vs) + i for i in idx]
                for k in range(1, len(idx) - 1):
                    fs.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(vs, dtype=np.float64), np.asarray(fs, dtype=np.int64).reshape(-1, 3)


def mesh_points(path: Path | str, transform: Optional[Similarity] = None, spacing: float = 0.02) -> np.ndarray:
    v, f = load_obj(path)
    if transform is not None:
        v = transform.apply(v)
    return occupancy.sample_triangles(v, f, spacing)


def given_transform(tf: dict[str, Any]) -> Similarity:
    """From a scene's metadata: `mesh_scale`, `mesh_euler` (xyz), `mesh_pos`."""
    s = tf.get("mesh_scale", 1.0)
    s = float(s[0] if isinstance(s, (list, tuple)) else s)
    return Similarity(s, euler_xyz(tf.get("mesh_euler", [0, 0, 0])), np.asarray(tf.get("mesh_pos", [0, 0, 0]), float))


# ----------------------------------------------------------------------------- the bundle


@dataclass
class World:
    labels: np.ndarray
    spec: GridSpec
    transform: Similarity
    scale_source: str
    start: tuple[float, float, float]
    interest: list[tuple[float, float]]
    rects: list[tuple[int, int, int, int]]
    box_cover: np.ndarray
    iou: Optional[float] = None
    floor_check: dict[str, Any] = field(default_factory=dict)
    dilated: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "grid": [int(self.spec.height), int(self.spec.width)], "res": self.spec.res,
            "origin": list(self.spec.origin), "transform": self.transform.matrix().round(6).tolist(),
            "scale": self.transform.s, "scale_source": self.scale_source, "start": list(self.start),
            "boxes": len(self.rects), "box_dilations": self.dilated, "iou_mesh": self.iou,
            "floor_m2": round(float(np.count_nonzero(self.labels == FLOOR)) * self.spec.res ** 2, 3),
            "floor_check": self.floor_check,
        }


def gt_logits(labels: np.ndarray, wall: int, floor: int) -> np.ndarray:
    """The ground truth as logits: obstacle and void are walls (the robot stays in the capture)."""
    out = np.full(labels.shape, wall, dtype=np.int8)
    out[labels == FLOOR] = floor
    return out


def start_pose(labels: np.ndarray, spec: GridSpec, headings: int = 16) -> tuple[float, float, float]:
    """The floor cell farthest from any obstacle or void cell, facing its longest free direction."""
    from .events import free_run

    dist = occupancy.distance_cells(labels != FLOOR)
    dist[labels != FLOOR] = -1
    iy, ix = np.unravel_index(int(np.argmax(dist)), dist.shape)
    x, y = (float(v) for v in spec.centre(ix, iy))
    best = max(range(headings), key=lambda k: free_run(labels, spec, x, y, math.cos(2 * math.pi * k / headings),
                                                       math.sin(2 * math.pi * k / headings), 20.0))
    return x, y, float(2 * math.pi * best / headings if best <= headings // 2 else 2 * math.pi * best / headings - 2 * math.pi)


def interest_points(labels: np.ndarray, spec: GridSpec, n: int = 3) -> list[tuple[float, float]]:
    """Centroids of the `n` largest obstacle components that are not walls (do not touch void)."""
    lab, sizes = occupancy.components(labels == OBSTACLE, eight=True)
    void_near = occupancy.dilate(labels == VOID, 1)
    out = []
    for k in np.argsort(sizes)[::-1]:
        sel = lab == (k + 1)
        if (sel & void_near).any():
            continue
        iy, ix = np.nonzero(sel)
        cx, cy = spec.centre(ix, iy)
        out.append((float(cx.mean()), float(cy.mean())))
        if len(out) == n:
            break
    return out


def collision_boxes(labels: np.ndarray, max_boxes: int = 600, rim_cells: int = 2):
    """Cells physics must block (obstacles and the void rim round the floor), merged into
    rectangles; dilated by a cell and merged again while there are more than `max_boxes`."""
    cover = (labels == OBSTACLE) | occupancy.rim(labels == VOID, labels == FLOOR, rim_cells)
    rects = occupancy.rect_merge(cover)
    dil = 0
    while len(rects) > max_boxes and dil < 4:
        cover = occupancy.dilate(cover, 1) & ~(occupancy.erode(labels == FLOOR, 3))
        rects = occupancy.rect_merge(cover)
        dil += 1
    return rects, cover, dil


def build(means: np.ndarray, opacity: np.ndarray, scales: np.ndarray, frame: str = "identity",
          given: Optional[Similarity] = None, scale: Optional[float] = None, assumed_ceiling_m: float = 2.6,
          mesh: Optional[np.ndarray] = None, bands: Bands = Bands(), res: float = 0.05,
          start: Optional[Sequence[float]] = None, min_iou: float = 0.6, seed: int = 0) -> World:
    """The world from gaussian centres (splat frame). `mesh`: points sampled from the collision
    mesh, already in the world frame."""
    scale_source = "identity"
    check: dict[str, Any] = {}
    if frame == "given":
        if given is None:
            raise ValueError("frame 'given' needs the scene's transform")
        T = given
        scale_source = "given"
    elif frame == "ransac":
        cand = (opacity > 0.5) & (scales.max(1) < 0.02 * float(np.linalg.norm(np.ptp(means, axis=0))))
        plane, tried = ransac_floor(means[cand], seed=seed)
        T = floor_alignment(means[cand], plane)
        check["planes_tried"] = tried
        if scale is not None:
            T = T.then(Similarity(float(scale), np.eye(3), np.zeros(3)))
            scale_source = "scenes.toml"
        else:
            z = T.apply(means[cand])[:, 2]
            h = ceiling_height(z, bin_m=0.01 * float(np.ptp(z)))
            if h is None:
                raise ValueError("no ceiling found to scale by: pass --scale")
            T = T.then(Similarity(assumed_ceiling_m / h, np.eye(3), np.zeros(3)))
            scale_source = "assumed_ceiling"
    else:
        T = Similarity(float(scale) if scale else 1.0)
    pts = T.apply(means)
    sc = scales * T.s
    xy_floor = pts[np.abs(pts[:, 2]) < bands.floor_abs][:, :2]
    if len(xy_floor) == 0:
        raise ValueError("no gaussian lies on the floor after alignment: frame mismatch")
    lo, hi = np.percentile(xy_floor, 0.5, axis=0), np.percentile(xy_floor, 99.5, axis=0)
    spec = GridSpec.around(lo, hi, res=res, margin=0.5)
    labels = occupancy.slice_labels(spec, pts, opacity, sc, bands)
    if frame == "ransac":
        yaw = dominant_yaw(labels == OBSTACLE)
        if abs(yaw) > 1e-3:
            T = T.then(Similarity(1.0, rot_z(-yaw), np.zeros(3)))
            pts = T.apply(means)
            xy_floor = pts[np.abs(pts[:, 2]) < bands.floor_abs][:, :2]
            lo, hi = np.percentile(xy_floor, 0.5, axis=0), np.percentile(xy_floor, 99.5, axis=0)
            spec = GridSpec.around(lo, hi, res=res, margin=0.5)
            labels = occupancy.slice_labels(spec, pts, opacity, sc, bands)
    # floor check (always reported; it gates `given`)
    floor_pts = pts[(opacity > 0.5) & (np.abs(pts[:, 2]) < 0.15)]
    if len(floor_pts) >= 3:
        n, d = fit_plane(floor_pts)
        n = n if n[2] >= 0 else -n
        check["floor_tilt_deg"] = round(math.degrees(math.acos(min(1.0, abs(float(n[2]))))), 3)
        check["floor_z_m"] = round(float(np.median(floor_pts[:, 2])), 4)
        if frame == "given" and (check["floor_tilt_deg"] > 2.0 or abs(check["floor_z_m"]) > 0.03):
            raise ValueError(f"the given frame does not put the splat's floor on z = 0: {check}")
    iou_val = None
    if mesh is not None:
        mlabels = occupancy.slice_labels(spec, mesh, None, None, Bands(**{**asdict(bands), "k_obs": 1, "k_floor": 1}))
        # One cell of tolerance: on hurdle_226 the right frame scores 0.83 (strict IoU 0.54, the
        # splat's fringe and floaters), a wrong Euler order 0.16.
        iou_val = round(occupancy.tolerant_iou(labels == OBSTACLE, mlabels == OBSTACLE, 1), 4)
        if iou_val < min_iou:
            raise ValueError(f"splat and mesh obstacles overlap with IoU {iou_val} < {min_iou}: frame mismatch")
        merged = labels.copy()
        merged[mlabels == OBSTACLE] = OBSTACLE
        merged[(merged == VOID) & (mlabels == FLOOR)] = FLOOR
        labels = merged
    labels = occupancy.clean(labels, bands)
    rects, cover, dil = collision_boxes(labels)
    st = tuple(map(float, start)) if start is not None else start_pose(labels, spec)
    return World(labels, spec, T, scale_source, st, interest_points(labels, spec), rects, cover, iou_val, check, dil)


def params_hash(d: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


def save(world: World, out: Path, world_xml: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "world.npz", labels=world.labels, cover=world.box_cover,
                        transform=world.transform.matrix(), rects=np.asarray(world.rects, dtype=np.int32).reshape(-1, 4),
                        origin=np.asarray(world.spec.origin), shape=np.asarray(world.labels.shape), res=world.spec.res,
                        start=np.asarray(world.start), interest=np.asarray(world.interest).reshape(-1, 2))
    (out / "world.xml").write_text(world_xml, encoding="utf-8")
    (out / "world.json").write_text(json.dumps(world.summary(), indent=1) + "\n", encoding="utf-8")


def load(d: Path) -> World:
    z = np.load(d / "world.npz")
    m = z["transform"]
    s = float(np.cbrt(np.linalg.det(m[:3, :3])))
    T = Similarity(s, m[:3, :3] / s, m[:3, 3])
    summary = json.loads((d / "world.json").read_text(encoding="utf-8"))
    h, w = (int(v) for v in z["shape"])
    spec = GridSpec((float(z["origin"][0]), float(z["origin"][1])), w, h, float(z["res"]))
    return World(z["labels"], spec, T, summary["scale_source"], tuple(z["start"].tolist()),
                 [tuple(p) for p in z["interest"].tolist()], [tuple(r) for r in z["rects"].tolist()], z["cover"],
                 summary.get("iou_mesh"), summary.get("floor_check", {}), summary.get("box_dilations", 0))


def find_file(root: Path, rel: str) -> Path:
    """`rel` under `root`, or the one file whose path ends with it (archives add a top folder)."""
    p = root / rel
    if p.exists():
        return p
    hits = [q for q in root.rglob(Path(rel).name) if q.as_posix().endswith(rel)]
    if len(hits) != 1:
        raise FileNotFoundError(f"{rel} under {root}: {len(hits)} matches")
    return hits[0]


def main(argv: Optional[list[str]] = None) -> int:  # pragma: no cover - GPU host
    from . import fetch_assets, mjcf, paths

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", default="default")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--contact-sheet", action="store_true", help="also render 8 views for a look (needs gsplat)")
    a = ap.parse_args(argv)
    scene = fetch_assets.load_scenes()[a.scene]
    asset_dir = paths.assets_dir() / scene["asset"]
    splat_path = find_file(asset_dir, scene["splat"])
    from . import ply

    g = ply.read(splat_path)
    given = None
    mesh = None
    if scene["frame"] == "given":
        tf = json.loads(find_file(asset_dir, scene["transform_json"]).read_text(encoding="utf-8"))
        given = given_transform(tf)
    if scene.get("mesh"):
        # The collision mesh is metric and z-up already: `given` maps the splat onto it (spec 1.3),
        # so the mesh is sampled as it is.
        mesh = mesh_points(find_file(asset_dir, scene["mesh"]))
    bands = Bands(**scene.get("bands", {}))
    w = build(g.means, g.opacity, g.scales, scene["frame"], given, a.scale or scene.get("scale"),
              scene.get("assumed_ceiling_m", 2.6), mesh, bands, scene.get("res", 0.05), scene.get("start"))
    key = params_hash({"scene": scene, "scale": a.scale})
    out = paths.worlds_dir() / f"{a.scene}-{key}"
    save(w, out, mjcf.world_xml(w.rects, w.spec))
    print(json.dumps(w.summary(), indent=1))
    print(f"world bundle: {out}")
    if a.contact_sheet:
        from . import splat as splat_mod

        splat_mod.contact_sheet(splat_path, w, out / "contact_sheet.png", scene)
        print(f"contact sheet: {out / 'contact_sheet.png'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
