"""The world builder on a synthetic splat: floor RANSAC, alignment, scale from the ceiling, the
slice, the boxes, the start pose and the bundle round trip."""

import math

import numpy as np
import pytest

from agentic_sim import mjcf, occupancy as occ, world as W


def synthetic_room(seed=0, ceiling=2.6, box=((1.0, 1.0), (1.6, 1.5), 0.7)):
    """A 4 x 3 m room in a z-up frame: floor, four walls, a ceiling, one box. Splat-like arrays."""
    rng = np.random.default_rng(seed)
    parts = []
    n = 20000  # small on purpose: keeps the suite light
    parts.append(np.c_[rng.uniform(0, 4, n), rng.uniform(0, 3, n), rng.normal(0, 0.003, n)])
    parts.append(np.c_[rng.uniform(0, 4, n), rng.uniform(0, 3, n), ceiling + rng.normal(0, 0.003, n)])
    for x in (0.0, 4.0):
        parts.append(np.c_[np.full(n // 4, x), rng.uniform(0, 3, n // 4), rng.uniform(0, ceiling, n // 4)])
    for y in (0.0, 3.0):
        parts.append(np.c_[rng.uniform(0, 4, n // 4), np.full(n // 4, y), rng.uniform(0, ceiling, n // 4)])
    (x0, y0), (x1, y1), h = box
    parts.append(np.c_[rng.uniform(x0, x1, 6000), rng.uniform(y0, y1, 6000), rng.uniform(0.05, h, 6000)])
    p = np.vstack(parts)
    op = np.full(len(p), 0.9)
    sc = np.full((len(p), 3), 0.01)
    return p, op, sc


def test_rotation_to_z():
    for n in ([0, 0, 1], [0, 0, -1], [1, 0, 0], [0.3, -0.2, 0.9]):
        R = W.rotation_to_z(n)
        v = R @ (np.asarray(n) / np.linalg.norm(n))
        assert v == pytest.approx([0, 0, 1], abs=1e-9)
        assert np.linalg.det(R) == pytest.approx(1.0)


def test_ransac_finds_the_floor_not_the_ceiling_or_the_box():
    p, _, _ = synthetic_room()
    R = W.euler_xyz([0.3, -0.2, 0.5])
    q = p @ R.T + np.array([1.0, 2.0, 3.0])
    plane, tried = W.ransac_floor(q, seed=1)
    up = R @ np.array([0.0, 0.0, 1.0])
    assert abs(float(plane.normal @ up)) > 0.999 and float(plane.normal @ up) > 0
    T = W.floor_alignment(q, plane)
    z = T.apply(q)[:, 2]
    assert np.median(np.abs(z[np.abs(z) < 0.05])) < 0.01


def test_ransac_rejects_a_denser_ceiling_and_a_table_top():
    """The ceiling holds more gaussians than the floor and a table top is a dense layer: both are
    tried and discarded; the floor comes out within 1 degree, its up side right, under a random
    rotation and scale."""
    p, _, _ = synthetic_room(seed=4)
    rng = np.random.default_rng(5)
    extra_ceiling = np.c_[rng.uniform(0, 4, 15000), rng.uniform(0, 3, 15000), 2.6 + rng.normal(0, 0.003, 15000)]
    table = np.c_[rng.uniform(2.4, 3.6, 8000), rng.uniform(1.8, 2.6, 8000), 0.75 + rng.normal(0, 0.003, 8000)]
    p = np.vstack([p, extra_ceiling, table])
    R = W.euler_xyz([-0.4, 0.25, 1.1])
    s = 1.7
    q = (p * s) @ R.T + np.array([-3.0, 0.5, 2.0])
    plane, tried = W.ransac_floor(q, seed=2)
    up = R @ np.array([0.0, 0.0, 1.0])
    assert math.degrees(math.acos(min(1.0, float(plane.normal @ up)))) < 1.0, tried
    assert len(tried) >= 2, "the denser ceiling is tried first and rejected"
    assert tried[0]["low"] < 0.5


def test_ceiling_height():
    p, _, _ = synthetic_room(ceiling=2.6)
    assert W.ceiling_height(p[:, 2], 0.02) == pytest.approx(2.6, abs=0.03)


def test_similarity_then():
    a = W.Similarity(2.0, W.rot_z(0.3), np.array([1.0, 0, 0]))
    b = W.Similarity(0.5, W.rot_x(0.2), np.array([0, 1.0, 0]))
    p = np.array([[0.1, 0.2, 0.3]])
    assert a.then(b).apply(p) == pytest.approx(b.apply(a.apply(p)))


def test_build_ransac_scaled_and_bundle(tmp_path):
    p, op, sc = synthetic_room()
    s = 0.5  # the splat is at half scale and tilted
    R = W.euler_xyz([0.2, 0.1, 0.0])
    q = (p * s) @ R.T
    w = W.build(q, op, sc * s, frame="ransac", assumed_ceiling_m=2.6)
    assert w.scale_source == "assumed_ceiling"
    assert w.transform.s == pytest.approx(1.0 / s, rel=0.03)
    floor_m2 = np.count_nonzero(w.labels == occ.FLOOR) * w.spec.res ** 2
    assert 8.0 < floor_m2 < 12.5  # 12 m2 less the box and the wall band
    assert w.rects and len(w.rects) <= 600
    x, y, _ = w.start
    ix, iy = w.spec.cell(np.array([x]), np.array([y]))
    assert w.labels[iy[0], ix[0]] == occ.FLOOR
    xml = mjcf.world_xml(w.rects, w.spec)
    W.save(w, tmp_path, xml)
    v = W.load(tmp_path)
    assert (v.labels == w.labels).all() and v.start == pytest.approx(w.start)
    assert v.transform.s == pytest.approx(w.transform.s)


def test_build_given_refuses_a_wrong_frame():
    p, op, sc = synthetic_room()
    tilted = W.Similarity(1.0, W.rot_x(0.2), np.zeros(3))
    with pytest.raises(ValueError):
        W.build(p, op, sc, frame="given", given=tilted)
    w = W.build(p, op, sc, frame="given", given=W.Similarity())
    assert w.floor_check["floor_tilt_deg"] < 1.0


def test_mesh_iou_gate():
    p, op, sc = synthetic_room()
    rng = np.random.default_rng(3)
    other = np.c_[rng.uniform(2.5, 3.5, 4000), rng.uniform(0.3, 0.8, 4000), rng.uniform(0.1, 0.9, 4000)]
    with pytest.raises(ValueError):
        W.build(p, op, sc, frame="given", given=W.Similarity(), mesh=other)


def test_dominant_yaw():
    m = np.zeros((60, 60), dtype=bool)
    m[30, 5:55] = True
    assert abs(W.dominant_yaw(m)) < 1e-6
    assert math.isfinite(W.dominant_yaw(np.zeros((5, 5), dtype=bool)))
