"""3DGS `.ply` and `.splat` readers against files written here."""

import numpy as np
import pytest

from agentic_sim import ply


def gaussians(n=50, degree=0, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    k = (degree + 1) ** 2 - 1
    return ply.Gaussians(
        means=rng.normal(size=(n, 3)).astype(np.float32),
        opacity=rng.uniform(0.05, 0.95, n).astype(np.float32),
        scales=rng.uniform(0.005, 0.2, (n, 3)).astype(np.float32),
        quats=q,
        sh0=rng.normal(scale=0.5, size=(n, 3)).astype(np.float32),
        shN=rng.normal(scale=0.1, size=(n, k, 3)).astype(np.float32),
        sh_degree=degree,
    )


@pytest.mark.parametrize("degree", [0, 1, 3])
def test_ply_round_trip(tmp_path, degree):
    g = gaussians(degree=degree)
    p = tmp_path / "s.ply"
    ply.write_ply(p, g)
    h = ply.read(p)
    assert len(h) == len(g)
    np.testing.assert_allclose(h.means, g.means, atol=1e-6)
    np.testing.assert_allclose(h.opacity, g.opacity, atol=1e-5)
    np.testing.assert_allclose(h.scales, g.scales, rtol=1e-5)
    np.testing.assert_allclose(np.abs((h.quats * g.quats).sum(1)), 1.0, atol=1e-5)
    np.testing.assert_allclose(h.sh0, g.sh0, atol=1e-6)
    assert h.sh_degree == degree


def test_splat_round_trip_is_close(tmp_path):
    g = gaussians()
    p = tmp_path / "s.splat"
    ply.write_splat(p, g)
    assert p.stat().st_size == 32 * len(g)
    h = ply.read(p)
    np.testing.assert_allclose(h.means, g.means, atol=1e-6)
    np.testing.assert_allclose(h.scales, g.scales, rtol=1e-5)
    np.testing.assert_allclose(h.opacity, g.opacity, atol=1 / 255 + 1e-6)
    np.testing.assert_allclose(h.rgb(), g.rgb(), atol=1 / 255 + 1e-6)
    np.testing.assert_allclose(np.abs((h.quats * g.quats).sum(1)), 1.0, atol=0.02)


def test_unknown_suffix_is_refused(tmp_path):
    p = tmp_path / "s.xyz"
    p.write_bytes(b"")
    with pytest.raises(ValueError):
        ply.read(p)
