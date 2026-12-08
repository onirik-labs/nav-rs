"""The nav panel's palette equals the repository's media palette (`tools/media/src/palette.rs`,
parsed as text), and the panel draws the expected indices for a toy state. numpy only: the
picture is palette indices, Pillow is not needed here."""

import math
import re
from pathlib import Path

import numpy as np
import pytest

from agentic_sim import palette as P, topdown

RS = Path(__file__).resolve().parents[3] / "tools" / "media" / "src" / "palette.rs"


def rust_palette():
    text = RS.read_text(encoding="utf-8")
    consts = {m[0]: int(m[1]) for m in re.findall(r"pub const ([A-Z_0-9]+): u8 = (\d+);", text)}
    body = text[text.index("pub const PALETTE"):]
    body = body[body.index("= [") :]  # past the type, whose `[u8; 3]` also holds "];"
    body = body[: body.index("\n];")]
    rows = re.findall(r"\[\s*0x([0-9A-Fa-f]{2}),\s*0x([0-9A-Fa-f]{2}),\s*0x([0-9A-Fa-f]{2})\s*\]", body)
    return consts, [tuple(int(c, 16) for c in r) for r in rows]


@pytest.mark.skipif(not RS.exists(), reason="tools/media is not in this checkout")
def test_palette_matches_the_media_palette_index_for_index():
    consts, rows = rust_palette()
    assert len(rows) == len(P.PALETTE) == 32
    assert tuple(rows) == P.PALETTE
    assert consts, "no named indices parsed"
    for name, idx in consts.items():
        assert getattr(P, name) == idx, name


@pytest.mark.skipif(not RS.exists(), reason="tools/media is not in this checkout")
def test_shade_matches_the_media_bands_for_every_cost():
    text = RS.read_text(encoding="utf-8")
    body = text[text.index("pub fn shade"):]
    want = {}
    for lo, hi, k in re.findall(r"(\d+)\.\.=(\d+) => COST_1(?: \+ (\d))?", body):
        for c in range(int(lo), int(hi) + 1):
            want[c] = P.COST_1 + int(k or 0)
    assert len(want) == 252
    for c, idx in want.items():
        assert P.shade(c) == idx, c


def test_shade_bands():
    assert P.shade(0) == P.FLOOR
    assert P.COST_1 <= P.shade(100) < P.INSCRIBED
    assert P.shade(253) == P.INSCRIBED and P.shade(254) == P.WALL and P.shade(255) == P.UNKNOWN


def toy_state(**kw):
    res, origin = 0.05, (-4.0, -4.0)
    d = np.full((160, 160), -128, dtype=np.int8)  # unknown everywhere
    d[40:120, 40:120] = -40  # a known free square round the robot
    d[40:120, 100:102] = 100  # a wall on its right side (x = 1.0)
    base = dict(map_data=d, map_res=res, map_origin=origin, est=(0.0, 0.0, 0.0),
                footprint={"radius_m": 0.2}, inflation_m=0.3)
    base.update(kw)
    return topdown.PanelState(**base)


def px(x, y, est=(0.0, 0.0), w=384, h=288, view_m=8.0):
    ppm = w / view_m
    return int(round((x - est[0]) * ppm + w / 2.0)), int(round(h / 2.0 - (y - est[1]) * ppm))


def test_panel_layers():
    st = toy_state(
        verdict="stopped",
        path=np.array([[0.0, 0.0], [0.0, 1.0]]),
        zones=[{"polygon": [[-1.5, -1.5], [-0.8, -1.5], [-0.8, -0.8], [-1.5, -0.8]], "v_max": 0.15}],
        places={"cabinet": (-1.0, 1.0, 0.0)},
        refused=(1.0, -1.0),
        hint=(0.6, -1.0),
    )
    idx = topdown.draw(st)
    assert idx.shape == (288, 384) and idx.dtype == np.uint8
    u, v = px(-3.5, 3.5)
    assert idx[v, u] == P.UNKNOWN
    u, v = px(1.0, 0.5)
    assert idx[v, u] == P.WALL
    u, v = px(-0.4, -0.4)
    assert idx[v, u] == P.FLOOR
    u, v = px(-1.15, -1.15)
    assert idx[v, u] == P.ZONE
    u, v = px(0.0, 0.6)
    assert idx[v, u] == P.PLAN
    u, v = px(-1.0, 1.0)
    assert idx[v, u] == P.GUTTER and P.GOAL in idx[v - 3 : v + 4, u - 3 : u + 4]
    assert (idx == P.STOPPED).any(), "the outline is drawn in the verdict colour"
    assert (idx == P.RING).any() and (idx == P.FRONTIER).any() and (idx == P.ZONE_EDGE).any()
    near_wall = idx[px(0.9, 0.0)[1], px(0.9, 0.0)[0]]
    assert P.COST_1 <= near_wall < P.INSCRIBED, "inflation shade next to the wall"


def test_ghost_drawn_when_odometry_disagrees():
    idx = topdown.draw(toy_state(odom_only=(0.5, 0.3, math.radians(20))))
    assert (idx == P.GHOST).any()
    idx = topdown.draw(toy_state())
    assert not (idx == P.GHOST).any()


def test_to_rgb_uses_the_palette():
    idx = np.array([[P.WALL, P.PLAN]], dtype=np.uint8)
    assert topdown.to_rgb(idx).tolist() == [[list(P.PALETTE[P.WALL]), list(P.PALETTE[P.PLAN])]]
