"""Frame layout (Pillow, imported here): the views, the nav panel, the caption bar, the status
tiles and the cards. Text comes only from tool names and arguments, narrated lines, cards, place
labels and the credits, all of which pass the scrub check (after any redaction) before anything
is published.

MP4 canvas 1280 x 720:

    | chase view 896 x 504          | robot cam 384 x 216 |
    |                               | nav panel 384 x 288 |
    | caption bar 896 x 216         | status 384 x 216    |

GIF canvas: the chase view full frame, the nav panel as an inset, one caption strip.
"""

from __future__ import annotations

import textwrap

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from . import palette as P

W, H = 1280, 720
CHASE = (0, 0, 896, 504)
ROBOT_CAM = (896, 0, 384, 216)
NAV = (896, 216, 384, 288)
CAPTION = (0, 504, 896, 216)
STATUS = (896, 504, 384, 216)
BG = (0x24, 0x29, 0x2F)
TEXT = (0xFF, 0xFF, 0xFF)
DIM = (0x9A, 0xA3, 0xAD)


@dataclass
class Caption:
    narrate: str = ""
    calls: Sequence[tuple[str, bool]] = ()  # "name(args)", ok
    card: Optional[dict[str, Any]] = None  # {"title", "lines"}


@dataclass
class Status:
    state: str = "idle"
    verdict: str = "admit"
    reason: Optional[str] = None
    speed: float = 0.0
    v_max: float = 0.5
    cap: Optional[float] = None
    loc_q: Optional[float] = None
    sim_t: float = 0.0
    playback: float = 1.0
    ladder: Sequence[bool] = field(default_factory=lambda: (False, False, False))
    slip: bool = False


def font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # an old Pillow without the scalable default
        return ImageFont.load_default()


def call_text(name: str, args: dict[str, Any], limit: int = 60) -> str:
    """`name(a=1, b=2)`, numbers to 2 decimals, cut to `limit`."""
    parts = []
    for k, v in args.items():
        if isinstance(v, float):
            v = f"{v:.2f}"
        elif isinstance(v, (list, dict)):
            v = "..."
        parts.append(f"{k}={v}")
    s = f"{name}({', '.join(parts)})"
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _paste(canvas, img: np.ndarray, box) -> None:
    from PIL import Image

    x, y, w, h = box
    im = Image.fromarray(img)
    if im.size != (w, h):
        im = im.resize((w, h), Image.BILINEAR)
    canvas.paste(im, (x, y))


def frame(chase: np.ndarray, robot_cam: np.ndarray, nav_rgb: np.ndarray, cap: Caption, st: Status,
          labels: Sequence[tuple[float, float, str]] = ()) -> np.ndarray:
    """One 1280 x 720 MP4 frame, uint8. `labels`: text at nav-panel pixel positions."""
    from PIL import Image, ImageDraw

    c = Image.new("RGB", (W, H), BG)
    _paste(c, chase, CHASE)
    _paste(c, robot_cam, ROBOT_CAM)
    _paste(c, nav_rgb, NAV)
    d = ImageDraw.Draw(c)
    for u, v, text in labels:
        d.text((NAV[0] + u + 5, NAV[1] + v - 6), text, fill=P.PALETTE[P.INK], font=font(11))
    _caption(d, cap)
    _status(d, st)
    return np.asarray(c)


def _caption(d, cap: Caption) -> None:
    x, y, w, h = CAPTION
    if cap.narrate:
        d.text((x + 16, y + 12), cap.narrate, fill=TEXT, font=font(24))
    for k, (text, ok) in enumerate(list(cap.calls)[-4:][::-1]):
        shade = max(0x55, 0xFF - 0x30 * k)
        glyph = "+" if ok else "x"
        d.text((x + 16, y + 60 + 26 * k), f"{glyph} {text}", fill=(shade, shade, shade), font=font(16))
    if cap.card:
        cx, cy = x + 520, y + 12
        d.rectangle((cx, cy, cx + 360, cy + 190), fill=(0x32, 0x38, 0x40), outline=P.PALETTE[P.STOPPED])
        d.text((cx + 10, cy + 8), cap.card["title"], fill=TEXT, font=font(18))
        for k, line in enumerate(cap.card.get("lines", [])[:6]):
            d.text((cx + 10, cy + 40 + 24 * k), line, fill=DIM, font=font(15))


def _chip(d, x, y, w, h, colour, text) -> None:
    d.rounded_rectangle((x, y, x + w, y + h), radius=6, fill=colour)
    d.text((x + 8, y + 4), text, fill=TEXT, font=font(14))


def _status(d, st: Status) -> None:
    x, y, w, h = STATUS
    d.text((x + 12, y + 8), f"nav: {st.state}", fill=TEXT, font=font(16))
    vc = {"admit": P.ADMIT, "slowed": P.SLOWED, "limited": P.SLOWED, "stopped": P.STOPPED}.get(st.verdict, P.INK)
    _chip(d, x + 12, y + 32, 200, 24, P.PALETTE[vc], f"guard: {st.verdict}" + (f" ({st.reason})" if st.reason else ""))
    # speed bar with the cap
    bx, by, bw = x + 12, y + 68, 300
    d.rectangle((bx, by, bx + bw, by + 12), outline=DIM)
    frac = min(1.0, abs(st.speed) / max(st.v_max, 1e-6))
    d.rectangle((bx, by, bx + int(bw * frac), by + 12), fill=P.PALETTE[P.PLAN])
    if st.cap is not None:
        cx = bx + int(bw * min(1.0, st.cap / max(st.v_max, 1e-6)))
        d.line((cx, by - 4, cx, by + 16), fill=P.PALETTE[P.ZONE_EDGE], width=3)
    d.text((bx + bw + 8, by - 2), f"{st.speed:.2f}", fill=DIM, font=font(12))
    # localisation quality
    qy = y + 92
    q = 0.0 if st.loc_q is None else max(0.0, min(1.0, st.loc_q))
    d.rectangle((bx, qy, bx + bw, qy + 12), outline=DIM)
    d.rectangle((bx, qy, bx + int(bw * q), qy + 12), fill=P.PALETTE[P.SLOWED if q < 0.7 else P.ADMIT])
    d.text((bx + bw + 8, qy - 2), "loc", fill=DIM, font=font(12))
    d.text((x + 12, y + 116), f"t {st.sim_t:6.1f} s   x{st.playback:g}" + ("   slip" if st.slip else ""),
           fill=TEXT, font=font(16))
    for k, (name, on) in enumerate(zip(("clear", "replan", "wait"), st.ladder)):
        _chip(d, x + 12 + 110 * k, y + 150, 100, 24, P.PALETTE[P.SLOWED if on else P.TRAIL], name)


GIF_LINE_CHARS = 62


def gif_frame(chase: np.ndarray, nav_rgb: np.ndarray, caption: str, width: int = 480, height: int = 270,
              inset: int = 132, strip: int = 40) -> np.ndarray:
    """One GIF frame: the chase view, the nav panel inset bottom-right, a caption strip."""
    from PIL import Image, ImageDraw

    c = Image.fromarray(chase).resize((width, height), Image.BILINEAR)
    ins = Image.fromarray(nav_rgb).resize((inset, inset), Image.NEAREST)
    c.paste(ins, (width - inset - 4, height - strip - inset - 4))
    d = ImageDraw.Draw(c)
    d.rectangle((0, height - strip, width, height), fill=BG)
    # Two lines, wrapped on words: a narrated line is up to 90 characters, one line holds ~60.
    for k, line in enumerate(textwrap.wrap(caption, GIF_LINE_CHARS)[:2]):
        d.text((8, height - strip + 4 + 17 * k), line, fill=TEXT, font=font(13))
    return np.asarray(c)


def card(title: str, lines: Sequence[str], size=(1280, 720)) -> np.ndarray:
    """An opening or closing card."""
    from PIL import Image, ImageDraw

    c = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(c)
    d.text((80, 220), title, fill=TEXT, font=font(44))
    for k, line in enumerate(lines):
        d.text((80, 300 + 34 * k), line, fill=DIM, font=font(22))
    return np.asarray(c)
