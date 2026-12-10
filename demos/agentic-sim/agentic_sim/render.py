"""Replay a run's log into frames, an MP4 and a GIF. Never re-simulates: each frame sets MuJoCo's
qpos from the tick at or before its sim time and renders.

    python -m agentic_sim.render --run RUN --out ../../docs/media --check-determinism
    python -m agentic_sim.render --run RUN --scrub-check          # text check only
    python -m agentic_sim.render --run RUN --redact map.toml ...  # consistent neutral tokens

The frame list is a pure function of the log and this module's constants: no clock, no random.
Frame times come from a speed map built from the log's events by fixed rules (transit fast, key
beats at x1 or x2, the drop at x0.5), fitted so the take lasts 60 to 90 s of video.

Nothing is written under the output directory unless the scrub check passes: every string a
frame can draw (tool calls, narrated lines, cards, place labels, the credits) and every line of
the committed transcript are checked against the repository's disclosure patterns. A redaction
map is applied when the run is loaded, so the frames, the GIF captions and the transcript all
carry the same neutral tokens the check saw. With `--check-determinism` no frame or media file
is written before the determinism check passes either.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import encode, log as logmod, scrub

OPEN_S, CLOSE_S = 3.0, 4.0
TARGET_S, MIN_S, MAX_S = 80.0, 60.0, 90.0
FPS = 30
GIF_FPS = 10
TITLE_CHIP_S = 0.3
# The chase view's vertical field of view, degrees: the splat's camera and MuJoCo's free camera
# (which reads the model's `vis.global_.fovy`, 45 unless set) must agree, or the robot drawn
# over the splat is the wrong size and its depth test compares other pixels.
CHASE_FOVY = 55.0


@dataclass
class Run:
    header: dict[str, Any]
    ticks: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    events: list[dict[str, Any]]
    narrates: list[dict[str, Any]]
    paths: list[dict[str, Any]]
    maps: list[dict[str, Any]]
    zones: list[dict[str, Any]]
    places: list[dict[str, Any]]
    end: Optional[dict[str, Any]]
    redactions: int = 0

    @staticmethod
    def load(path: Path, redact: Optional[dict[str, str]] = None) -> "Run":
        """The run's records by type. With `redact`, every free text a frame or a caption can
        show (tool arguments and replies, narrated lines, place names, event data) is rewritten
        here, once; the count is kept in `redactions`. Record types, event kinds and tool
        names are the demo's own and stay as they are."""
        recs = list(logmod.read(path))
        by: dict[str, list] = {}
        for r in recs:
            by.setdefault(r["type"], []).append(r)
        n = 0
        if redact:
            for r in by.get("tool", []):
                r["args"], c1 = redact_tree(r["args"], redact)
                r["reply"], c2 = redact_tree(r["reply"], redact)
                n += c1 + c2
            for r in by.get("narrate", []):
                r["text"], c = scrub.redact(r["text"], redact)
                n += c
            for r in by.get("event", []):
                r["data"], c = redact_tree(r["data"], redact)
                n += c
            for r in by.get("places", []):
                r["places"], c = redact_tree(r["places"], redact, keys=True)
                n += c
        return Run(by["header"][0], by.get("tick", []), by.get("tool", []), by.get("event", []), by.get("narrate", []),
                   by.get("path", []), by.get("map", []), by.get("zones", []), by.get("places", []),
                   (by.get("end") or [None])[0], n)

    @property
    def t_start(self) -> float:
        return self.ticks[0]["t"] if self.ticks else 0.0

    @property
    def t_end(self) -> float:
        return self.ticks[-1]["t"] if self.ticks else 0.0

    def first(self, kind: str) -> Optional[float]:
        return next((e["t"] for e in self.events if e["kind"] == kind), None)

    def tick_at(self, t: float) -> dict[str, Any]:
        ts = [k["t"] for k in self.ticks]
        i = max(0, int(np.searchsorted(ts, t, side="right")) - 1)
        return self.ticks[i]

    def latest(self, recs: list[dict[str, Any]], t: float, key: str = "t") -> Optional[dict[str, Any]]:
        out = None
        for r in recs:
            if r[key] <= t:
                out = r
            else:
                break
        return out


def redact_tree(obj: Any, mapping: dict[str, str], keys: bool = False) -> tuple[Any, int]:
    """`obj` with every string in it (and every dict key, with `keys`) passed through
    `scrub.redact`: the new object and the number of replacements."""
    if isinstance(obj, str):
        return scrub.redact(obj, mapping)
    if isinstance(obj, list):
        out, n = [], 0
        for v in obj:
            v2, c = redact_tree(v, mapping, keys)
            out.append(v2)
            n += c
        return out, n
    if isinstance(obj, dict):
        d, n = {}, 0
        for k, v in obj.items():
            if keys and isinstance(k, str):
                k, c = scrub.redact(k, mapping)
                n += c
            d[k], c = redact_tree(v, mapping, keys)
            n += c
        return d, n
    return obj, 0


@dataclass
class Segment:
    t0: float
    t1: float
    speed: float
    beat: str = "transit"

    @property
    def video_s(self) -> float:
        return (self.t1 - self.t0) / self.speed


def key_windows(run: Run) -> list[tuple[float, float, float, str]]:
    """`(t0, t1, speed, beat)` windows of sim time the storyboard slows down for."""
    w = []
    for tr in run.tools:
        if tr["name"] in ("camera_sweep", "look", "camera_image"):
            w.append((tr["t0"] - 0.5, tr["t1"] + 1.0, 1.0, "look"))
        elif tr["name"] in ("speed_zones_set", "mission_start") and tr["ok"]:
            w.append((tr["t0"] - 1.0, tr["t0"] + 4.0, 1.0, "mission"))
    td = run.first("prop_drop")
    if td is not None:
        res = run.first("blocked_resolved")
        w.append((td - 0.5, td + 1.0, 0.5, "drop"))
        w.append((td + 1.0, (res + 3.0) if res is not None else td + 8.0, 1.0, "blocked"))
    ts = run.first("slip_start")
    if ts is not None:
        w.append((ts - 1.0, ts + 6.0, 2.0, "slip"))
    tr = run.first("refusal")
    if tr is not None:
        w.append((tr - 1.0, tr + 6.0, 1.0, "refusal"))
    return w


def speed_map(run: Run, transit: Optional[float] = None) -> list[Segment]:
    """Segments covering the run: each elementary interval at the slowest window over it, else
    at the transit speed, which is fitted (2 to 30) so the take with its cards lasts about 80 s."""
    t0, t1 = run.t_start, run.t_end
    wins = [(max(t0, a), min(t1, b), s, n) for a, b, s, n in key_windows(run) if b > t0 and a < t1]
    cuts = sorted({t0, t1, *[a for a, _, _, _ in wins], *[b for _, b, _, _ in wins]})
    raw = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a <= 1e-9:
            continue
        cover = [(s, n) for wa, wb, s, n in wins if wa <= a and wb >= b]
        if cover:
            s, n = min(cover)
            raw.append(Segment(a, b, s, n))
        else:
            raw.append(Segment(a, b, 0.0, "transit"))
    key_s = sum(s.video_s for s in raw if s.beat != "transit")
    transit_sim = sum(s.t1 - s.t0 for s in raw if s.beat == "transit")
    budget = TARGET_S - OPEN_S - CLOSE_S
    if key_s > budget - 5.0 and key_s > 0:  # too many beats: speed them all up together
        k = key_s / (budget - 5.0)
        for s in raw:
            if s.beat != "transit":
                s.speed *= k
        key_s = budget - 5.0
    if transit is None:
        transit = transit_sim / max(budget - key_s, 1.0) if transit_sim > 0 else 8.0
        transit = min(30.0, max(2.0, transit))
    for s in raw:
        if s.beat == "transit":
            s.speed = transit
    out: list[Segment] = []
    for s in raw:
        if out and out[-1].speed == s.speed and out[-1].beat == s.beat:
            out[-1].t1 = s.t1
        else:
            out.append(s)
    return out


def duration(segments: Sequence[Segment]) -> float:
    return OPEN_S + sum(s.video_s for s in segments) + CLOSE_S


def frame_times(segments: Sequence[Segment], fps: int = FPS) -> list[tuple[float, float, str]]:
    """`(sim_t, playback speed, beat)` per frame between the cards."""
    out = []
    for s in segments:
        n = int(math.floor(s.video_s * fps + 1e-9))
        for k in range(n):
            out.append((s.t0 + k * s.speed / fps, s.speed, s.beat))
    return out


@dataclass
class GifBeat:
    title: str
    t0: float
    speed: float
    video_s: float


def gif_beats(run: Run, explore_s: float = 4.0, beat_s: float = 4.0) -> list[GifBeat]:
    """The highlights cut: explore, blocked and resolved, slip corrected, refusal repaired (each
    present in the log)."""
    out = []
    first_goal = next((t["t0"] for t in run.tools if t["name"] in ("nav_goto_pose", "nav_goto_place") and t["ok"]), None)
    if first_goal is not None:
        out.append(GifBeat("explore", first_goal, 8.0, explore_s))
    td = run.first("prop_drop")
    if td is not None:
        out.append(GifBeat("blocked, resolved", td - 1.0, 2.0, beat_s))
    ts = run.first("slip_start")
    if ts is not None:
        out.append(GifBeat("slip corrected", ts - 1.0, 2.0, beat_s))
    # The brief's unreachable goal (inside an obstacle): the first `occupied` refusal once the
    # mission is under way; the room-to-turn refusals of exploration are not this beat.
    t_mission = run.first("mission_leg")
    tr = next((e["t"] for e in run.events if e["kind"] == "refusal" and e["data"]["refusal"]["reason"] == "occupied"
               and (t_mission is None or e["t"] >= t_mission)), None)
    if tr is not None:
        out.append(GifBeat("refusal repaired", tr - 1.0, 2.0, beat_s))
    return sorted(out, key=lambda b: b.t0)


def gif_frame_count(beats: Sequence[GifBeat], fps: int = GIF_FPS) -> int:
    return sum(int(round(b.video_s * fps)) for b in beats)


# ----------------------------------------------------------------------------- the chase camera


def chase_targets(poses: np.ndarray, back: float, up: float, lift: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Desired camera positions and look-at targets behind and above each `(x, y, yaw)`."""
    x, y, th = poses[:, 0], poses[:, 1], poses[:, 2]
    target = np.stack([x, y, np.full_like(x, lift)], 1)
    eye = np.stack([x - back * np.cos(th), y - back * np.sin(th), np.full_like(x, up)], 1)
    return eye, target


def damp(xs: np.ndarray, dt: float, tau: float = 0.8) -> np.ndarray:
    """A critically damped follower over a sequence (a function of the sequence alone)."""
    w = 2.0 / tau
    out = np.empty_like(xs)
    p, v = xs[0].copy(), np.zeros_like(xs[0])
    for i, target in enumerate(xs):
        a = w * w * (target - p) - 2 * w * v
        v = v + a * dt
        p = p + v * dt
        out[i] = p
    return out


def clamp_eye(eye: np.ndarray, target: np.ndarray, blocked, steps: int = 12) -> np.ndarray:
    """Pull the camera toward its target (and up) while the line of sight crosses `blocked(x, y)`
    (ground-truth obstacle or outside the capture), by bisection."""

    def clear(e: np.ndarray) -> bool:
        for s in np.linspace(0.0, 1.0, 24):
            p = e + s * (target - e)
            if p[2] < 1.2 and blocked(p[0], p[1]):
                return False
        return True

    if clear(eye):
        return eye
    lo, hi = 0.0, 1.0  # fraction of the way to the target
    for _ in range(steps):
        mid = (lo + hi) / 2
        e = eye + mid * (target - eye)
        e[2] = max(eye[2], 1.2 + mid)
        if clear(e):
            hi = mid
        else:
            lo = mid
    e = eye + hi * (target - eye)
    e[2] = max(eye[2], 1.2 + hi)
    return e


# ----------------------------------------------------------------------------- captions and the scrub


NARRATE_HOLD_S = 12.0  # a narrated line stays in the caption bar this long
GIF_NARRATE_HOLD_S = 10.0
CARD_HOLD_S = 8.0  # a blocked card
REFUSAL_HOLD_S = 6.0  # a refusal card


def blocked_card(report: dict[str, Any], choice: Optional[str]) -> dict[str, Any]:
    return {"title": f"blocked: {report['cause']}", "lines": [f"options: {', '.join(report['options'])}"]
            + ([f"chosen: {choice}"] if choice is not None else [])}


def refusal_card(refusal: dict[str, Any]) -> dict[str, Any]:
    return {"title": f"refused: {refusal['reason']}", "lines": [f"hint: {refusal.get('nearest_free')}"]}


def caption_at(run: Run, t: float) -> tuple[str, list[tuple[str, bool]], Optional[dict[str, Any]]]:
    """The caption bar at sim time `t`: the narrated line, the last four tool calls, the card."""
    from .panels import call_text

    calls = [(call_text(r["name"], r["args"]), r["ok"]) for r in run.tools if r["t0"] <= t][-4:]
    nar = run.latest(run.narrates, t)
    card = None
    blk = next((e for e in reversed(run.events)
                if e["kind"] == "blocked_raised" and e["t"] <= t <= e["t"] + CARD_HOLD_S), None)
    if blk and blk["data"]["report"]:
        res = next((e for e in run.events if e["kind"] == "blocked_resolved" and e["t"] >= blk["t"]), None)
        card = blocked_card(blk["data"]["report"], res["data"]["choice"] if res and res["t"] <= t else None)
    ref = next((e for e in reversed(run.events)
                if e["kind"] == "refusal" and e["t"] <= t <= e["t"] + REFUSAL_HOLD_S), None)
    if ref and card is None:
        card = refusal_card(ref["data"]["refusal"])
    return (nar["text"] if nar and t - nar["t"] < NARRATE_HOLD_S else ""), calls, card


def gif_caption(run: Run, t: float) -> str:
    nar = run.latest(run.narrates, t)
    if nar and t - nar["t"] < GIF_NARRATE_HOLD_S:
        return nar["text"]
    # A tool name means nothing to a viewer: the last narrated line stays up until the next.
    return nar["text"] if nar else ""


def place_labels(run: Run, t: float) -> dict[str, Any]:
    """The places the nav panel labels at `t` (name -> pose)."""
    pl = run.latest(run.places, t)
    return pl["places"] if pl else {}


def barrier_length_at(run: Run, t: float) -> Optional[float]:
    """The length of the barrier dropped at or before `t`, None before any barrier drop: the
    replay sizes the barrier from this, as the live model was."""
    out = None
    for e in run.events:
        if e["t"] > t:
            break
        if e["kind"] == "prop_drop" and e["data"].get("kind") != "box" and e["data"].get("length") is not None:
            out = float(e["data"]["length"])
    return out


def opening_card() -> tuple[str, list[str]]:
    return "an agent drives through the nav_rs guard", ["map built live from the range scan"]


def closing_card(run: Run, credits: Sequence[str]) -> tuple[str, list[str]]:
    counters = (run.end or {"counters": {}})["counters"]
    v = counters.get("verdicts", {})
    return "every twist passed the guard", [
        f"{v.get('admit', 0)} admitted, {v.get('slowed', 0) + v.get('limited', 0)} slowed or limited, "
        f"{v.get('stopped', 0)} stopped, {counters.get('contacts', 0)} contacts", *credits]


def frame_strings(run: Run, credits: Sequence[str] = ()) -> list[str]:
    """Every string a frame or a GIF caption can draw, built by the same functions the frames
    use: tool calls, narrated lines, every card a blocked report or a refusal can show (with
    and without its choice), place labels, the opening and closing cards with the credits, and
    the tool replies (they reach the transcript)."""
    from .panels import call_text

    out = [call_text(r["name"], r["args"]) for r in run.tools]
    out += [r["name"] for r in run.tools]
    out += [str(r["reply"]) for r in run.tools]
    out += [n["text"] for n in run.narrates]
    for e in run.events:
        if e["kind"] == "blocked_raised" and e["data"].get("report"):
            res = next((x for x in run.events if x["kind"] == "blocked_resolved" and x["t"] >= e["t"]), None)
            for choice in (None, res["data"]["choice"] if res else None):
                c = blocked_card(e["data"]["report"], choice)
                out += [c["title"], *c["lines"]]
        elif e["kind"] == "refusal":
            c = refusal_card(e["data"]["refusal"])
            out += [c["title"], *c["lines"]]
    for pl in run.places:
        out += list(pl["places"])
    for title, lines in (opening_card(), closing_card(run, credits)):
        out += [title, *lines]
    return out


TRANSCRIPT_DROP = ("thinking", "usage", "model_usage", "total_cost_usd")


def transcript_lines(src: Path, redact: Optional[dict[str, str]] = None, reply_cut: int = 400) -> tuple[list[str], int]:
    """The lines of the committed transcript (thinking dropped, tool replies cut, redacted) and
    the number of replacements the redaction made."""
    lines, n = [], 0
    if not src.exists():
        return lines, n
    # The agent's transcript keeps its calls but not the stack's replies: each call gets its reply
    # from the run log (the n-th call of a tool is the n-th logged call of it). Empty tool-result
    # turns, the thinking and the token usage and cost are left out.
    log_path = src.parent / "log.jsonl"
    replies: dict[str, list[str]] = {}
    if log_path.exists():
        for rec in logmod.read(log_path):
            if rec.get("type") == "tool":
                replies.setdefault(rec["name"], []).append(("" if rec.get("ok") else "error: ") + str(rec["reply"]))
    for r in logmod.read(src):
        r = {k: v for k, v in r.items() if k not in TRANSCRIPT_DROP}
        if r.get("k") == "user" and not r.get("text") and not r.get("tool_uses"):
            continue
        for u in r.get("tool_uses") or []:
            name = str(u.get("name", "")).removeprefix("mcp__sim__")
            queue = replies.get(name)
            if queue:
                u["reply"] = logmod.cut(queue.pop(0), reply_cut)
        if isinstance(r.get("tool_result"), str):
            r["tool_result"] = logmod.cut(r["tool_result"], reply_cut)
        if redact:  # on the decoded strings and keys: a replacement cannot break the JSON
            r, c = redact_tree(r, redact, keys=True)
            n += c
        lines.append(json.dumps(r, separators=(",", ":")))
    return lines, n


def _strings_of(line: str) -> list[str]:
    """Every string inside a JSON line, decoded (so an escaped character cannot hide a match)."""
    try:
        obj = json.loads(line)
    except ValueError:
        return []
    out: list[str] = []

    def walk(o: Any) -> None:
        if isinstance(o, str):
            out.append(o)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, dict):
            for k, v in o.items():
                out.append(str(k))
                walk(v)

    walk(obj)
    return out


def credits_of(run_dir: Path, redact: Optional[dict[str, str]] = None) -> tuple[list[str], int]:
    p = run_dir / "render.json"
    credits = json.loads(p.read_text(encoding="utf-8")).get("credits", []) if p.exists() else []
    if not redact:
        return list(credits), 0
    out, n = redact_tree(list(credits), redact)
    return out, n


def scrub_check(run_dir: Path, redact: Optional[dict[str, str]] = None,
                pats: Optional[list] = None) -> tuple[list[tuple[str, str]], int]:
    """Disclosure hits over every string the frames can draw and every line of the committed
    transcript, both as they will be written (after `redact`), and how many replacements the
    redaction made. `pats` defaults to the repository's patterns."""
    run = Run.load(run_dir / "log.jsonl", redact)
    credits, nc = credits_of(run_dir, redact)
    lines, nt = transcript_lines(run_dir / "transcript.jsonl", redact)
    texts = frame_strings(run, credits) + lines
    for line in lines:
        texts += _strings_of(line)
    return scrub.scrub_problems(texts, pats), run.redactions + nc + nt


def scrubbed_transcript(src: Path, dst: Path, redact: Optional[dict[str, str]] = None, reply_cut: int = 400) -> None:
    """The committed copy of a transcript: the lines `transcript_lines` gives, the ones the scrub
    check saw."""
    lines, _ = transcript_lines(src, redact, reply_cut)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- rendering (GPU host)


class Replayer:  # pragma: no cover - needs mujoco, gsplat, Pillow
    def __init__(self, run_dir: Path, redact: Optional[dict[str, str]] = None):
        import mujoco

        from . import splat, world as world_mod

        self.dir = run_dir
        self.redact = redact
        self.run = Run.load(run_dir / "log.jsonl", redact)
        cfg = json.loads((run_dir / "render.json").read_text(encoding="utf-8"))
        self.cfg = cfg
        self.credits, _ = credits_of(run_dir, redact)
        self.model = mujoco.MjModel.from_xml_path(str(run_dir / "model.xml"))
        self.model.vis.global_.fovy = CHASE_FOVY  # the free (chase) camera, as the splat's
        self.data = mujoco.MjData(self.model)
        g = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "prop_barrier_geom")
        self.barrier = (g, self.model.geom_size[g].copy()) if g >= 0 else None
        self.world = world_mod.load(Path(cfg["world_dir"]))
        self.splat = splat.SplatRenderer(cfg["splat"], self.world.transform, cfg.get("rasterize_mode", "antialiased"))
        self.chase_view = splat.MujocoView(self.model, 896, 504)
        self.robot_view = splat.MujocoView(self.model, 384, 216)
        h = self.run.header
        self.footprint = h["params"]["footprint"]
        self.camera_name = h["params"]["camera"]
        poses = np.array([t["true"] for t in self.run.ticks])
        eye, tgt = chase_targets(poses, h["params"]["chase_back_m"], h["params"]["chase_up_m"])
        dt = h["dt_nav"]
        self.eye, self.tgt = damp(eye, dt), damp(tgt, dt)
        labels, spec = self.world.labels, self.world.spec

        def blocked(x: float, y: float) -> bool:
            ix, iy = int((x - spec.origin[0]) / spec.res), int((y - spec.origin[1]) / spec.res)
            return not (0 <= ix < spec.width and 0 <= iy < spec.height) or labels[iy, ix] != 1

        self.blocked = blocked
        self._bands: dict[int, np.ndarray] = {}

    def views(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        import mujoco

        from . import compose, splat

        tick = self.run.tick_at(t)
        if self.barrier is not None:  # sized as the live model was at `t` (set on every call)
            g, size0 = self.barrier
            size = size0.copy()
            length = barrier_length_at(self.run, t)
            if length is not None:
                size[0] = length / 2.0
            self.model.geom_size[g] = size
            self.model.geom_rbound[g] = float(np.linalg.norm(size))
        self.data.qpos[:] = tick["qpos"]
        mujoco.mj_forward(self.model, self.data)
        i = self.run.ticks.index(tick)
        eye = clamp_eye(self.eye[i].copy(), self.tgt[i], self.blocked)
        out = []
        for view, cam_fn in ((self.chase_view, lambda: splat.free_camera(eye, self.tgt[i], CHASE_FOVY, 896, 504)),
                             (self.robot_view, None)):
            if cam_fn is not None:
                mj_cam, cam = cam_fn()
            else:
                mj_cam = self.camera_name
                cam = splat.robot_camera(self.model, self.data, self.camera_name, 384, 216)
            rgb_s, depth_s, alpha = self.splat.render(cam)
            rgb_m, depth_m, mask = view.render(self.data, mj_cam)
            fp = self.footprint
            a = fp.get("radius_m") or (fp["x_max_m"] - fp["x_min_m"]) / 2
            b = fp.get("radius_m") or (fp["y_max_m"] - fp["y_min_m"]) / 2
            x, y, th = tick["true"]
            shade = compose.shadow_weight(cam, depth_s, [(x, y, a, b, th)])
            out.append(compose.to_u8(compose.composite(rgb_s, depth_s, alpha, rgb_m, depth_m, mask, shade)))
        return out[0], out[1]

    def nav_panel(self, t: float) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
        from . import topdown

        run = self.run
        tick = run.tick_at(t)
        m = run.latest(run.maps, t) or run.maps[0]
        if m["rev"] not in self._bands:
            data = logmod.decode_grid(m["data"], m["w"], m["h"])
            self._bands[m["rev"]] = (data, topdown.cost_bands(data, m["res"], 0.6))
        data, bands = self._bands[m["rev"]]
        p = run.latest(run.paths, t)
        z = run.latest(run.zones, t)
        trail = [k["est"][:2] for k in run.ticks if k["t"] <= t][::10]
        ref = next((e for e in reversed(run.events) if e["kind"] == "refusal" and e["t"] <= t <= e["t"] + 8.0), None)
        st = topdown.PanelState(
            data, m["res"], tuple(m["origin"]), tuple(tick["est"]), self.footprint, tick["verdict"],
            tuple(tick["odom_only"]), np.asarray(p["pts"]) if p and p["pts"] else None,
            tuple(p["goal"]) if p and p["goal"] else None, trail, z["speed"] if z else (), z["keepouts"] if z else (),
            place_labels(run, t), tuple(ref["data"]["goal"][:2]) if ref else None,
            tuple(ref["data"]["refusal"]["nearest_free"]) if ref and ref["data"]["refusal"].get("nearest_free") else None,
            bands=bands)
        idx = topdown.draw(st)
        cv = topdown.Canvas(384, 288, tick["est"], 8.0)
        labels = [(*(float(v) for v in cv.to_px(q[0], q[1])), name) for name, q in st.places.items()]
        return topdown.to_rgb(idx), labels

    def frame(self, t: float, speed: float) -> np.ndarray:
        from . import panels

        run = self.run
        chase, robot = self.views(t)
        nav, labels = self.nav_panel(t)
        tick = run.tick_at(t)
        narration, calls, card = caption_at(run, t)
        slip = any(e["kind"] == "slip_start" and e["t"] <= t <= e["t"] + 2.0 for e in run.events)
        st = panels.Status(tick["state"], tick["verdict"], tick["reason"], tick["cmd"][0],
                           run.header["params"]["limits"]["v_max"], tick["speed_cap"], tick["loc"]["q"], t, speed,
                           slip=slip)
        cap = panels.Caption(narration, calls, card)
        return panels.frame(chase, robot, nav, cap, st, labels)


def render(run_dir: Path, out_dir: Path, name: str, check_det: bool = False,
           redact: Optional[dict[str, str]] = None) -> dict[str, Any]:  # pragma: no cover
    from PIL import Image

    from . import panels

    rp = Replayer(run_dir, redact)
    segs = speed_map(rp.run)
    # Before anything is written: a take that does not render the same twice publishes nothing.
    determinism = check_determinism(rp, segs) if check_det else None
    frames_dir = fresh_frames(run_dir / "frames")
    k = 0
    opening = panels.card(*opening_card())
    closing = panels.card(*closing_card(rp.run, rp.credits))
    for img, secs in ((opening, OPEN_S),):
        for _ in range(int(secs * FPS)):
            Image.fromarray(img).save(frames_dir / f"{k:06d}.png")
            k += 1
    for t, speed, _ in frame_times(segs):
        Image.fromarray(rp.frame(t, speed)).save(frames_dir / f"{k:06d}.png")
        k += 1
    for _ in range(int(CLOSE_S * FPS)):
        Image.fromarray(closing).save(frames_dir / f"{k:06d}.png")
        k += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / f"agentic-{name}.mp4"
    mp4_size = encode.mp4(str(frames_dir / "%06d.png"), mp4_path, FPS, k / FPS)
    gif_path = out_dir / f"agentic-{name}.gif"
    gif_frames = run_dir / "gif_frames"

    def enc(s: encode.GifSettings) -> int:
        fresh_frames(gif_frames)
        n = 0
        for beat in gif_beats(rp.run, explore_s=s.explore_s):
            m = int(round(beat.video_s * s.fps))
            for j in range(m):
                t = beat.t0 + j * beat.speed / s.fps
                chase, _ = rp.views(t)
                nav, _ = rp.nav_panel(t)
                text = beat.title if j < TITLE_CHIP_S * s.fps else gif_caption(rp.run, t)
                Image.fromarray(panels.gif_frame(chase, nav, text, s.width, int(s.width * 9 / 16))).save(
                    gif_frames / f"{n:06d}.png")
                n += 1
        return encode.gif(str(gif_frames / "%06d.png"), gif_path, s, s.fps)

    settings, gif_size, tried = encode.fit_gif(enc)
    media = {"mp4_bytes": mp4_size, "gif_bytes": gif_size, "gif_settings": settings.__dict__,
             "gif_tried": [(s.__dict__, n) for s, n in tried], "frames": k, "video_s": k / FPS,
             "segments": [s.__dict__ for s in segs]}
    if determinism is not None:
        media["determinism"] = determinism
    (run_dir / "media.json").write_text(json.dumps(media, indent=1), encoding="utf-8")
    return media


def fresh_frames(d: Path) -> Path:
    """`d`, made if missing, with no frame left in it from an earlier render: the encoders read
    every numbered PNG there, so a longer earlier take's tail would end up in this one's video."""
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.png"):
        f.unlink()
    return d


def frames_agree(a: Sequence[np.ndarray], b: Sequence[np.ndarray], c: Sequence[np.ndarray]) -> dict[str, Any]:
    """The determinism rule over the same frames rendered twice in one process (`a`, `b`) and once
    in a fresh one (`c`): every frame identical, else every frame of `b` and of `c` at least
    50 dB PSNR from `a`'s and at most 2/255 off in any channel. Which rule held; raises when
    neither does."""
    n = len(a)
    if not len(b) == len(c) == n:
        raise RuntimeError(f"frames differ: {n}, {len(b)} and {len(c)} rendered")
    pairs = [(i, x, y) for i, x in enumerate(a) for y in (b[i], c[i])]
    for i, x, y in pairs:
        if x.shape != y.shape:
            raise RuntimeError(f"frames differ: frame {i} is {y.shape}, not {x.shape}")
    if all(np.array_equal(x, y) for _, x, y in pairs):
        return {"rule": "identical", "frames": n}
    worst_psnr, worst_diff = math.inf, 0
    for _, x, y in pairs:
        d = np.abs(x.astype(int) - y.astype(int))
        mse = float((d ** 2).mean())
        if mse > 0:
            worst_psnr = min(worst_psnr, 10 * math.log10(255 ** 2 / mse))
        worst_diff = max(worst_diff, int(d.max()))
    if not (worst_psnr >= 50.0 and worst_diff <= 2):
        raise RuntimeError(f"frames differ: PSNR {worst_psnr:.1f} dB, max diff {worst_diff}")
    # Some pair differs, so the worst PSNR is finite (JSON has no infinity).
    return {"rule": "psnr", "psnr_db": round(worst_psnr, 2), "max_diff": worst_diff, "frames": n}


def check_determinism(rp: "Replayer", segs, n: int = 24) -> dict[str, Any]:  # pragma: no cover
    """24 evenly spaced frames rendered twice here and once in a fresh process, judged by
    `frames_agree`. The fresh process's frames come back through a temporary folder outside the
    tree."""
    import os
    import subprocess
    import sys
    import tempfile

    times = frame_times(segs)
    pick = [times[int(i)] for i in np.linspace(0, len(times) - 1, n)]
    a = [rp.frame(t, s) for t, s, _ in pick]
    b = [rp.frame(t, s) for t, s, _ in pick]
    with tempfile.TemporaryDirectory(prefix="agentic-det-") as tmp:
        cmd = [sys.executable, "-B", "-m", "agentic_sim.render", "--run", str(rp.dir), "--hash-frames",
               json.dumps([[t, s] for t, s, _ in pick]), "--frames-out", tmp]
        if rp.redact:  # the fresh process renders the same redacted text
            cmd += ["--redact-json", json.dumps(rp.redact)]
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}  # no bytecode caches in the tree
        subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        c = [np.load(Path(tmp) / f"{i:06d}.npy") for i in range(len(pick))]
    return frames_agree(a, b, c)


def output_dir(header: dict[str, Any], requested: Path, run_dir: Path) -> Path:
    """Where a render of the take with this log `header` writes: the `requested` folder only when
    the header says every asset the take used is publishable (missing counts as not), else
    `run_dir/media`, so nothing made from an unpublishable asset lands in the published tree."""
    return Path(requested) if header.get("publishable") is True else Path(run_dir) / "media"


def main(argv: Optional[list[str]] = None) -> int:  # pragma: no cover - GPU host
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--name", default=None, help="media name: go2w, reachy or companion (default: the robot)")
    ap.add_argument("--scrub-check", action="store_true")
    ap.add_argument("--redact", type=Path, default=None, help="a TOML table of text -> neutral token")
    ap.add_argument("--check-determinism", action="store_true")
    ap.add_argument("--hash-frames", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--frames-out", default=None, type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--redact-json", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    redact = None
    if a.redact_json:
        redact = {str(k): str(v) for k, v in json.loads(a.redact_json).items()}
    elif a.redact:
        from .fetch_assets import tomllib

        with open(a.redact, "rb") as f:
            redact = {str(k): str(v) for k, v in tomllib.load(f).items()}
    if a.hash_frames:
        rp = Replayer(a.run, redact)
        hs = []
        for i, (t, s) in enumerate(json.loads(a.hash_frames)):
            img = rp.frame(t, s)
            hs.append(hashlib.sha256(img.tobytes()).hexdigest())
            if a.frames_out is not None:  # for the parent's PSNR check
                np.save(a.frames_out / f"{i:06d}.npy", img)
        print(json.dumps({"hashes": hs}))
        return 0
    hits, n = scrub_check(a.run, redact)
    print(f"scrub: {len(hits)} hit(s), {n} redaction(s)")
    for cls, text in hits:
        print(f"  {cls}: {text}")
    if hits:
        print("nothing written: re-run the take or pass --redact")
        return 1
    if a.scrub_check:
        return 0
    if a.out is None:
        ap.error("--out is needed to render")
    header = Run.load(a.run / "log.jsonl").header
    out = output_dir(header, a.out, a.run)
    if out != a.out:
        print("an asset of this take is not publishable: rendering into the run directory only")
    a.out = out
    name = a.name or header["robot"]
    media = render(a.run, a.out, name, a.check_determinism, redact)
    media["redactions"] = n
    (a.run / "media.json").write_text(json.dumps(media, indent=1), encoding="utf-8")
    src = a.run / "transcript.jsonl"
    if src.exists():
        scrubbed_transcript(src, a.out / f"agentic-{name}.transcript.jsonl", redact)
    print(json.dumps({k: media[k] for k in ("mp4_bytes", "gif_bytes", "video_s")}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
