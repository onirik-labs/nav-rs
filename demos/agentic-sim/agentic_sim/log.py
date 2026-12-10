"""The run log: `<run>/log.jsonl`, one JSON object per line, `schema: 1`.

Sim time `t` in seconds everywhere; no wall-clock field, no session id, no path. Numbers are
rounded to 5 decimals (qpos to 6). `render.py` replays a run from this file alone.

Record types and their required fields are in `REQUIRED`. A `map` record (the live map, zlib +
base64 of the int8 grid) is written at most once per second of sim time, and always before a
`tool` record whose reply read the map.
"""

from __future__ import annotations

import base64
import json
import math
import zlib
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import numpy as np

SCHEMA = 1

REQUIRED: dict[str, tuple[str, ...]] = {
    "header": ("schema", "robot", "scene", "seed", "nav_rs", "params", "assets", "world", "dt_phys",
               "dt_nav", "nq", "qpos0", "cameras", "caps"),
    "tick": ("i", "t", "qpos", "true", "est", "odom_only", "asked", "cmd", "verdict", "reason", "speed_cap",
             "state", "abort", "owner", "loc", "scan", "path_rev", "map_rev", "zone_rev", "replanned",
             "contact_obstacle", "fell_back", "look"),
    "path": ("rev", "t", "pts", "goal"),
    "map": ("rev", "t", "w", "h", "res", "origin", "data"),
    "zones": ("rev", "t", "speed", "keepouts"),
    "places": ("t", "places"),
    "rollouts": ("i", "t", "rollouts", "best"),
    "tool": ("seq", "t0", "t1", "name", "args", "ok", "reply", "image"),
    "event": ("t", "kind", "data"),
    "narrate": ("t", "seq", "text"),
    "end": ("t", "ticks", "counters"),
}
EVENT_KINDS = ("prop_drop", "prop_seen", "prop_lifted", "slip_start", "slip_end", "blocked_raised", "blocked_resolved", "refusal",
               "loc_lost", "mission_leg", "gesture", "health_abort", "moved_straight")
# Field names that would carry a wall clock or a host identity: refused anywhere in a record.
FORBIDDEN_KEYS = ("time", "timestamp", "wall", "wallclock", "date", "datetime", "session_id", "host",
                  "hostname", "user", "cwd", "path_abs")
TOOL_REPLY_MAX = 4000
CUT_MARK = " [cut]"
MAP_READERS = ("map_view", "frontiers", "plan_path", "preview_goal", "is_route_clear", "nearest_free",
               "nav_goto_pose", "nav_goto_place", "mission_start", "places_set")


def rnd(v: Any, nd: int = 5) -> Any:
    """`v` with every float rounded to `nd` decimals (non-finite floats become `None`)."""
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return round(f, nd) if math.isfinite(f) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.ndarray):
        return rnd(v.tolist(), nd)
    if isinstance(v, dict):
        return {str(k): rnd(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [rnd(x, nd) for x in v]
    return v


def encode_grid(data: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(np.ascontiguousarray(data, dtype=np.int8).tobytes(), 6)).decode()


def decode_grid(s: str, w: int, h: int) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(s)), dtype=np.int8).reshape(h, w).copy()


def cut(text: str, limit: int = TOOL_REPLY_MAX) -> str:
    return text if len(text) <= limit else text[: limit - len(CUT_MARK)] + CUT_MARK


class LogWriter:
    """Appends records to a JSONL file. `flush_every` lines are buffered, except that a tool
    record is on disk once written: the agent, another process, reads the last one's `seq`."""

    def __init__(self, path: Path | str, flush_every: int = 200):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w", encoding="utf-8")
        self.flush_every = flush_every
        self.n = 0
        self.last_map_t: Optional[float] = None
        self.last_map_rev: Optional[int] = None

    def write(self, rec: dict[str, Any]) -> None:
        kind = rec.get("type")
        if kind not in REQUIRED:
            raise ValueError(f"unknown record type {kind!r}")
        missing = [k for k in REQUIRED[kind] if k not in rec]
        if missing:
            raise ValueError(f"{kind} record lacks {missing}")
        nd = 5
        out = {k: (rnd(v, 6) if k in ("qpos", "qpos0") else rnd(v, nd)) for k, v in rec.items()}
        self.f.write(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
        self.n += 1
        if kind == "tool" or self.n % self.flush_every == 0:
            self.f.flush()

    def map_due(self, t: float, rev: int, force: bool = False) -> bool:
        """A map record is due: the revision changed and a second passed (or `force`, before a
        tool that read the map)."""
        if rev == self.last_map_rev:
            return False
        return force or self.last_map_t is None or t - self.last_map_t >= 1.0

    def write_map(self, t: float, rev: int, data: np.ndarray, res: float, origin) -> None:
        h, w = data.shape
        self.write({"type": "map", "rev": rev, "t": t, "w": w, "h": h, "res": res, "origin": list(origin),
                    "data": encode_grid(data)})
        self.last_map_t, self.last_map_rev = t, rev

    def close(self) -> None:
        self.f.flush()
        self.f.close()


def read(path: Path | str) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _keys(obj: Any) -> Iterable[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def validate(records: list[dict[str, Any]]) -> list[str]:
    """Problems with a log, empty when it is well formed: the header first, required fields,
    no wall-clock key, sim time never decreasing across ticks, a map record before every tool
    record that read the map (once any map revision exists)."""
    problems: list[str] = []
    if not records or records[0].get("type") != "header":
        problems.append("the first record is not the header")
    elif records[0].get("schema") != SCHEMA:
        problems.append(f"schema {records[0].get('schema')} is not {SCHEMA}")
    last_t = -math.inf
    map_seen = False
    map_rev_at_tick: Optional[int] = None
    for i, r in enumerate(records):
        kind = r.get("type")
        if kind not in REQUIRED:
            problems.append(f"line {i + 1}: unknown type {kind!r}")
            continue
        missing = [k for k in REQUIRED[kind] if k not in r]
        if missing:
            problems.append(f"line {i + 1}: {kind} lacks {missing}")
        bad = [k for k in _keys(r) if k.lower() in FORBIDDEN_KEYS]
        if bad:
            problems.append(f"line {i + 1}: forbidden key(s) {bad}")
        if kind == "tick":
            if r["t"] < last_t:
                problems.append(f"line {i + 1}: time ran back")
            last_t = r["t"]
            map_rev_at_tick = r.get("map_rev")
        elif kind == "map":
            map_seen = True
        elif kind == "event" and r.get("kind") not in EVENT_KINDS:
            problems.append(f"line {i + 1}: unknown event kind {r.get('kind')!r}")
        elif kind == "tool" and r.get("name") in MAP_READERS and map_rev_at_tick and not map_seen:
            problems.append(f"line {i + 1}: tool {r['name']} read the map before any map record")
    return problems
