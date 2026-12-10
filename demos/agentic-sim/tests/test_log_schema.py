"""The run log: writer and reader round trip, required fields per record type, no wall-clock
field, the map record ahead of any tool that read the map. Pure Python."""

import json

import numpy as np
import pytest
from conftest import fake_session

from agentic_sim import log as logmod
from agentic_sim.tools import Toolbox

HEADER = {"type": "header", "schema": 1, "robot": "unicycle", "scene": "toy", "seed": 1, "nav_rs": "x",
          "params": {}, "assets": [], "world": {}, "dt_phys": 0.002, "dt_nav": 0.05, "nq": 3,
          "qpos0": [0.0, 0.0, 0.0], "cameras": {}, "caps": {}}


def tick(i, t, map_rev=0):
    return {"type": "tick", "i": i, "t": t, "qpos": [0.1234567891, 0.0, 0.0], "true": [0, 0, 0], "est": [0, 0, 0],
            "odom_only": [0, 0, 0], "asked": [0.1, 0], "cmd": [0.1, 0], "verdict": "admit", "reason": None,
            "speed_cap": None, "state": "following", "abort": None, "owner": "nav",
            "loc": {"q": "tracking", "ok": True, "corr": [0, 0, 0]}, "scan": False, "path_rev": 1,
            "map_rev": map_rev, "zone_rev": 0, "replanned": False, "contact_obstacle": False, "fell_back": False,
            "look": [0, 0]}


def tool(seq, t, name="map_view"):
    return {"type": "tool", "seq": seq, "t0": t, "t1": t, "name": name, "args": {}, "ok": True, "reply": "{}",
            "image": None}


def test_round_trip_rounds_and_validates(tmp_path):
    w = logmod.LogWriter(tmp_path / "log.jsonl")
    w.write(HEADER)
    w.write(tick(0, 0.05, map_rev=1))
    grid = np.array([[-128, 0], [40, -20]], dtype=np.int8)
    assert w.map_due(0.05, 1)
    w.write_map(0.05, 1, grid, 0.05, (-1.0, -2.0))
    assert not w.map_due(0.5, 1), "same revision: no new record"
    assert not w.map_due(0.5, 2), "a new revision waits for a second of sim time"
    assert w.map_due(0.5, 2, force=True), "unless a tool is about to read it"
    w.write(tool(1, 0.05))
    w.write({"type": "event", "t": 0.05, "kind": "refusal", "data": {"reason": "occupied"}})
    w.write({"type": "end", "t": 0.1, "ticks": 1, "counters": {"contacts": 0}})
    w.close()
    recs = list(logmod.read(tmp_path / "log.jsonl"))
    assert [r["type"] for r in recs] == ["header", "tick", "map", "tool", "event", "end"]
    assert logmod.validate(recs) == []
    assert recs[1]["qpos"][0] == 0.123457, "qpos keeps 6 decimals"
    m = recs[2]
    assert (logmod.decode_grid(m["data"], m["w"], m["h"]) == grid).all()


def test_a_tool_record_is_on_disk_for_the_agent_at_once(tmp_path):
    """The agent, another process, reads the last tool `seq` from the file for its transcript: a
    tool record does not wait in the writer's buffer for `flush_every` lines."""
    from agentic_sim import agent

    w = logmod.LogWriter(tmp_path / "log.jsonl")
    w.write(HEADER)
    w.write(tick(0, 0.05))
    w.write(tool(7, 0.05))
    assert agent.last_tool_seq(tmp_path)() == 7
    w.close()


def test_writer_refuses_unknown_types_and_missing_fields(tmp_path):
    w = logmod.LogWriter(tmp_path / "log.jsonl")
    with pytest.raises(ValueError):
        w.write({"type": "chat"})
    bad = tick(0, 0.0)
    del bad["verdict"]
    with pytest.raises(ValueError, match="verdict"):
        w.write(bad)
    w.close()


def test_non_finite_numbers_become_null(tmp_path):
    w = logmod.LogWriter(tmp_path / "log.jsonl")
    w.write(HEADER)
    w.write({"type": "event", "t": 1.0, "kind": "gesture", "data": {"x": float("nan"), "y": float("inf")}})
    w.close()
    rec = list(logmod.read(tmp_path / "log.jsonl"))[1]
    assert rec["data"] == {"x": None, "y": None}


def test_validate_flags_clock_keys_time_reversal_and_unread_map():
    recs = [dict(HEADER), tick(0, 1.0, map_rev=1), tool(1, 1.0, "frontiers")]
    assert any("before any map record" in p for p in logmod.validate(recs))
    recs = [dict(HEADER), tick(0, 1.0), tick(1, 0.5)]
    assert any("time ran back" in p for p in logmod.validate(recs))
    hdr = dict(HEADER, world={"timestamp": 3})
    assert any("forbidden" in p for p in logmod.validate([hdr]))
    assert logmod.validate([tick(0, 0.0)])[0].startswith("the first record")
    ev = {"type": "event", "t": 0.0, "kind": "teleport", "data": {}}
    assert any("unknown event kind" in p for p in logmod.validate([dict(HEADER), ev]))


def test_cut_marks_long_replies():
    s = "x" * (logmod.TOOL_REPLY_MAX + 50)
    c = logmod.cut(s)
    assert len(c) == logmod.TOOL_REPLY_MAX and c.endswith(logmod.CUT_MARK)
    assert logmod.cut("short") == "short"


def test_a_session_log_is_well_formed_and_carries_no_clock(tmp_path):
    s, _, _ = fake_session(tmp_path)
    tb = Toolbox(s, camera=None)
    assert tb.call("frontiers", {}).ok
    assert tb.call("nav_goto_pose", {"x": -1.0, "y": -2.0}).ok
    assert tb.call("step_sim", {"seconds": 3}).ok
    assert tb.call("map_view", {"radius_m": 1.0}).ok
    s.end_record()
    s.log.close()
    text = (tmp_path / "log.jsonl").read_text(encoding="utf-8")
    recs = [json.loads(line) for line in text.splitlines()]
    assert logmod.validate(recs) == []
    assert recs[-1]["type"] == "end"
    # every tool that read the map has a map record at or before it
    seen_map = False
    for r in recs:
        if r["type"] == "map":
            seen_map = True
        if r["type"] == "tool" and r["name"] in logmod.MAP_READERS:
            assert seen_map, r["name"]
