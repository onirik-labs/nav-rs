"""The tools over a fake session: every tool answers, refusals are typed, places, zones and the
mission go through, the log stays well formed. No nav_rs, no mujoco."""

import dataclasses
import json
import math
import re
import types

import numpy as np
import pytest
from conftest import FAKE_START, fake_session

from agentic_sim import log as logmod, script, tools
from agentic_sim.robots import lowlevel as ll
from agentic_sim.simloop import HealthAbort, Session
from agentic_sim.tools import Toolbox


def camera(width, height):
    return np.full((height, width, 3), 128, dtype=np.uint8)


def box(tmp_path, cam=True, max_cam=12):
    s, phys, nav = fake_session(tmp_path)
    return Toolbox(s, camera=camera if cam else None, encode=lambda img: b"\xff\xd8fake", max_camera_calls=max_cam), s


def j(reply):
    return json.loads(reply.text)


def test_tool_names_match_the_mirrored_surface():
    names = tools.tool_names()
    assert len(names) == len(set(names)) == 28
    for n in ("map_view", "robot_state", "nav_goto_pose", "step_sim", "places_set", "mission_start",
              "nav_blocked", "resolve_blocked", "speed_zones_set", "localization_status", "narrate"):
        assert n in names
    assert "places_add" not in names


def test_unknown_tool_and_argument_are_errors(tmp_path):
    tb, _ = box(tmp_path)
    assert not tb.call("fly", {}).ok
    r = tb.call("robot_state", {"bogus": 1})
    assert not r.ok and "unknown argument" in r.text
    r = tb.call("nav_goto_place", {})
    assert not r.ok and "required" in r.text


def test_goal_reached_and_logged(tmp_path):
    tb, s = box(tmp_path)
    r = tb.call("nav_goto_pose", {"x": -1.0, "y": -2.0})
    assert r.ok, r.text
    out = j(tb.call("step_sim", {"seconds": 10}))
    assert out["stopped_because"] == "goal_succeeded"
    assert out["contacts"] == 0
    p = j(tb.call("robot_state"))["pose"]
    assert math.hypot(p["x"] + 1.0, p["y"] + 2.0) < 0.15
    s.log.close()
    recs = list(logmod.read(tmp_path / "log.jsonl"))
    assert logmod.validate(recs) == []
    kinds = {r["type"] for r in recs}
    assert {"header", "tick", "tool", "map", "path"} <= kinds


def test_refusal_is_typed_with_a_hint(tmp_path):
    tb, s = box(tmp_path)
    r = tb.call("nav_goto_pose", {"x": 1.1, "y": 0.0})
    assert not r.ok
    out = j(r)
    assert out["accepted"] is False
    assert out["refusal"]["reason"] == "occupied"
    assert out["refusal"]["nearest_free"] is not None
    s.end_record()
    s.log.close()
    recs = list(logmod.read(tmp_path / "log.jsonl"))
    ev = [r for r in recs if r["type"] == "event"]
    assert any(e["kind"] == "refusal" for e in ev)
    end = next(r for r in recs if r["type"] == "end")
    assert end["counters"]["refusals"] == sum(e["kind"] == "refusal" for e in ev) == 1


def test_places_mission_and_zone(tmp_path):
    tb, s = box(tmp_path)
    assert tb.call("places_set", {"name": "shelf", "x": -1.0, "y": -2.0}).ok
    assert tb.call("places_set", {"name": "door", "x": -1.0, "y": -1.0}).ok
    assert not tb.call("places_set", {"name": "Bad Name!", "x": -1.0, "y": -1.0}).ok
    names = [p["name"] for p in j(tb.call("places_list"))["places"]]
    assert names == ["shelf", "door"] or sorted(names) == ["door", "shelf"]
    assert tb.call("speed_zones_set", {"zones": [{"polygon": [[-1.8, -2.4], [-0.6, -2.4], [-0.6, -1.6], [-1.8, -1.6]],
                                                  "v_max": 0.15}]}).ok
    r = tb.call("mission_start", {"legs": [{"place": "shelf", "dwell_s": 2.0}, {"place": "door", "dwell_s": 2.0}]})
    assert r.ok, r.text
    limited = 0
    for _ in range(10):
        out = j(tb.call("step_sim", {"seconds": 10}))
        limited += out["limited"]
        if out["stopped_because"] and out["stopped_because"].startswith("mission_"):
            break
    assert out["stopped_because"] == "mission_done"
    assert limited > 0
    ms = j(tb.call("mission_status"))
    assert (ms["phase"], ms["leg"]) == ("done", None), ms  # as the stack's: no leg once done


def test_a_sweep_that_turns_the_base_waits_for_the_mission(tmp_path):
    """On a fixed camera the sweep turns the base. A mission dwelling between legs holds no goal,
    but its next leg would cut the turn short: the sweep is refused, as move_straight is."""
    tb, s = box(tmp_path)
    assert not s.spec.has_pan
    r = tb.call("mission_start", {"legs": [{"x": -1.5, "y": -2.0, "dwell_s": 30.0}, {"x": -1.0, "y": -2.0}]})
    assert r.ok, r.text
    for _ in range(5):
        tb.call("step_sim", {"seconds": 2.0})
        if j(tb.call("mission_status"))["phase"] == "dwelling":
            break
    assert j(tb.call("mission_status"))["phase"] == "dwelling"
    r = tb.call("camera_sweep", {"views": 2})
    assert not r.ok and "mission_cancel" in r.text, r.text
    assert j(tb.call("mission_status"))["phase"] == "dwelling"


def test_camera_budget_and_images(tmp_path):
    tb, s = box(tmp_path, max_cam=2)
    r = tb.call("camera_image")
    assert r.ok and r.image is not None
    assert tb.call("camera_image").ok
    r = tb.call("camera_image")
    assert not r.ok and "budget" in r.text
    s.log.close()
    rec = [r for r in logmod.read(tmp_path / "log.jsonl") if r["type"] == "tool" and r["name"] == "camera_image"]
    assert rec[0]["image"]["file"].startswith("img/")
    assert (tmp_path / rec[0]["image"]["file"]).exists()


def test_no_camera_session(tmp_path):
    tb, _ = box(tmp_path, cam=False)
    r = tb.call("camera_image")
    assert not r.ok and "no camera" in r.text


def test_narrate_is_checked(tmp_path):
    tb, _ = box(tmp_path)
    assert tb.call("narrate", {"text": "heading to the doorway"}).ok
    assert not tb.call("narrate", {"text": "x" * 200}).ok


def test_every_tool_answers(tmp_path):
    """Each tool, with plausible arguments, returns a reply (ok or a readable refusal), never
    an exception."""
    tb, s = box(tmp_path)
    args = {
        "plan_path": {"x": -1.0, "y": -2.0}, "preview_goal": {"x": -1.0, "y": -2.0},
        "is_route_clear": {"x": -1.0, "y": -2.0}, "nearest_free": {"x": 1.1, "y": 0.0},
        "set_keepouts": {"circles": [{"x": 2.0, "y": 2.0, "r": 0.3}]}, "nav_goto_pose": {"x": -1.0, "y": -2.0},
        "nav_goto_place": {"name": "nowhere"}, "places_set": {"name": "spot"}, "places_remove": {"name": "spot"},
        "mission_start": {"legs": [{"x": -1.5, "y": -2.0}]}, "resolve_blocked": {"seq": 1, "choice": "wait"},
        "speed_zones_set": {"zones": []}, "look": {"pan_deg": 10.0}, "camera_sweep": {"views": 2},
        "narrate": {"text": "checking every tool"}, "step_sim": {"seconds": 0.5},
    }
    for name in tools.tool_names():
        r = tb.call(name, args.get(name, {}))
        assert isinstance(r.text, str) and r.text, name
        # `Toolbox.call` turns an exception into a reply: that reply is the failure looked for.
        assert not r.text.startswith("internal error"), r.text
    s.log.close()
    assert logmod.validate(list(logmod.read(tmp_path / "log.jsonl"))) == []


def test_scripted_run_over_fakes(tmp_path):
    tb, s = box(tmp_path)
    out = script.run_script(tb, FAKE_START, (0.9, 0.0), explore_s=2.0, camera=True)
    assert out.refusal == "occupied"
    assert out.repaired
    assert out.mission == "done"
    assert out.home_m is not None and out.home_m < 0.3
    s.log.close()
    problems = script.check(out, s.counters, list(logmod.read(tmp_path / "log.jsonl")))
    # the fakes inject no events: every beat but the barrier, its report and the slip is there
    assert problems == ["the barrier was never dropped", "no blocked report was raised", "the slip never fired"]
    assert out.failed_calls.count("nav_goto_pose") == 1  # the refused one only


def test_settle_ends_on_a_step_that_runs_no_time(tmp_path):
    """`settle` returns once a step runs no time: at the session's time cap, and when less than a
    tick is left to ask for. A loop that waited for the goal would call step_sim for ever."""
    for case, limit_s, why in (("cap", 60.0, "sim_time_cap"), ("short", 1.01, None)):
        tb, s = box(tmp_path / case)
        if case == "cap":
            s.cfg.max_sim_s = s.t + 3.0
            # A session built without a config gets its own: a cap set on one never reaches another.
            assert Session(s.phys, s.nav, s.spec).cfg is not Session(s.phys, s.nav, s.spec).cfg
        steps = []
        call = tb.call

        def counted(name, args, call=call, steps=steps):
            if name == "step_sim":
                steps.append(args)
                assert len(steps) < 50, "settle spins"
            return call(name, args)

        tb.call = counted
        assert tb.call("nav_goto_pose", {"x": 2.0, "y": 2.0}).ok  # farther than either limit drives
        assert script.Driver(tb).settle(limit_s) == why, case
        assert len(steps) <= 3, (case, steps)


@pytest.mark.parametrize("bad", [{"seconds": -1}, {"seconds": 1e9}, {"seconds": "x"}])
def test_step_sim_bounds(tmp_path, bad):
    tb, _ = box(tmp_path)
    assert not tb.call("step_sim", bad).ok


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


ARGS = {
    "plan_path": {"x": -1.0, "y": -2.0}, "preview_goal": {"x": -1.0, "y": -2.0},
    "is_route_clear": {"x": -1.0, "y": -2.0}, "nearest_free": {"x": 1.1, "y": 0.0},
    "set_keepouts": {"circles": [{"x": 2.0, "y": 2.0, "r": 0.3}]}, "nav_goto_pose": {"x": -1.0, "y": -2.0},
    "nav_goto_place": {"name": "spot"}, "places_set": {"name": "spot"}, "places_remove": {"name": "spot"},
    "mission_start": {"legs": [{"x": -1.5, "y": -2.0}]}, "resolve_blocked": {"seq": 1, "choice": "wait"},
    "speed_zones_set": {"zones": []}, "look": {"pan_deg": 10.0}, "camera_sweep": {"views": 2},
    "narrate": {"text": "checking the clock"}, "step_sim": {"seconds": 0.5},
}
MOVERS = {"step_sim", "look", "camera_sweep", "move_straight", "camera_image"}


def test_sim_time_moves_only_in_step_sim_and_the_moving_camera_tools(tmp_path):
    tb, s = box(tmp_path)
    flagged = {sp.name for sp in tb._specs() if sp.moves_time}
    assert flagged == MOVERS
    for name in tools.tool_names():
        t0 = s.t
        tb.call(name, ARGS.get(name, {}))
        if name in MOVERS:
            continue
        assert s.t == t0, f"{name} moved sim time"
    t0 = s.t
    tb.call("step_sim", {"seconds": 1.0})
    assert s.t > t0
    # On a robot with a head, camera_image aims it first, and that takes sim time.
    s.spec = dataclasses.replace(s.spec, has_pan=True)
    t0 = s.t
    assert tb.call("camera_image", {"pan_deg": 10.0}).ok
    assert s.t > t0


def test_no_reply_reveals_ground_truth(tmp_path):
    tb, s = box(tmp_path)
    tb.call("nav_goto_pose", {"x": -1.0, "y": -2.0})
    banned = {"true", "truth", "ground_truth", "gt", "true_pose", "world_grid", "events", "schedule", "qpos"}
    for name in tools.tool_names():
        r = tb.call(name, ARGS.get(name, {}))
        try:
            data = json.loads(r.text)
        except ValueError:
            continue
        leaked = banned & {str(k).lower() for k in _keys(data)}
        assert not leaked, (name, leaked)


def _numbers(obj):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _numbers(v)


# The truth starts off round numbers and the stack's start is off it in x, y and yaw, so an
# estimate and the truth never share a number by accident.
TRUE_START = (-1.913, -2.087, 0.0613)
EST_OFFSET = (0.137, -0.071, 0.05)


def _truth_numbers(phys):
    x, y, th = phys.true_pose()
    return {"x": x, "y": y, "yaw_rad": th, "yaw_deg": math.degrees(th)}


def test_no_reply_reveals_the_true_pose_the_ground_truth_grid_or_a_prop(tmp_path):
    """With the estimate off the truth, no number in any reply is within 1e-3 of the true pose,
    and an obstacle only the ground truth holds (a prop the stack has not mapped) shows nowhere."""
    s, phys, nav = fake_session(tmp_path, start=TRUE_START, est_offset=EST_OFFSET)
    tb = Toolbox(s, camera=camera, encode=lambda img: b"\xff\xd8fake", max_camera_calls=12)
    view = {"radius_m": 3.0}
    before = tb.call("map_view", view).text
    phys.drop_prop("box", 0.373, 1.617, 0.29)  # in the truth only: the fake stack never maps
    assert tb.call("map_view", view).text == before, "map_view drew a prop the stack has not mapped"
    prop = (0.373, 1.617)
    tb.call("nav_goto_pose", {"x": -1.0, "y": -2.0})
    calls = [(n, ARGS.get(n, {})) for n in tools.tool_names()] + [("step_sim", {"seconds": 4.0}),
                                                                  ("robot_state", {}), ("nav_status", {})]
    for name, args in calls:
        r = tb.call(name, args)
        truth = _truth_numbers(phys)
        assert all(abs(a - b) > 0.01 for a, b in zip(phys.true_pose(), nav.est)), "estimate == truth"
        try:
            data = json.loads(r.text)
            nums, tol = list(_numbers(data)), 1e-3
        except ValueError:  # text replies (the map) print 2 decimals
            data, nums, tol = None, [float(m) for m in re.findall(r"-?\d+\.\d+", r.text)], 6e-3
        for k, v in truth.items():
            near = [n for n in nums if abs(n - v) < tol]
            assert not near, (name, k, v, near)
        assert not (any(abs(n - prop[0]) < 1e-3 for n in nums) and any(abs(n - prop[1]) < 1e-3 for n in nums)), name
        if isinstance(data, dict):
            assert data.get("stopped_because") != "event_seen", name
    # the pose the tools report is the estimate
    p = j(tb.call("robot_state"))["pose"]
    assert (p["x"], p["y"]) == (round(nav.est[0], 3), round(nav.est[1], 3))


def test_blocked_report_round_trip(tmp_path):
    tb, s = box(tmp_path)
    phys, nav = s.phys, s.nav
    # a wall across the way, in the truth and in the stack's map alike
    g = nav.grid
    ix = int((-1.5 - g.origin[0]) / g.res)
    iy0, iy1 = int((-2.6 - g.origin[1]) / g.res), int((-1.4 - g.origin[1]) / g.res)
    g.data[iy0:iy1, ix : ix + 2] = nav.WALL
    phys.occ[iy0:iy1, ix : ix + 2] = True
    assert j(tb.call("nav_blocked")) == {"blocked": False}
    assert tb.call("nav_goto_pose", {"x": -1.0, "y": -2.0}).ok
    out = j(tb.call("step_sim", {"seconds": 10}))
    assert out["stopped_because"] == "blocked", out
    rep = j(tb.call("nav_blocked"))
    assert rep["blocked"] and rep["cause"] and {o["choice"] for o in rep["options"]} >= {"wait", "abandon"}
    bad = tb.call("resolve_blocked", {"seq": rep["seq"], "choice": "fly"})
    assert not bad.ok and "reroute, wait, resume or abandon" in bad.text
    assert not tb.call("resolve_blocked", {"seq": rep["seq"] + 7, "choice": "abandon"}).ok
    assert tb.call("resolve_blocked", {"seq": rep["seq"], "choice": "abandon"}).ok
    st = j(tb.call("nav_status"))
    assert st["state"] == "aborted" and not st.get("blocked")
    s.log.close()
    kinds = [r["kind"] for r in logmod.read(tmp_path / "log.jsonl") if r["type"] == "event"]
    assert "blocked_raised" in kinds and "blocked_resolved" in kinds


def test_the_wheels_never_get_more_than_the_guard_gave(tmp_path):
    """Every twist the physics receives lies between 0 and the guard's output of the tick
    before (ramped up at the base's limits, followed down at once)."""
    tb, s = box(tmp_path)
    phys = s.phys
    outs = [s.last]
    phys.received.clear()
    s.hooks.append(lambda _s, out: outs.append(out))
    tb.call("nav_goto_pose", {"x": 0.0, "y": -2.0})
    tb.call("step_sim", {"seconds": 6.0})
    tb.call("nav_goto_pose", {"x": -2.0, "y": 2.0})
    tb.call("step_sim", {"seconds": 3.0})
    assert len(phys.received) == len(outs) - 1 > 100
    moving = 0
    for got, out in zip(phys.received, outs):
        assert ll.within(got[0], out.cmd[0]) and ll.within(got[1], out.cmd[1]), (got, out.cmd, out.verdict)
        moving += got != (0.0, 0.0)
    assert moving > 50


def test_a_twist_the_guard_did_not_give_aborts_the_tick(tmp_path):
    tb, s = box(tmp_path)
    s.admitted = (0.3, 0.0)  # not what the guard gave on the last tick (the base is idle)
    with pytest.raises(HealthAbort, match="the guard gave"):
        s.tick()
    # A tool on the ended session raises too, and its call is logged as failed.
    with pytest.raises(HealthAbort, match="the session has ended"):
        tb.call("step_sim", {"seconds": 1.0})
    assert tb.history[-1]["name"] == "step_sim" and not tb.history[-1]["ok"]
    s.log.close()
    recs = list(logmod.read(tmp_path / "log.jsonl"))
    assert any(r["type"] == "event" and r["kind"] == "health_abort" for r in recs)
    last = [r for r in recs if r["type"] == "tool"][-1]
    assert last["name"] == "step_sim" and not last["ok"] and "the session has ended" in last["reply"]


def test_move_straight_goes_back_and_refuses_while_a_goal_is_held(tmp_path):
    tb, s = box(tmp_path)
    y0 = s.nav.est
    h = 0.6  # a slow zone round the start: backing up is capped as driving forward is
    assert tb.call("speed_zones_set", {"zones": [{"polygon": [[y0[0] - h, y0[1] - h], [y0[0] + h, y0[1] - h],
                                                              [y0[0] + h, y0[1] + h], [y0[0] - h, y0[1] + h]],
                                                  "v_max": 0.1}]}).ok
    out = j(tb.call("move_straight", {"distance_m": -0.3}))
    assert out["done"] and out["moved_m"] == pytest.approx(-0.3, abs=0.05)
    assert s.counters["verdicts"].get("limited", 0) > 0, s.counters
    x1, y1, _ = s.nav.est
    assert math.hypot(x1 - y0[0], y1 - y0[1]) == pytest.approx(0.3, abs=0.05)
    out = j(tb.call("move_straight", {"distance_m": -1.0}))  # backing into the wall 0.7 m behind
    assert out["stopped_because"] == "held" and not out["done"], out
    assert s.counters["contacts"] == 0, s.counters
    assert not tb.call("move_straight", {"distance_m": 5.0}).ok
    assert not tb.call("move_straight", {"distance_m": 0.01}).ok
    assert tb.call("nav_goto_pose", {"x": -1.0, "y": -2.0}).ok
    r = tb.call("move_straight", {})
    assert not r.ok and "goal is held" in r.text
    s.log.close()
    assert logmod.validate(list(logmod.read(tmp_path / "log.jsonl"))) == []


def test_a_refused_goal_ends_a_dwelling_mission_and_a_paused_goal(tmp_path):
    """A refusal hands the base to the caller: a mission dwelling between legs (no goal held)
    ends instead of driving its next leg, and a paused goal is canceled, not resumed later."""
    tb, s = box(tmp_path)
    r = tb.call("mission_start", {"legs": [{"x": -1.0, "y": -2.0, "dwell_s": 30.0}, {"x": -1.0, "y": -1.0}]})
    assert r.ok, r.text
    for _ in range(10):
        tb.call("step_sim", {"seconds": 2})
        if j(tb.call("mission_status"))["phase"] == "dwelling":
            break
    assert j(tb.call("mission_status"))["phase"] == "dwelling"
    assert not tb.call("nav_goto_pose", {"x": 1.1, "y": 0.0}).ok
    assert j(tb.call("mission_status"))["phase"] == "canceled"
    assert tb.call("nav_goto_pose", {"x": -1.0, "y": -1.0}).ok
    s.nav.state = "paused_teleop"  # held by a lost localiser
    assert not tb.call("move_straight", {"distance_m": -0.3}).ok
    assert not tb.call("nav_goto_pose", {"x": 1.1, "y": 0.0}).ok
    assert s.nav.status()["state"] == "canceled"


def test_a_step_begun_lost_runs_on_and_only_a_fresh_loss_cuts_it_short(tmp_path):
    """Lost when the step began, a step that returned at once would give the localiser no time to
    recover in; a loss after a recovery within the step still returns."""
    _, s = box(tmp_path)

    def out(state):
        return types.SimpleNamespace(blocked_raised=False, loc={"state": state}, mission=None, state="idle")

    assert s.step_reasons(False, False)(s, out("lost")) == "localization_lost"
    until = s.step_reasons(False, False, lost_held=True)
    assert until(s, out("lost")) is None
    assert until(s, out("ok")) is None
    assert until(s, out("lost")) == "localization_lost"


def test_a_place_is_kept_out_only_by_a_refusal_of_the_pose_itself(tmp_path, monkeypatch):
    """A refusal that holds only from where the base stands now (too far, a turn it cannot make
    here, a start the planner cannot leave) does not keep a place out; one of the pose does."""
    tb, s = box(tmp_path)

    def refuse(reason, detail):
        monkeypatch.setattr(s.nav, "refusal",
                            lambda goal: {"reason": reason, "why": reason, "nearest_free": None, "detail": detail})

    for reason, detail in (("too_far", {}), ("turn_blocked", {}), ("plan", {"name": "start_in_lethal", "code": 3, "from_start": True})):
        refuse(reason, detail)
        r = tb.call("places_set", {"name": "shelf", "x": -1.0, "y": -2.0})
        assert r.ok, (reason, r.text)
    for reason, detail in (("occupied", {"at": [0.0, 0.0]}), ("plan", {"name": "no_path", "code": 5, "from_start": False})):
        refuse(reason, detail)
        r = tb.call("places_set", {"name": "pillar", "x": -1.0, "y": -2.0})
        assert not r.ok and "refused" in r.text, reason


def test_a_fixed_camera_always_gives_the_view_ahead(tmp_path):
    tb, s = box(tmp_path)
    assert not s.spec.has_pan
    for args in ({}, {"pan_deg": 0}, {"pan_deg": 0.0, "tilt_deg": 0}):
        r = tb.call("camera_image", args)
        assert r.ok and r.image is not None and "note" not in j(r), (args, r.text)
    r = tb.call("camera_image", {"pan_deg": -90, "tilt_deg": 0})
    assert r.ok and r.image is not None and "camera_sweep" in j(r)["note"]
    assert not tb.call("camera_image", {"pan_deg": 400}).ok
