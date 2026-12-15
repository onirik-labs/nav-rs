"""`script.check` on synthetic logs: a take with every beat passes, and taking any one beat away
fails it with that beat named. Pure Python: no physics, no nav_rs."""

import copy
import math

import pytest

from agentic_sim import script

DT = 0.05


def take():
    """A 40 s take along +x at 0.3 m/s: capped (and limited) from 5 to 8 s, the barrier at 10 s
    answered by a stop, one blocked report raised and resolved, the slip at 20 s over-reading
    the odometry by 0.2 m over 2 s while the estimate stays on the truth."""
    ticks = []
    for i in range(int(40.0 / DT)):
        t = round(i * DT, 9)
        x = 0.3 * t
        over = 0.0 if t <= 20.0 else 0.1 * (min(t, 22.0) - 20.0)
        capped = 5.0 <= t < 8.0
        stopped = 10.4 <= t < 10.6
        ticks.append({
            "type": "tick", "i": i, "t": t, "true": [x, 0.0, 0.0], "est": [x, 0.0, 0.0],
            "odom_only": [x + over, 0.0, 0.0], "cmd": [0.0 if stopped else (0.15 if capped else 0.3), 0.0],
            "verdict": "stopped" if stopped else ("limited" if capped else "admit"),
            "speed_cap": 0.15 if capped else None, "replanned": False, "contact_obstacle": False,
        })
    events = [
        {"type": "event", "t": 10.0, "kind": "prop_drop", "data": {"kind": "barrier", "length": 1.0}},
        {"type": "event", "t": 11.0, "kind": "blocked_raised", "data": {"report": None}},
        {"type": "event", "t": 12.0, "kind": "blocked_resolved", "data": {"seq": 1, "choice": "reroute"}},
        {"type": "event", "t": 20.0, "kind": "slip_start", "data": {}},
    ]
    recs = ticks + events
    counters = {"ticks": len(ticks), "contacts": 0, "verdicts": {}}
    for t in ticks:
        counters["verdicts"][t["verdict"]] = counters["verdicts"].get(t["verdict"], 0) + 1
    out = script.Outcome(mission="done", refusal="occupied", refusal_hint=[0.6, 0.2], repaired=True, home_m=0.1)
    return out, counters, recs


def ticks_of(recs):
    return [r for r in recs if r["type"] == "tick"]


def drop_event(kind):
    def f(out, counters, recs):
        recs[:] = [r for r in recs if r.get("kind") != kind]
    return f


def set_ticks(pred, **fields):
    def f(out, counters, recs):
        for t in ticks_of(recs):
            if pred(t):
                t.update(fields)
    return f


def no_slip_error(out, counters, recs):
    for t in ticks_of(recs):
        t["odom_only"] = list(t["est"])


def raised_twice(out, counters, recs):
    recs.append({"type": "event", "t": 30.0, "kind": "blocked_raised", "data": {"report": None}})


def final_off(dx=0.0, dyaw=0.0):
    def f(out, counters, recs):
        last = ticks_of(recs)[-1]
        last["est"] = [last["true"][0] + dx, last["true"][1], last["true"][2] + dyaw]
    return f


def contact(out, counters, recs):
    ticks_of(recs)[100]["contact_obstacle"] = True
    counters["contacts"] = 1


def missing_verdict(out, counters, recs):
    ticks_of(recs)[100]["verdict"] = None


def outcome(**fields):
    def f(out, counters, recs):
        for k, v in fields.items():
            setattr(out, k, v)
    return f


MUTATIONS = {
    "the cap never bound": (set_ticks(lambda t: t["speed_cap"] is not None, verdict="admit"), "speed zone"),
    "a twist above the cap": (set_ticks(lambda t: t["t"] == 6.0, cmd=[0.3, 0.0]), "above the speed cap"),
    "no drop": (drop_event("prop_drop"), "barrier was never dropped"),
    "the drop unanswered": (set_ticks(lambda t: t["verdict"] == "stopped", verdict="admit", cmd=[0.3, 0.0]),
                            "drop went unanswered"),
    "no blocked report": (lambda o, c, r: (drop_event("blocked_raised")(o, c, r), drop_event("blocked_resolved")(o, c, r)),
                          "no blocked report"),
    "a report left open": (raised_twice, "2 blocked report(s) raised, 1 resolved"),
    "no slip": (drop_event("slip_start"), "slip never fired"),
    "the slip not corrected": (no_slip_error, "slip was not corrected"),
    "final estimate off in position": (final_off(dx=0.30), "final estimate"),
    "final estimate off in heading": (final_off(dyaw=math.radians(6.0)), "final estimate"),
    "mission not run": (outcome(mission=None), "mission ended None"),
    "mission failed": (outcome(mission="failed"), "mission ended failed"),
    "goal not refused": (outcome(refusal=None, refusal_hint=None), "was not refused"),
    "refusal without a hint": (outcome(refusal_hint=None), "no nearest-free hint"),
    "not home": (outcome(home_m=0.5), "not home"),
    "a contact": (contact, "contact"),
    "a tick without a verdict": (missing_verdict, "without a verdict"),
}


def test_a_take_with_every_beat_passes():
    out, counters, recs = take()
    assert script.check(out, counters, recs) == []


@pytest.mark.parametrize("name", list(MUTATIONS))
def test_each_missing_beat_fails_the_take(name):
    mutate, expect = MUTATIONS[name]
    out, counters, recs = take()
    out, counters, recs = copy.deepcopy(out), copy.deepcopy(counters), copy.deepcopy(recs)
    mutate(out, counters, recs)
    problems = script.check(out, counters, recs)
    assert any(expect in p for p in problems), problems


def test_slip_correction_measures_the_gap_to_dead_reckoning():
    _, _, recs = take()
    m, deg = script.slip_correction(ticks_of(recs), 20.0, 15.0)
    assert m == pytest.approx(0.2, abs=1e-6) and deg == pytest.approx(0.0, abs=1e-9)
    # a heading over-read shows as degrees, under any start heading
    ticks = [dict(t, est=[0.0, 0.0, 1.0], odom_only=[0.0, 0.0, 1.0 + (0.1 if t["t"] > 20.0 else 0.0)])
             for t in ticks_of(recs)]
    m, deg = script.slip_correction(ticks, 20.0, 15.0)
    assert deg == pytest.approx(math.degrees(0.1), rel=1e-6) and m == pytest.approx(0.0, abs=1e-9)


def test_a_goal_refused_for_no_room_to_turn_is_sent_again_after_backing_up():
    """Going home from a pocket: the goal is refused (`turn_blocked`), the driver backs up
    `BACK_UP_M` and sends it once more; any other refusal is not retried."""
    from agentic_sim.script import BACK_UP_M, Driver

    def driver(replies):
        d, sent = Driver(None), []

        def call(tool, /, **args):
            sent.append((tool, args))
            return replies.pop(0) if tool == "nav_goto_pose" else {}

        d.call = call
        return d, sent

    home = {"x": 1.0, "y": 2.0, "yaw_deg": 90.0}
    d, sent = driver([{"accepted": False, "refusal": {"reason": "turn_blocked"}}, {"accepted": True}])
    assert d.goto(home)
    assert [t for t, _ in sent if t != "narrate"] == ["nav_goto_pose", "move_straight", "nav_goto_pose"]
    assert ("move_straight", {"distance_m": -BACK_UP_M}) in sent and sent[-1] == ("nav_goto_pose", home)

    d, sent = driver([{"accepted": False, "refusal": {"reason": "occupied"}}])
    assert not d.goto(home)
    assert [t for t, _ in sent] == ["nav_goto_pose"]


def test_exploration_on_a_session_whose_time_does_not_move_raises():
    """A step that runs no sim time (a dead session) fails the script within a pass or two;
    `while t < t_end` alone would explore forever."""
    import json
    import types

    from agentic_sim.simloop import HealthAbort
    from agentic_sim.tools import Reply

    class Stuck:
        def __init__(self):
            self.s = types.SimpleNamespace(t=0.0, cfg=types.SimpleNamespace(max_sim_s=420.0))
            self.passes = 0

        def call(self, name, args):
            if name == "frontiers":
                self.passes += 1
                assert self.passes <= 5, "run_script kept exploring a session whose time does not move"
                return Reply(json.dumps({"frontiers": [{"goal": {"x": 1.0, "y": 0.0, "yaw_deg": 0.0}}]}))
            if name == "step_sim":
                return Reply(json.dumps({"ran_s": 0.0}))
            return Reply(json.dumps({"accepted": True}))

    tb = Stuck()
    with pytest.raises(HealthAbort, match="sim time"):
        script.run_script(tb, (0.0, 0.0, 0.0), (1.0, 1.0), explore_s=60.0, camera=False)
    assert tb.passes <= 5
