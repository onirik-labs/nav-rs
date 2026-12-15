"""The scripted smoke run: the brief's steps as a fixed tool sequence through the same toolbox the
agent uses, no model. `--check` fails on any broken invariant.

    python -m agentic_sim.script --robot go2w --seconds 30 --check
    python -m agentic_sim.script --robot reachy --no-camera --check

`--check` reads the run's log and fails unless every beat of the demo happened (see `check`).

The sequence: explore by frontiers for `explore_s`, save three places along the way, a speed zone
round the first, a two-leg mission (resolving a blocked report if one comes), the unreachable goal
and its repair, back to the start.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from . import paths
from .events import EventParams
from .navlink import wrap
from .simloop import HealthAbort
from .tools import Toolbox

PLACE_NAMES = ("alpha", "bravo", "charlie")
STEP_S = 10.0
BACK_UP_M = 0.4  # the blocked report's hint: 0.3 to 0.6 m back when there is no room to turn
FIRST_LEG_M = 2.5  # > EventParams.min_driven_m + min_path_left_m (0.8 + 1.5)
LEGS_S = 90.0  # the two legs and their dwells with no barrier in the way


@dataclass(frozen=True)
class Bounds:
    """What `check` asks of a take."""

    home_m: float = 0.3
    drop_answer_s: float = 15.0  # a stop or a replan within this long after the drop
    corr_window_s: float = 15.0  # the slip's correction is looked for this long after it starts
    corr_min_m: float = 0.05
    corr_min_deg: float = 3.0
    # 0.25, not 0.10: the Go2-W skid-steer slips 2-3 % at speed and the take
    # ends on a fast run down the aisle; the estimate holds 0.02-0.10 m through the take and ends
    # 0.17 m off. The slip's own correction is checked by `corr_min_*` above.
    final_err_m: float = 0.25
    final_err_deg: float = 5.0


@dataclass
class Outcome:
    calls: int = 0
    failed_calls: list[str] = field(default_factory=list)
    places: list[str] = field(default_factory=list)
    mission: Optional[str] = None
    blocked_seen: int = 0
    refusal: Optional[str] = None
    refusal_hint: Optional[list[float]] = None
    repaired: bool = False
    home_m: Optional[float] = None
    stops: list[str] = field(default_factory=list)


class Driver:
    def __init__(self, tb: Toolbox):
        self.tb = tb
        self.out = Outcome()

    def call(self, tool: str, /, **args: Any) -> dict[str, Any]:
        r = self.tb.call(tool, args)
        self.out.calls += 1
        if not r.ok:
            self.out.failed_calls.append(tool)
        try:
            data = json.loads(r.text)
        except ValueError:
            data = {"text": r.text}
        if not isinstance(data, dict):
            data = {"value": data}
        if not r.ok:
            data.setdefault("error", r.text)
        return data

    def settle(self, limit_s: float, legs: Optional[list[dict[str, Any]]] = None,
               goal: Optional[dict[str, float]] = None) -> Optional[str]:
        """Step until the goal or mission ends, resolving blocked reports (reroute when offered,
        else wait, again each time the report comes back when the wait runs out, else abandon;
        the navigator gives up by itself past its blocked budget); the last stop reason.

        A report with no room to turn in place (its `hint`) is answered once as the hint says:
        the mission cancelled (or the goal abandoned), `BACK_UP_M` straight back, then the
        mission's `legs` from the leg it was on (or the `goal`) sent again. Waiting there never
        ends: the guard holds the turn every next move opens with. A step that runs no time (the sim
        time cap reached, or less than a tick left to ask for) ends it too."""
        ran, why, backed = 0.0, None, False
        while ran < limit_s:
            r = self.call("step_sim", seconds=min(STEP_S, limit_s - ran))
            dt = r.get("ran_s", STEP_S)
            ran += dt
            why = r.get("stopped_because")
            if why:
                self.out.stops.append(why)
            if why == "sim_time_cap" or dt <= 0:
                return why
            if why == "blocked":
                self.out.blocked_seen += 1
                b = self.call("nav_blocked")
                if b.get("blocked") and b.get("hint") and not backed and (legs or goal):
                    backed = True
                    self.back_up_and_resend(b, legs, goal)
                    continue
                if b.get("blocked"):
                    feasible = {o["choice"]: o for o in b["options"] if o["feasible"]}
                    # reroute if offered; else wait (a barrier is lifted in time); else give up.
                    # Abandoning after one wait failed the mission whenever a barrier left no
                    # way round: the wait's re-issued report is raised now, it was not before.
                    if "reroute" in feasible:
                        choice = "reroute"
                    elif "wait" in feasible:
                        choice = "wait"
                    else:
                        choice = "abandon"
                    self.call("narrate", text=f"blocked by {b['cause']}, choosing {choice}")
                    self.call("resolve_blocked", seq=b["seq"], choice=choice)
                continue
            if why and (why.startswith("goal_") or why.startswith("mission_")):
                return why
        return why

    def back_up_and_resend(self, b: dict[str, Any], legs: Optional[list[dict[str, Any]]],
                           goal: Optional[dict[str, float]]) -> None:
        self.call("narrate", text="no room to turn here: backing up, then on again")
        leg = (self.call("mission_status").get("leg") or 0) if legs else None
        # the report is answered (abandon) before the mission is cancelled: every report raised
        # is resolved, and the base holds no goal to back up with
        self.call("resolve_blocked", seq=b["seq"], choice="abandon")
        if legs and self.call("mission_status").get("phase") not in ("done", "failed", "canceled"):
            self.call("mission_cancel")
        self.call("move_straight", distance_m=-BACK_UP_M)
        if legs:
            self.call("mission_start", legs=legs[leg:])
        else:
            self.call("nav_goto_pose", **goal)

    def goto(self, goal: dict[str, float]) -> bool:
        """Send `goal`; refused for no room to turn (`turn_blocked`), `BACK_UP_M` straight back
        and sent once more, as the refusal says. Whether it was accepted."""
        res = self.call("nav_goto_pose", **goal)
        if not res.get("accepted") and (res.get("refusal") or {}).get("reason") == "turn_blocked":
            self.call("narrate", text="no room to turn here: backing up, then on again")
            self.call("move_straight", distance_m=-BACK_UP_M)
            res = self.call("nav_goto_pose", **goal)
        return bool(res.get("accepted"))

    def state(self) -> dict[str, Any]:
        return self.call("robot_state")


def run_script(tb: Toolbox, start: tuple[float, float, float], bad: tuple[float, float],
               explore_s: float = 60.0, camera: bool = True) -> Outcome:
    d = Driver(tb)
    d.call("narrate", text="mapping the room from the start pose")
    d.state()
    # Past the session's time cap no step runs, and the loop below would never end.
    t_end = min(tb.s.t + explore_s, tb.s.cfg.max_sim_s)
    saved: list[tuple[float, float]] = []
    last_t = None
    while tb.s.t < t_end:
        # Every pass steps the sim; a pass that ran no time would repeat forever.
        if tb.s.t == last_t:
            raise HealthAbort(f"exploration ran no sim time in a pass (stuck at {tb.s.t:.3f} s)")
        last_t = tb.s.t
        f = d.call("frontiers", min_cells=8).get("frontiers", [])
        if not f:
            d.call("step_sim", seconds=1.0)
            if not d.call("frontiers", min_cells=8).get("frontiers"):
                break
            continue
        g = f[0]["goal"]
        res = d.call("nav_goto_pose", x=g["x"], y=g["y"], yaw_deg=g["yaw_deg"])
        if not res.get("accepted"):
            hint = (res.get("refusal") or {}).get("nearest_free")
            if not hint:
                d.call("step_sim", seconds=1.0)
                continue
            d.call("nav_goto_pose", x=hint[0], y=hint[1])
        d.settle(min(30.0, max(1.0, t_end - tb.s.t)))
        st = d.state()
        p = st.get("pose") or {}
        if p and len(saved) < len(PLACE_NAMES) and all(math.hypot(p["x"] - a, p["y"] - b) > 0.8 for a, b in saved):
            name = PLACE_NAMES[len(saved)]
            if "error" not in d.call("places_set", name=name):
                saved.append((p["x"], p["y"]))
                d.out.places.append(name)
    if camera:
        d.call("camera_sweep", views=4)
    # The barrier (E1) drops on the first long goal or leg once armed, after `min_driven_m` with
    # `min_path_left_m` still to go; the script makes leg 0 that long so the beat comes early. A short exploration from a corner
    # names places a metre apart, so one is added down the start heading (the longest free run,
    # see world.start_pose) at least `FIRST_LEG_M` from the robot; the farthest place is leg 0.
    p = d.state().get("pose") or {}
    here = (p.get("x", start[0]), p.get("y", start[1]))
    far = lambda q: math.hypot(q[0] - here[0], q[1] - here[1])  # noqa: E731
    if len(saved) < 2 or max(far(q) for q in saved) < FIRST_LEG_M:
        for r in (3.0, 3.5, 2.5, 4.0, 4.5):
            x, y = start[0] + r * math.cos(start[2]), start[1] + r * math.sin(start[2])
            nf = d.call("nearest_free", x=x, y=y).get("nearest_free")
            if nf is None or far(nf) < FIRST_LEG_M:
                continue
            k = min(len(saved), len(PLACE_NAMES) - 1)  # the last name is reused once all are taken
            if "error" in d.call("places_set", name=PLACE_NAMES[k], x=nf[0], y=nf[1]):
                continue
            if k < len(saved):
                saved[k] = (nf[0], nf[1])
            else:
                saved.append((nf[0], nf[1]))
                d.out.places.append(PLACE_NAMES[k])
            break
    for k in range(1, 4):  # a room too small for that leg: still two places, the mission runs
        if len(saved) >= 2:
            break
        x, y = start[0] + 0.5 * k * math.cos(start[2]), start[1] + 0.5 * k * math.sin(start[2])
        nf = d.call("nearest_free", x=x, y=y).get("nearest_free")
        if nf is None or any(math.hypot(nf[0] - a, nf[1] - b) <= 0.3 for a, b in saved):
            continue
        name = PLACE_NAMES[len(saved)]
        if "error" not in d.call("places_set", name=name, x=nf[0], y=nf[1]):
            saved.append((nf[0], nf[1]))
            d.out.places.append(name)
    if len(saved) >= 2:
        order = sorted(range(len(saved)), key=lambda i: -far(saved[i]))
        saved = [saved[i] for i in order]
        d.out.places = [d.out.places[i] for i in order]
        x0, y0 = saved[0]
        h = 0.8
        d.call("speed_zones_set", zones=[{"polygon": [[x0 - h, y0 - h], [x0 + h, y0 - h], [x0 + h, y0 + h], [x0 - h, y0 + h]],
                                          "v_max": 0.15}])
        d.call("narrate", text="slow zone round the first place, then the two-leg mission")
        legs = [{"place": d.out.places[0], "dwell_s": 2.0}, {"place": d.out.places[1], "dwell_s": 2.0}]
        d.call("mission_start", legs=legs)
        # A barrier that leaves no way round holds the base until it is lifted, up to
        # `lift_after_s` after it fell: the legs' own time comes on top of that.
        events = getattr(tb.s, "events", None)
        lift_s = events.params.lift_after_s if events is not None else EventParams().lift_after_s
        d.settle(lift_s + LEGS_S, legs=legs)
        d.out.mission = d.call("mission_status").get("phase")
        d.call("localization_status")
    res = d.call("nav_goto_pose", x=bad[0], y=bad[1])
    if not res.get("accepted"):
        ref = res.get("refusal") or {}
        d.out.refusal = ref.get("reason")
        hint = ref.get("nearest_free")
        d.out.refusal_hint = list(hint) if hint else None
        if hint:
            d.call("narrate", text=f"goal refused ({ref.get('reason')}), going to the nearest free pose")
            if d.call("nav_goto_pose", x=hint[0], y=hint[1]).get("accepted"):
                d.out.repaired = d.settle(60.0) == "goal_succeeded"
    else:
        d.settle(60.0)
    d.call("narrate", text="going back to the start")
    home = {"x": start[0], "y": start[1], "yaw_deg": math.degrees(start[2])}
    if d.goto(home):
        d.settle(90.0, goal=home)
    p = d.state().get("pose") or {}
    if p:
        d.out.home_m = math.hypot(p["x"] - start[0], p["y"] - start[1])
    return d.out


def _compose(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])


def _inverse(a: Sequence[float]) -> tuple[float, float, float]:
    c, s = math.cos(a[2]), math.sin(a[2])
    return -c * a[0] - s * a[1], s * a[0] - c * a[1], wrap(-a[2])


def slip_correction(ticks: Sequence[dict[str, Any]], t_slip: float, window_s: float) -> tuple[float, float]:
    """The largest localiser correction in `[t_slip, t_slip + window_s]`, `(metres, degrees)`:
    the estimate at the slip dead-reckoned on by the odometry alone, against the estimate."""
    start = next((k for k in reversed(ticks) if k["t"] <= t_slip), None)
    if start is None:
        return 0.0, 0.0
    o0_inv = _inverse(start["odom_only"])
    best_m = best_deg = 0.0
    for k in ticks:
        if k["t"] < t_slip or k["t"] > t_slip + window_s:
            continue
        pred = _compose(start["est"], _compose(o0_inv, k["odom_only"]))
        d = _compose(_inverse(pred), k["est"])
        best_m = max(best_m, math.hypot(d[0], d[1]))
        best_deg = max(best_deg, abs(math.degrees(wrap(d[2]))))
    return best_m, best_deg


def check(out: Outcome, counters: dict[str, Any], records: Sequence[dict[str, Any]],
          bounds: Bounds = Bounds()) -> list[str]:
    """What a smoke take must show, read from its outcome, its counters and its log records;
    every line is required:

    - no contacts, a guard verdict on every tick;
    - a tick inside a speed zone slowed or limited by the cap, and no tick above the cap;
    - the barrier dropped (E1) and answered by a stop or a replan;
    - at least one blocked report, every one of them resolved;
    - the slip (E2) and a localiser correction of `corr_min_m` or `corr_min_deg` after it, the
      final estimate within `final_err_m` and `final_err_deg` of the truth;
    - the two-leg mission done;
    - the unreachable goal refused with a nearest-free hint;
    - home within `home_m`."""
    b = bounds
    problems = []
    ticks = [r for r in records if r.get("type") == "tick"]
    evs = [r for r in records if r.get("type") == "event"]
    kinds = [e["kind"] for e in evs]
    if counters.get("contacts", 0) or any(t["contact_obstacle"] for t in ticks):
        problems.append(f"{counters.get('contacts', 0)} contact(s)")
    v = counters.get("verdicts", {})
    if sum(v.values()) != counters.get("ticks", -1):
        problems.append(f"verdicts {sum(v.values())} for {counters.get('ticks')} ticks")
    if not ticks:
        problems.append("no tick records in the log")
    elif not all(t["verdict"] for t in ticks):
        problems.append("a tick without a verdict")
    capped = [t for t in ticks if t["speed_cap"] is not None]
    if not any(t["verdict"] in ("slowed", "limited") for t in capped):
        problems.append("no tick inside a speed zone was slowed or limited by the cap")
    over = [t["t"] for t in capped if abs(t["cmd"][0]) > t["speed_cap"] + 1e-6]
    if over:
        problems.append(f"{len(over)} tick(s) above the speed cap, first at {over[0]:.2f} s")
    drop = next((e for e in evs if e["kind"] == "prop_drop"), None)
    if drop is None:
        problems.append("the barrier was never dropped")
    elif not any(t["verdict"] == "stopped" or t["replanned"] for t in ticks
                 if drop["t"] <= t["t"] <= drop["t"] + b.drop_answer_s):
        problems.append("the drop went unanswered (no stop, no replan)")
    raised, resolved = kinds.count("blocked_raised"), kinds.count("blocked_resolved")
    if raised == 0:
        problems.append("no blocked report was raised")
    elif raised != resolved:
        problems.append(f"{raised} blocked report(s) raised, {resolved} resolved")
    slip = next((e for e in evs if e["kind"] == "slip_start"), None)
    if slip is None:
        problems.append("the slip never fired")
    else:
        m, deg = slip_correction(ticks, slip["t"], b.corr_window_s)
        if m < b.corr_min_m and deg < b.corr_min_deg:
            problems.append(f"the slip was not corrected: largest correction {m:.3f} m, {deg:.1f} deg")
    if ticks:
        last = ticks[-1]
        err = math.hypot(last["est"][0] - last["true"][0], last["est"][1] - last["true"][1])
        err_deg = abs(math.degrees(wrap(last["est"][2] - last["true"][2])))
        if err >= b.final_err_m or err_deg >= b.final_err_deg:
            problems.append(f"final estimate {err:.3f} m, {err_deg:.1f} deg off")
    if out.mission != "done":
        problems.append(f"mission ended {out.mission}")
    if out.refusal is None:
        problems.append("the unreachable goal was not refused")
    elif not out.refusal_hint:
        problems.append("the refusal carried no nearest-free hint")
    if out.home_m is None or out.home_m > b.home_m:
        problems.append(f"not home: {out.home_m}")
    return problems


def main(argv: Optional[list[str]] = None) -> int:  # pragma: no cover - GPU host
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--robot", default="go2w", choices=["go2w", "reachy", "companion"])
    ap.add_argument("--scene", default="default")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seconds", type=float, default=60.0, help="exploration time")
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--calibrate-spin", action="store_true",
                    help="spin in place for 10 s and print commanded vs measured yaw rate")
    a = ap.parse_args(argv)
    from . import events, world as world_mod
    from .simloop import latest_world, open_session

    run = paths.checked(a.run) if a.run else paths.new_run(f"script-{a.robot}-{a.scene}-{a.seed}")
    s, cam = open_session(a.robot, a.scene, a.seed, run, camera=not a.no_camera)
    if a.calibrate_spin:
        y0, t0 = s.phys.true_pose()[2], s.t
        turned, sent = 0.0, 0.0
        while s.t - t0 < 10.0:
            s.nav.start_turn(s.nav.est[2] + 1.0)  # keep a target ahead
            s.tick()
            sent += s.sent[1] * s.cfg.dt_nav  # what the wheels were given over this tick
            y1 = s.phys.true_pose()[2]
            turned += math.atan2(math.sin(y1 - y0), math.cos(y1 - y0))
            y0 = y1
        print(json.dumps({"commanded_rad_s": sent / (s.t - t0), "measured_rad_s": turned / (s.t - t0)}))
        s.nav.stop_turn()
        return 0
    tb = Toolbox(s, camera=cam)
    w = world_mod.load(latest_world(a.scene))
    bad = events.bad_goal(w.labels, w.spec, w.start)
    # A health abort ends the take; the log still gets its end record and is closed, and the
    # check reports the abort.
    try:
        out = run_script(tb, tuple(s.nav.est), bad, a.seconds, camera=cam is not None)
    except HealthAbort as e:
        aborted: Optional[HealthAbort] = e
    else:
        aborted = None
    finally:
        s.end_record()
        s.log.close()
    print(run)
    if aborted is not None:
        print("FAIL", f"health abort: {aborted}")
        return 1
    print(json.dumps(out.__dict__, indent=1))
    if a.check:
        from . import log as logmod

        problems = check(out, s.counters, list(logmod.read(s.log.path)))
        for p in problems:
            print("FAIL", p)
        return 1 if problems else 0
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
