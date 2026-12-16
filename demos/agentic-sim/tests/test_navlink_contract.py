"""The demo's contract with the built nav_rs extension, on a kinematic closed loop: a fake
unicycle as the physics, a grid ray cast as the scan, the live map built from it. Skipped with
the reason when the extension is not built."""

import math

import numpy as np
import pytest

from agentic_sim import events, fakes, navlink, sensors
from agentic_sim.robots.base import RobotSpec
from agentic_sim.robots.lowlevel import within
from agentic_sim.simloop import Session, SessionConfig

# Two rooms joined by a 1.6 m doorway, walls all round: a world a scan can be matched in.
WALLS = [(-0.1, -4.0, 0.1, -1.2), (-0.1, 0.4, 0.1, 4.0), (0.1, 1.0, 2.2, 1.1)]
START = (-2.5, -2.0, math.pi / 2)
SPEC = RobotSpec(
    name="unicycle",
    footprint={"radius_m": 0.2},
    limits={"v_max": 0.35, "w_max": 1.2, "a_lin": 0.6, "a_ang": 2.5},
    wheel_radius=0.05,
    track=0.26,
)


def world():
    d, origin = fakes.room_logits(8.0, 0.05, WALLS)
    return d, origin


def session(nav_rs, controller="rpp"):
    d, origin = world()
    phys = fakes.FakePhysics(d > 0, 0.05, origin, START, radius=0.2)
    params = navlink.LinkParams(footprint=SPEC.footprint, limits=SPEC.limits, controller=controller)
    link = navlink.NavLink(params, navlink.Extent(origin, d.shape[1], d.shape[0], 0.05), START)
    odo = navlink.diff_drive_odometry(SPEC.wheel_radius, SPEC.track, SPEC.ticks_per_rev)
    s = Session(phys, link, SPEC, SessionConfig(scan_dropout=0.0), seed=3, odometry=odo)
    s.bootstrap()
    return s, phys, link


def drive(s, seconds, goal_held=True):
    seen = []
    s.hooks.append(lambda _s, out: seen.append(out))
    r = s.run(seconds, s.step_reasons(goal_held, False))
    s.hooks.clear()
    return r, seen


def test_caps_report_every_requirement(nav_rs):
    c = navlink.caps()
    assert all(c[k] for k in ("pose_math", *navlink.NEEDED)), c
    navlink.require()
    wall, floor, unknown = navlink.logits()
    assert wall > 0 > floor > unknown


def test_bootstrap_maps_a_disc_round_the_start(nav_rs):
    s, _, link = session(nav_rs)
    assert link.known_cells() > 2000
    assert link.map().at(-2.5, -1.5) <= 0, "floor ahead of the start reads free"


def test_a_goal_is_reached_with_a_verdict_on_every_tick(nav_rs):
    s, phys, link = session(nav_rs)
    goal = (-2.5, -0.9, math.pi / 2)
    assert link.refusal(goal) is None
    link.send_goal(goal, s.t)
    r, seen = drive(s, 30.0)
    assert r.stopped_because == "goal_succeeded", (r, link.status()["state"], link.status()["abort_reason"])
    assert all(o.verdict in ("admit", "slowed", "limited", "stopped") for o in seen)
    assert r.contacts == 0
    x, y, _ = phys.true_pose()
    assert math.hypot(x - goal[0], y - goal[1]) < 0.35


def test_a_goal_on_a_wall_is_refused_with_a_hint(nav_rs):
    s, _, link = session(nav_rs)
    ref = link.refusal((-0.05, -2.5, 0.0))
    assert ref is not None and ref["reason"] in ("occupied", "unknown")
    unseen = link.refusal((3.0, 3.0, 0.0))
    assert unseen is not None, "a goal in space the scan has not confirmed is refused"


def test_no_frontier_is_offered_inside_a_keepout(nav_rs):
    s, _, link = session(nav_rs)
    f = link.frontiers(min_cells=8)[0]
    disc = (f["x"], f["y"], 0.6)

    def inside(q):
        return math.hypot(q[0] - disc[0], q[1] - disc[1]) < disc[2]

    assert inside(f["goal"]) and inside(f["nearest"]), f
    link.set_keepouts([disc])
    for g in link.frontiers(min_cells=8):
        assert not inside(g["goal"]) and not inside(g["nearest"]), g


def test_a_map_cleared_round_the_base_keeps_its_keepouts(nav_rs):
    """A plan refused from where the base stands is asked again on a map cleared round the base.
    The keep-outs go in after the clearing: no way out through one is planned, and the goal ends
    refused instead of parked against the guard."""
    s, _, link = session(nav_rs)
    x, y, _ = link.est
    link.set_keepouts([(x, y, 0.3)])
    link.send_goal((-2.5, -0.9, math.pi / 2), s.t)
    r, _ = drive(s, 10.0)
    st = link.status()
    assert (st["state"], st["abort_reason"]) == ("aborted", "start_in_lethal"), (r.stopped_because, st)
    assert len(link.nav.path) == 0


def test_a_speed_zone_caps_the_base_inside_it(nav_rs):
    s, _, link = session(nav_rs)
    link.set_speed_zones([{"polygon": [[-3.2, -2.0], [-1.8, -2.0], [-1.8, -0.6], [-3.2, -0.6]], "v_max": 0.1}])
    link.send_goal((-2.5, -0.9, math.pi / 2), s.t)
    r, seen = drive(s, 40.0)
    inside = [o for o in seen if o.speed_cap is not None]
    assert inside and r.limited_ticks > 0
    assert all(o.cmd[0] <= 0.1 + 1e-6 for o in inside)


def _record(s, phys):
    outs = [s.last]
    phys.received.clear()
    s.hooks.append(lambda _s, out: outs.append(out))
    return outs


def test_the_wheels_get_the_guards_twist_ramped_up_never_more(nav_rs):
    """What the physics receives on each tick lies between 0 and the guard's output of the tick
    before: a stop is a zero twist at the wheels on the next tick, a capped tick is under its
    cap. Two drives: through a speed zone, and into a barrier dropped just ahead of the base."""
    s, phys, link = session(nav_rs)
    link.set_speed_zones([{"polygon": [[-3.2, -2.0], [-1.8, -2.0], [-1.8, -0.6], [-3.2, -0.6]], "v_max": 0.1}])
    outs = _record(s, phys)
    link.send_goal((-2.5, -0.9, math.pi / 2), s.t)
    s.run(40.0, s.step_reasons(True, False))
    runs = [(phys.received[:], outs)]
    s, phys, link = session(nav_rs)
    outs = _record(s, phys)
    link.send_goal((-2.5, -0.9, math.pi / 2), s.t)
    s.run(2.0)
    x, y, th = phys.true_pose()
    phys.drop_prop("barrier", x + 0.45 * math.cos(th), y + 0.45 * math.sin(th), th + math.pi / 2, length=1.0)
    s.run(5.0)
    runs.append((phys.received[:], outs))
    verdicts, stops = set(), 0
    for received, outs in runs:
        assert len(received) == len(outs) - 1
        verdicts |= {o.verdict for o in outs[:-1]}
        for got, out in zip(received, outs):
            assert within(got[0], out.cmd[0]) and within(got[1], out.cmd[1]), (got, out.cmd, out.verdict)
            if out.verdict == "stopped" and tuple(out.cmd) == (0.0, 0.0):
                assert got == (0.0, 0.0)
                stops += 1
            if out.speed_cap is not None:
                assert abs(got[0]) <= out.speed_cap + 1e-9
        assert max(abs(v) for v, _ in received) > 0.09, "the base ramped up to speed"
    assert {"admit", "stopped"} <= verdicts and verdicts & {"slowed", "limited"}, verdicts
    assert stops > 0


def test_a_way_shut_raises_a_blocked_report_and_abandon_ends_it(nav_rs):
    s, phys, link = session(nav_rs)
    goal = (-2.5, -0.9, math.pi / 2)
    link.send_goal(goal, s.t)
    drive(s, 1.5)
    phys.drop_prop("barrier", -2.0, -1.0, 0.0, length=4.0)  # wall to wall across the room
    r, _ = drive(s, 60.0)
    assert r.stopped_because == "blocked", (r, link.status())
    rep = link.report()
    assert rep is not None and {o["choice"] for o in rep["options"]} == {"reroute", "wait", "resume", "abandon"}
    link.resolve(rep["seq"], "abandon", s.t)
    assert (link.status()["state"], link.status()["abort_reason"]) == ("aborted", "given_up")


def test_a_report_reissued_after_a_wait_is_raised_again(nav_rs):
    # When a `wait` runs out, the navigator stays blocked and issues a fresh report (seq + 1).
    # The tick must flag it, or the agent, waiting on `blocked`, never hears of it.
    s, phys, link = session(nav_rs)
    link.send_goal((-2.5, -0.9, math.pi / 2), s.t)
    drive(s, 1.5)
    phys.drop_prop("barrier", -2.0, -1.0, 0.0, length=4.0)  # wall to wall across the room
    r, _ = drive(s, 60.0)
    assert r.stopped_because == "blocked", (r, link.status())
    seq = link.report()["seq"]
    link.resolve(seq, "wait", s.t)
    r, seen = drive(s, 30.0)
    assert r.stopped_because == "blocked", (r, link.status())
    assert seen[-1].state == "blocked" and seen[-1].blocked_raised
    assert link.report()["seq"] == seq + 1
    assert sum(o.blocked_raised for o in seen) == 1


def test_a_reroute_taken_between_ticks_is_a_replan(nav_rs):
    # A reroute is adopted by `resolve`, between two ticks: the next tick says it replanned (the
    # smoke's "the drop went unanswered" saw no replan after a reroute and no guard stop).
    s, phys, link = session(nav_rs)
    link.send_goal((-2.5, 2.5, math.pi / 2), s.t)
    drive(s, 1.5)
    phys.drop_prop("barrier", -2.2, -1.0, 0.0, length=1.5)
    r, _ = drive(s, 40.0)
    assert r.stopped_because == "blocked", (r, link.status())
    rep = link.report()
    assert any(o["choice"] == "reroute" and o["feasible"] for o in rep["options"]), rep
    link.resolve(rep["seq"], "reroute", s.t)
    _, seen = drive(s, 0.2)
    assert seen[0].replanned and not any(o.replanned for o in seen[1:])


def test_places_and_a_two_leg_mission(nav_rs):
    s, _, link = session(nav_rs)
    link.place_set("box", (-2.5, -1.0, math.pi / 2))
    assert link.place_pose("BOX") == pytest.approx((-2.5, -1.0, math.pi / 2))
    legs = [{"label": "box", "goal": link.place_pose("box"), "dwell_s": 0.5},
            {"label": "back", "goal": (-2.5, -1.8, -math.pi / 2)}]
    link.mission_start(legs, s.t)
    r = s.run(80.0, s.step_reasons(True, True))
    assert r.stopped_because == "mission_done", (r, link.mission_status())
    assert [rec["end"] for rec in link.mission_status()["records"]] == ["reached", "reached"]


def test_a_turn_in_place_reaches_its_heading_through_the_guard(nav_rs):
    s, phys, link = session(nav_rs)
    link.start_turn(0.0)
    seen = []
    s.hooks.append(lambda _s, out: seen.append(out))
    s.run(10.0, lambda _s, out: "done" if link.turn_done() else None)
    link.stop_turn()
    assert abs(navlink.wrap(phys.true_pose()[2])) < 0.1
    assert all(o.owner == "turn" for o in seen) and all(o.verdict for o in seen)
    assert np.hypot(phys.true_pose()[0] - START[0], phys.true_pose()[1] - START[1]) < 0.02


def test_mppi_with_a_box_footprint_reaches_a_goal(nav_rs):
    """The skid-steer take's configuration: MPPI and a rectangular footprint."""
    d, origin = world()
    spec = RobotSpec(name="box", footprint={"x_min_m": -0.40, "x_max_m": 0.40, "y_min_m": -0.23, "y_max_m": 0.23},
                     limits={"v_max": 0.6, "w_max": 1.0, "a_lin": 0.8, "a_ang": 2.0}, wheel_radius=0.05, track=0.26)
    phys = fakes.FakePhysics(d > 0, 0.05, origin, START, radius=0.25)
    params = navlink.LinkParams(footprint=spec.footprint, limits=spec.limits, controller="mppi")
    link = navlink.NavLink(params, navlink.Extent(origin, d.shape[1], d.shape[0], 0.05), START)
    odo = navlink.diff_drive_odometry(spec.wheel_radius, spec.track, spec.ticks_per_rev)
    s = Session(phys, link, spec, SessionConfig(scan_dropout=0.0), seed=3, odometry=odo)
    s.bootstrap()
    goal = (-2.5, -0.8, math.pi / 2)
    assert link.refusal(goal) is None
    link.send_goal(goal, s.t)
    r, seen = drive(s, 30.0)
    assert r.stopped_because == "goal_succeeded", (r, link.status()["state"], link.status()["abort_reason"])
    assert seen and all(o.verdict for o in seen) and r.contacts == 0


def test_the_localiser_engages_after_bootstrap(nav_rs):
    """Past `min_known_cells` the scan matcher is built on the live map and reports a quality the
    session reads (`tracking`, `uncertain` or `lost`)."""
    s, phys, link = session(nav_rs)
    link.send_goal((-2.5, -0.9, math.pi / 2), s.t)
    drive(s, 10.0)
    assert link.loc is not None
    loc = link.localisation()
    assert loc["state"] in ("ok", "degraded") and loc["quality"] in ("tracking", "uncertain")
    assert loc["updates"] > 0
    x, y, th = link.est
    tx, ty, tth = phys.true_pose()
    assert math.hypot(x - tx, y - ty) < 0.10 and abs(navlink.wrap(th - tth)) < 0.09


def test_a_slip_burst_is_kept_out_of_the_map_and_corrected(nav_rs):
    """E2 over the real stack: a one-sided slip at speed turns the dead reckoning away. The
    slipped scans are not mapped (the map the localiser matches against stays true), the state
    leaves `ok` or a correction is adopted, and after the burst the estimate is back on the truth."""
    s, phys, link = session(nav_rs)
    # Goals go only where the scan has seen floor: a first short leg maps the room ahead, then a
    # straight leg up it carries the burst.
    link.send_goal((-2.5, -0.6, math.pi / 2), s.t)
    r, _ = drive(s, 20.0)
    assert r.stopped_because == "goal_succeeded", r
    goal = (-2.5, 1.0, math.pi / 2)
    assert link.refusal(goal) is None
    link.send_goal(goal, s.t)
    drive(s, 1.0)
    t0 = s.t
    s.encoders.burst = sensors.SlipBurst(t0, 2.0, *SPEC.slip_scales)
    mapped, seen = [], []

    def watch(_s, out):
        seen.append(out)
        mapped.append(link.map_rev)

    s.hooks.append(watch)
    s.run(6.0)
    s.hooks.clear()
    burst = [o for o in seen if o.t < t0 + 2.0]
    corrected = (link.last_correction["at_s"] or -1.0) > t0
    assert corrected or any(o.loc["state"] != "ok" for o in burst), "the slip went unnoticed"
    held = [o for o, m0, m1 in zip(seen[1:], mapped, mapped[1:]) if o.scan and m1 == m0]
    assert held, "no slipped scan was held out of the map"
    odo_only = s.odom_only
    x, y, th = link.est
    tx, ty, tth = phys.true_pose()
    assert math.hypot(odo_only[0] - tx, odo_only[1] - ty) > 0.15 or \
        abs(navlink.wrap(odo_only[2] - tth)) > math.radians(8), "the burst did not move the dead reckoning"
    assert math.hypot(x - tx, y - ty) < 0.10, (link.est, phys.true_pose(), link.localisation())
    assert abs(navlink.wrap(th - tth)) < math.radians(5.0), (link.est, phys.true_pose(), link.localisation())
    assert link.localisation()["state"] == "ok"


# Never drive into space the scan has not confirmed: the link's default unknown policy holds for
# the planner (through the costmap) and for the guard. The live map is replaced by a drawn one.
LIMITS = {"v_max": 0.35, "w_max": 1.2, "a_lin": 0.6, "a_ang": 2.5}


def _drawn_link(nav_rs, data, crop_cells=80, est=(0.0, 0.0, 0.0)):
    params = navlink.LinkParams(footprint={"radius_m": 0.2}, limits=LIMITS, crop_cells=crop_cells)
    link = navlink.NavLink(params, navlink.Extent((-3.0, -3.0), 120, 120, 0.05), est)
    grid = nav_rs.LogitGrid(data, 0.05, origin=(-3.0, -3.0))
    link.map = lambda: grid
    link.est, link.now = tuple(est), 0.0
    link._crop(0.0)
    return link


def _room(fill):
    wall, floor, unknown = navlink.logits()
    d = np.full((120, 120), {"wall": wall, "floor": floor}[fill], dtype=np.int8)
    d[0, :] = d[-1, :] = d[:, 0] = d[:, -1] = wall
    return d, floor, unknown


def test_a_goal_reached_only_through_unscanned_cells_is_refused(nav_rs):
    """A corridor scanned at both ends with an unscanned band across it and walls all round: the
    goal cell is known floor, the only route crosses the band, so no plan."""
    d, floor, unknown = _room("wall")
    d[45:75, 10:110] = floor
    d[45:75, 40:60] = unknown
    link = _drawn_link(nav_rs, d, est=(-2.0, 0.0, 0.0))
    goal = (1.5, 0.0, 0.0)
    ref = link.refusal(goal)
    assert ref is not None and ref["reason"] == "plan", ref
    with pytest.raises(navlink.Refused):
        link.plan_path(goal)
    d[45:75, 40:60] = floor  # the same corridor scanned through: planned
    link = _drawn_link(nav_rs, d, est=(-2.0, 0.0, 0.0))
    assert link.refusal(goal) is None and len(link.plan_path(goal)) >= 2


def test_the_guard_stops_a_sweep_into_unscanned_cells_or_out_of_its_crop(nav_rs):
    """An unscanned band 0.3 m ahead, across the room, stops a forward sweep into it; backing
    away and a turn in place are admitted. Past the crop's edge the guard knows nothing: with a
    0.5 m crop, a forward sweep leaves it and is stopped, a turn in place stays inside and is
    admitted. Over scanned floor in a 4 m crop the forward twist is admitted."""
    d, _, unknown = _room("floor")
    band = d.copy()
    band[:, 66:76] = unknown
    links = {"band": _drawn_link(nav_rs, band), "small crop": _drawn_link(nav_rs, d, crop_cells=10),
             "scanned floor": _drawn_link(nav_rs, d)}
    # What, twist, verdict.
    rows = [
        ("band", (0.35, 0.0), "stopped"),
        ("band", (-0.2, 0.0), "admit"),
        ("band", (0.0, 0.8), "admit"),
        ("small crop", (0.35, 0.0), "stopped"),
        ("small crop", (0.0, 0.8), "admit"),
        ("scanned floor", (0.35, 0.0), "admit"),
    ]
    for what, twist, verdict in rows:
        got = links[what]._guard(twist, None).verdict
        assert got == verdict, (what, twist, got)


def _watch_drop(s, link, drop):
    """An event engine that has just dropped `drop` (its cells read off the live map now)."""
    eng = events.EventEngine(np.zeros((1, 1), dtype=np.uint8), None)
    g = link.map()
    data = np.asarray(g.data)
    eng.drop, eng.e1_fired_t = drop, s.t
    eng._cells = events.outline_cells(drop, data.shape, g.res, g.origin, eng.params.seen_margin_m)
    eng._occ0 = data[eng._cells] > 0
    s.events = eng
    return eng


@pytest.mark.parametrize("dropped", [True, False])
def test_a_dropped_prop_is_seen_once_the_live_map_holds_it(nav_rs, dropped):
    """`event_seen` comes from the stack's own map: a barrier dropped in scan view ends the step
    within a second or two; with nothing dropped the step runs out."""
    s, phys, link = session(nav_rs)
    drop = events.Drop("barrier", -2.5, -1.0, 0.0, 1.0, 0.9)
    eng = _watch_drop(s, link, drop)
    if dropped:
        phys.drop_prop(drop.kind, drop.x, drop.y, drop.yaw, drop.length)
    r = s.run(3.0, s.step_reasons(False, False))
    if dropped:
        assert r.stopped_because == "event_seen" and eng.seen and r.ran_s <= 2.0, r
    else:
        assert r.stopped_because is None and not eng.seen, r


# A dead-end pocket 0.85 m wide: the Go2-W outline fits, but has no room to turn in place.
POCKET = [(-0.525, 0.0, -0.425, 1.3), (0.425, 0.0, 0.525, 1.3), (-0.525, 1.2, 0.525, 1.3)]
BOX = RobotSpec(name="box", footprint={"x_min_m": -0.40, "x_max_m": 0.40, "y_min_m": -0.23, "y_max_m": 0.23},
                limits={"v_max": 0.6, "w_max": 1.0, "a_lin": 0.8, "a_ang": 2.0}, wheel_radius=0.05, track=0.26)


def pocket_session(nav_rs):
    start = (0.0, 0.55, math.pi / 2)
    d, origin = fakes.room_logits(8.0, 0.05, POCKET)
    phys = fakes.FakePhysics(d > 0, 0.05, origin, start, radius=0.25)
    params = navlink.LinkParams(footprint=BOX.footprint, limits=BOX.limits, controller="mppi")
    link = navlink.NavLink(params, navlink.Extent(origin, d.shape[1], d.shape[0], 0.05), start)
    odo = navlink.diff_drive_odometry(BOX.wheel_radius, BOX.track, BOX.ticks_per_rev)
    s = Session(phys, link, BOX, SessionConfig(scan_dropout=0.0), seed=3, odometry=odo)
    s.bootstrap()
    return s, phys, link


def test_a_path_opening_with_a_turn_the_guard_holds_is_refused_and_backing_up_frees_it(nav_rs):
    """Nose in a pocket, a goal behind: the path opens with a turn in place the guard would hold.
    The refusal says so; sent anyway, MPPI keeps the opening (the guard would refuse RPP's turn,
    so it is not handed over) and arcs out on its own, where the turn was once held for good
    (the live wedge). A straight move back to open floor lets the same goal through unrefused."""
    s, phys, link = pocket_session(nav_rs)
    goal = (0.0, -0.6, math.pi / 2)
    assert not link.can_spin_at(link.est)
    assert link.refusal(goal)["reason"] == "turn_blocked"
    link.send_goal(goal, s.t)
    r = s.run(30.0, s.step_reasons(True, False))
    assert r.stopped_because == "goal_succeeded" and r.contacts == 0

    s, phys, link = pocket_session(nav_rs)
    link.start_straight(-1.0)
    r = s.run(12.0, lambda _s, out: "done" if link.straight_done() else ("held" if out.verdict == "stopped" else None))
    link.stop_straight()
    assert r.stopped_because == "done" and r.contacts == 0
    assert abs(phys.true_pose()[0]) < 0.03 and abs(navlink.wrap(phys.true_pose()[2] - math.pi / 2)) < 0.05
    assert link.can_spin_at(link.est) and link.refusal(goal) is None
    link.send_goal(goal, s.t)
    r = s.run(30.0, s.step_reasons(True, False))
    assert r.stopped_because == "goal_succeeded" and r.contacts == 0


def test_a_straight_move_back_stops_at_a_wall_behind(nav_rs):
    s, phys, link = pocket_session(nav_rs)
    link.start_straight(-0.3)
    s.run(6.0, lambda _s, out: "done" if link.straight_done() else None)
    link.stop_straight()
    # forward into the end wall 0.25 m ahead of the nose: the guard stops it short
    link.start_straight(1.0)
    r = s.run(8.0, lambda _s, out: "done" if link.straight_done() else ("held" if out.verdict == "stopped" else None))
    moved = link.straight_moved()
    link.stop_straight()
    assert r.stopped_because == "held" and r.contacts == 0
    assert moved < 0.6 and phys.true_pose()[1] + 0.40 < 1.2
