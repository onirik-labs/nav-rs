"""The injected events: where the prop drops, the unreachable goal, and the state-keyed triggers
over a fake session."""

import json
import math

import numpy as np
import pytest
from conftest import fake_session

from agentic_sim import events, log as logmod
from agentic_sim.occupancy import FLOOR, OBSTACLE, VOID, GridSpec
from agentic_sim.tools import Toolbox


def labels_room(boxes=((0.8, -0.3, 1.4, 0.3),), side=6.0, res=0.05, void=4):
    """A `side` m room centred on the origin, a wall ring, void outside it, boxes inside."""
    n = int(round(side / res)) + 2 * void
    lab = np.full((n, n), VOID, dtype=np.uint8)
    lab[void:-void, void:-void] = OBSTACLE
    lab[void + 1:-void - 1, void + 1:-void - 1] = FLOOR
    spec = GridSpec((-side / 2 - void * res, -side / 2 - void * res), n, n, res)
    xs = spec.origin[0] + (np.arange(n) + 0.5) * res
    for x0, y0, x1, y1 in boxes:
        m = (xs[None, :] >= x0) & (xs[None, :] <= x1) & (xs[:, None] >= y0) & (xs[:, None] <= y1)
        lab[m] = OBSTACLE
    return lab, spec


def test_free_run():
    lab, spec = labels_room()
    assert events.free_run(lab, spec, 0.0, 0.0, 1.0, 0.0) == pytest.approx(0.8, abs=0.05)
    assert events.free_run(lab, spec, 0.0, 0.0, 0.0, 1.0) == pytest.approx(2.95, abs=0.06)


def test_bad_goal_is_the_inner_box_not_the_wall():
    lab, spec = labels_room()
    x, y = events.bad_goal(lab, spec, (-2.0, -2.0))
    assert 0.8 <= x <= 1.4 and -0.3 <= y <= 0.3


def test_barrier_spans_a_corridor_and_keeps_away_from_the_robot():
    # a 1.0 m corridor along x between two long boxes
    lab, spec = labels_room([(-2.5, 0.5, 2.5, 2.9), (-2.5, -2.9, 2.5, -0.5)])
    path = np.array([[-2.0, 0.0], [2.0, 0.0]])
    robot = (-2.0, 0.0, 0.0)
    d = events.narrowest_cross_section(lab, spec, path, robot, 0.2)
    assert d is not None and d.kind == "barrier"
    assert d.width_m == pytest.approx(1.0, abs=0.1)
    assert d.length == pytest.approx(d.width_m - 0.1, abs=1e-9)  # shorter than the gap: it falls to the floor
    assert 1.0 - 1e-9 <= d.x - robot[0] <= 2.5 + 1e-9
    assert abs(math.cos(d.yaw)) < 1e-6  # across the path


def test_open_floor_gets_a_box():
    lab, spec = labels_room([])
    d = events.narrowest_cross_section(lab, spec, np.array([[-2.0, -2.0], [2.0, -2.0]]), (-2.0, -2.0, 0.0), 0.2)
    assert d is not None and d.kind == "box"


def test_e1_fires_on_the_first_leg_and_e2_after(tmp_path):
    lab, spec = labels_room()
    eng = events.EventEngine(lab, spec, events.EventParams(e2_after_s=3.0))
    s, phys, nav = fake_session(tmp_path, events=eng)
    tb = Toolbox(s)
    assert tb.call("places_set", {"name": "far", "x": 2.0, "y": -2.0}).ok
    assert tb.call("mission_start", {"legs": [{"place": "far"}]}).ok
    assert eng.e1_armed
    for _ in range(6):
        tb.call("step_sim", {"seconds": 5})
        if eng.e2_fired_t is not None:
            break
    assert eng.e1_fired_t is not None and phys.props
    assert eng.e2_fired_t is not None and eng.e2_fired_t >= eng.e1_fired_t + 3.0
    s.log.close()
    kinds = [r["kind"] for r in logmod.read(tmp_path / "log.jsonl") if r["type"] == "event"]
    assert kinds.index("prop_drop") < kinds.index("slip_start")
    assert kinds.count("prop_drop") == 1


def test_barrier_is_lifted_after_the_first_leg(tmp_path):
    lab, spec = labels_room()
    eng = events.EventEngine(lab, spec, events.EventParams(e2_after_s=3.0, lift_after_s=40.0))
    s, phys, nav = fake_session(tmp_path, events=eng)
    tb = Toolbox(s)
    assert tb.call("places_set", {"name": "far", "x": 2.0, "y": -2.0}).ok
    assert tb.call("mission_start", {"legs": [{"place": "far"}]}).ok
    for _ in range(12):
        tb.call("step_sim", {"seconds": 5})
        if eng.lifted:
            break
    assert eng.e1_fired_t is not None and eng.lifted and not phys.props
    assert not phys.occ[~phys.occ_base].any()
    s.log.close()
    kinds = [r["kind"] for r in logmod.read(tmp_path / "log.jsonl") if r["type"] == "event"]
    assert kinds.index("prop_drop") < kinds.index("prop_lifted")


def test_e1_is_not_armed_by_a_plain_goal_early(tmp_path):
    lab, spec = labels_room()
    eng = events.EventEngine(lab, spec)
    s, _, _ = fake_session(tmp_path, events=eng)
    tb = Toolbox(s)
    assert tb.call("nav_goto_pose", {"x": -1.0, "y": -2.0}).ok
    assert not eng.e1_armed


def test_event_seen_waits_for_the_stacks_map_not_a_clock(tmp_path):
    """`step_sim` returns `event_seen` only once the stack's own map holds the dropped prop. The
    fake stack never maps, so the drop alone never ends a step; cells painted into its map do."""
    lab, spec = labels_room()
    eng = events.EventEngine(lab, spec, events.EventParams(e2_after_s=1e9))
    s, phys, nav = fake_session(tmp_path, events=eng)
    tb = Toolbox(s)
    assert tb.call("places_set", {"name": "far", "x": 2.0, "y": -2.0}).ok
    assert tb.call("mission_start", {"legs": [{"place": "far"}]}).ok
    reasons = []
    for _ in range(8):
        reasons.append(json.loads(tb.call("step_sim", {"seconds": 2}).text)["stopped_because"])
        if eng.e1_fired_t is not None and s.t >= eng.e1_fired_t + 3.0:
            break
    assert eng.e1_fired_t is not None and s.t >= eng.e1_fired_t + 3.0
    assert "event_seen" not in reasons and not eng.seen, reasons
    g = nav.grid
    iy, ix = events.outline_cells(eng.drop, g.data.shape, g.res, g.origin, 0.0)
    assert len(iy) >= eng.params.seen_min_cells
    g.data[iy, ix] = nav.WALL  # the scan has now mapped it
    out = json.loads(tb.call("step_sim", {"seconds": 2}).text)
    assert out["stopped_because"] == "event_seen" and eng.seen
    assert out["ran_s"] <= 0.11
    again = json.loads(tb.call("step_sim", {"seconds": 0.5}).text)
    assert again["stopped_because"] != "event_seen"
    s.log.close()
    kinds = [r["kind"] for r in logmod.read(tmp_path / "log.jsonl") if r["type"] == "event"]
    assert kinds.count("prop_seen") == 1 and kinds.index("prop_drop") < kinds.index("prop_seen")


def test_outline_cells_cover_the_prop_only():
    d = events.Drop("barrier", 0.0, 0.0, 0.0, 1.0, 0.9)
    iy, ix = events.outline_cells(d, (40, 40), 0.05, (-1.0, -1.0), 0.0)
    xs, ys = -1.0 + (ix + 0.5) * 0.05, -1.0 + (iy + 0.5) * 0.05
    assert 20 * 4 <= len(ix) <= 20 * 6  # 1.0 m long, 0.25 m thick (centres on the edge may count)
    assert xs.min() > -0.5 and xs.max() < 0.5 and ys.min() >= -0.125 - 1e-9 and ys.max() <= 0.125 + 1e-9
    far = events.Drop("box", 5.0, 5.0, 0.0, 0.4, 3.0)
    assert len(events.outline_cells(far, (40, 40), 0.05, (-1.0, -1.0), 0.1)[0]) == 0


def test_e1_skips_a_short_first_leg_and_fires_on_the_next_long_one(tmp_path):
    """A live agent's first place is often a metre off: the barrier waits for the next goal with
    `min_driven_m` driven toward it and `min_path_left_m` left, and lifts once that goal is done."""
    lab, spec = labels_room()
    eng = events.EventEngine(lab, spec, events.EventParams(e2_after_s=1e9, lift_after_s=1e9))
    s, phys, nav = fake_session(tmp_path, events=eng)
    tb = Toolbox(s)
    assert tb.call("places_set", {"name": "near", "x": -1.0, "y": -2.0}).ok
    assert tb.call("places_set", {"name": "far", "x": 2.0, "y": 2.0}).ok
    assert tb.call("mission_start", {"legs": [{"place": "near"}, {"place": "far"}]}).ok
    leg_at_drop = None
    for _ in range(20):
        tb.call("step_sim", {"seconds": 3})
        if eng.e1_fired_t is not None and leg_at_drop is None:
            leg_at_drop = nav.mission_status()["leg"]
        if eng.e1_fired_t is not None and nav.mission_status()["phase"] != "running":
            break
    assert eng.e1_fired_t is not None and leg_at_drop == 1
    assert eng.drop_goal is not None and eng.drop_goal[:2] == pytest.approx((2.0, 2.0))
