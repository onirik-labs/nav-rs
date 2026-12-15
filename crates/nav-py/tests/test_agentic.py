"""The navigator, goal checks, places, missions, speed zones, mapping and localisation."""

import math
import os

import numpy as np
import pytest

import nav_rs
from conftest import BOX

OPEN = nav_rs.room(8.0, 0.05)
# Two rooms joined by a doorway, closed by four outer walls: a world a scan can be matched in.
ROOMS = nav_rs.room(
    8.0,
    0.05,
    [
        (-0.1, -4.0, 0.1, -1.2),
        (-0.1, 0.4, 0.1, 4.0),
        (0.1, 1.0, 2.2, 1.1),
        (-4.0, -4.0, 4.0, -3.9),
        (-4.0, 3.9, 4.0, 4.0),
        (-4.0, -4.0, -3.9, 4.0),
        (3.9, -4.0, 4.0, 4.0),
    ],
)


def close(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def test_pose_algebra_round_trips():
    a, b = (1.0, 2.0, 0.7), (-0.5, 3.0, -2.0)
    assert close(nav_rs.compose(a, nav_rs.inverse(a)), (0.0, 0.0, 0.0))
    assert close(nav_rs.compose(a, nav_rs.between(a, b)), b)
    assert close(nav_rs.compose((1.0, 2.0, math.pi / 2), (1.0, 0.0, 0.0)), (1.0, 3.0, math.pi / 2))


@pytest.mark.parametrize("name", ["navigator", "goal_check", "mission", "localize", "mapper", "sensor", "slip"])
def test_the_new_parameter_sets_have_defaults(name):
    assert isinstance(nav_rs.default_params(name), dict)


def test_the_sim_parameters_carry_the_navigator_the_sensor_and_the_slip():
    p = nav_rs.default_params("sim")
    assert p["navigator"] is None and p["sensor"]["rays"] > 0 and p["slip"]["v_gain"] == 0.0


def test_a_speed_zone_limits_a_command_inside_it(open_crop):
    zones = nav_rs.SpeedZones([([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)], 0.1)], revision=3)
    assert (len(zones), zones.revision) == (1, 3)
    assert zones.limit_at(0.0, 0.0) == 0.1 and zones.limit_at(2.0, 0.0) is None
    out = nav_rs.guard((0.3, 0.0), (0.0, 0.0, 0.0), open_crop, {"footprint": BOX}, speed_zones=zones)
    assert out.verdict == "limited" and out.cmd[0] == pytest.approx(0.1)
    free = nav_rs.guard((0.3, 0.0), (0.0, 0.0, 0.0), open_crop, {"footprint": BOX})
    assert free.verdict == "admit"
    with pytest.raises(ValueError, match="limit"):
        nav_rs.SpeedZones([([(0, 0), (1, 0), (1, 1)], 0.0)])


def test_a_controller_says_whether_it_steers_round_a_block():
    assert not nav_rs.Follower(footprint=BOX).avoids
    assert nav_rs.Mppi(footprint=BOX).avoids


def test_a_goal_on_a_wall_is_refused_with_the_nearest_free_spot(world):
    with pytest.raises(nav_rs.GoalRefusal) as e:
        nav_rs.check_goal((0.0, -1.0, 0.0), (-2.0, 0.0, 0.0), world, footprint=BOX)
    r = e.value
    assert r.reason == "occupied" and "at" in r.detail and r.nearest_free is not None
    assert "occupied" in str(r)
    assert nav_rs.check_goal((2.0, 0.0, 0.0), (-2.0, 0.0, 0.0), world, footprint=BOX) is None


@pytest.mark.parametrize(
    "goal, pose, grid, kwargs, reason",
    [
        ((float("nan"), 0.0, 0.0), (0.0, 0.0, 0.0), True, {}, "not_finite"),
        ((1.0, 0.0, 0.0), None, True, {}, "no_pose"),
        ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), False, {}, "no_map"),
        ((9.0, 0.0, 0.0), (0.0, 0.0, 0.0), True, {}, "off_map"),
        ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), True, {"pose_age_s": 10.0}, "stale_pose"),
        ((2.0, 0.0, 0.0), (0.0, 0.0, 0.0), True, {"params": {"max_goal_m": 1.0}}, "too_far"),
        ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), True, {"keepouts": [(1.0, 0.0, 0.3)]}, "in_keepout"),
    ],
)
def test_check_goal_names_each_refusal(goal, pose, grid, kwargs, reason):
    with pytest.raises(nav_rs.GoalRefusal) as e:
        nav_rs.check_goal(goal, pose, OPEN if grid else None, footprint=BOX, **kwargs)
    assert e.value.reason == reason


def test_places_are_set_found_saved_and_loaded(tmp_path):
    places = nav_rs.Places([{"name": "dock", "x_m": 1.0, "y_m": 2.0, "yaw_deg": 90.0}])
    places.set("desk", (3.0, -1.0, 0.0))
    places.set(" Dock ", (1.5, 2.0, 0.0))  # the same place: replaced where it stands
    assert places.names() == ["Dock", "desk"] and len(places) == 2
    assert places.pose("dock") == (1.5, 2.0, 0.0)
    assert places.find("DESK")["x_m"] == 3.0 and places.find("sofa") is None
    with pytest.raises(KeyError):
        places.pose("sofa")
    target = tmp_path / "places.json"
    places.save(str(target))
    again = nav_rs.Places.load(str(target))
    assert again.as_list() == places.as_list()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["places.json"], "no temporary file is left"
    assert places.remove("desk") and not places.remove("desk")
    with pytest.raises(ValueError, match="named"):
        nav_rs.Places([{"name": "door", "x_m": 0, "y_m": 0, "yaw_deg": 0}] * 2)


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name != "posix", reason="unix links")
def test_places_save_does_not_follow_a_link_at_the_temporary_name(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("untouched")
    (tmp_path / ".places.json.tmp").symlink_to(victim)
    places = nav_rs.Places([{"name": "dock", "x_m": 1.0, "y_m": 2.0, "yaw_deg": 90.0}])
    places.save(str(tmp_path / "places.json"))
    assert victim.read_text() == "untouched"
    assert nav_rs.Places.load(str(tmp_path / "places.json")).names() == ["dock"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["places.json", "victim.txt"]


def test_a_host_loop_drives_the_navigator_to_its_goal():
    """The host contract by hand: serve the plan, tick, guard, tell the verdict."""
    nav = nav_rs.Navigator(footprint=BOX)
    cost = nav_rs.costmap(OPEN, {"footprint": BOX})
    pose, dt = (-1.5, 0.0, 0.0), 0.05
    assert not nav.holds_goal
    nav.set_goal((1.5, 0.5, 0.0), 0.0)
    assert nav.state == "planning" and nav.holds_goal
    for i in range(1200):
        now = i * dt
        req = nav.plan_request(now)
        if req is not None:
            path = nav_rs.plan(cost, pose, req["goal"])
            nav.plan_result(req["seq"], path, pose, now)
        crop = nav_rs.crop_costmap(OPEN, pose[0], pose[1], 80, {"footprint": BOX})
        step = nav.tick(pose, now, crop, crop_seq=i)
        out = nav_rs.guard(step.cmd, pose, crop, {"footprint": BOX}, turn_to=step.turn_to)
        nav.judged(out.verdict, out.reason, now)
        if nav.state != "following":
            break
        v, w = out.cmd
        x, y, th = pose
        pose = (x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th + w * dt)
    assert nav.state == "succeeded" and not nav.holds_goal, nav.state
    assert math.hypot(pose[0] - 1.5, pose[1] - 0.5) < 0.3
    assert nav.path_revision == 1 and nav.path.shape[1] == 2


def test_the_navigator_refuses_bad_answers():
    nav = nav_rs.Navigator(footprint=BOX)
    with pytest.raises(ValueError, match="not blocked"):
        nav.resolve(0, "abandon", 0.0)
    with pytest.raises(ValueError, match="reroute, wait, resume or abandon"):
        nav.resolve(0, "give up", 0.0)
    with pytest.raises(ValueError, match="rpp"):
        nav_rs.Navigator(controller="other")
    nav.set_goal((1.0, 0.0, 0.0), 0.0)
    req = nav.plan_request(0.0)
    with pytest.raises(ValueError, match="exactly one"):
        nav.plan_result(req["seq"], None, (0.0, 0.0, 0.0), 0.0)
    with pytest.raises(ValueError, match="stop needs"):
        nav.judged("stopped", None, 0.0)
    # A crop with no number: every crop after the first would be the same one, never counted.
    crop = nav_rs.crop_costmap(OPEN, 0.0, 0.0, 40, {"footprint": BOX})
    with pytest.raises(ValueError, match="crop_seq"):
        nav.tick((0.0, 0.0, 0.0), 0.0, crop)
    nav.plan_result(req["seq"], None, (0.0, 0.0, 0.0), 0.0, error="goal_off_grid")
    assert (nav.state, nav.abort_reason) == ("aborted", "off_grid")


def test_a_blocked_goal_is_reported_and_abandoned():
    sim = nav_rs.Sim(OPEN, (-1.8, 0.0, 0.0), {"footprint": BOX, "navigator": {"on_block": "ask"}})
    sim.set_goal((1.8, 0.0, 0.0))
    for _ in range(60):
        sim.step()
    sim.set_world(nav_rs.room(8.0, 0.05, [(0.6, -4.0, 0.7, 4.0)]))
    for _ in range(600):
        if sim.step().state != "following":
            break
    assert sim.state == "blocked"
    r = sim.report
    assert r["cause"] == "path_blocked" and r["stop_reason"] is None
    assert [o["choice"] for o in r["options"]] == ["reroute", "wait", "resume", "abandon"]
    assert len(r["at"]) == 3 and r["since_s"] > 0.0
    with pytest.raises(ValueError, match="report in force"):
        sim.resolve(r["seq"] + 1, "abandon")
    sim.resolve(r["seq"], "abandon")
    assert (sim.state, sim.abort_reason, sim.report) == ("aborted", "given_up", None)


def test_a_two_leg_mission_runs_to_the_end_on_the_sim():
    sim = nav_rs.Sim(OPEN, (-1.5, 0.0, 0.0), {"footprint": BOX, "navigator": {}})
    mission = nav_rs.Mission(
        [{"label": "desk", "goal": (1.0, 0.0, 0.0), "dwell_s": 0.5}, {"goal": (1.0, 1.5, math.pi / 2)}]
    )
    assert mission.phase == {"phase": "idle", "leg": None}
    cmd = mission.start(sim.time_s)
    for _ in range(4000):
        if cmd[0] == "goto":
            sim.set_goal(cmd[1])
        elif cmd[0] == "cancel":
            sim.cancel()
        sim.step()
        cmd = mission.tick(sim, sim.time_s)
        if mission.phase["phase"] in ("done", "failed", "canceled"):
            break
    assert mission.phase["phase"] == "done", mission.phase
    assert [(r["leg"], r["end"]) for r in mission.records] == [(0, "reached"), (1, "reached")]
    with pytest.raises(TypeError):
        mission.tick(object(), 0.0)


def test_a_scan_maps_the_room_it_sees():
    sim = nav_rs.Sim(ROOMS, (-2.5, -2.0, math.pi / 2), {"footprint": BOX})
    scan = sim.scan()
    assert len(scan) == nav_rs.default_params("sensor")["rays"]
    pts = scan.points()
    assert pts.shape[1] == 2 and 0 < len(pts) <= len(scan)
    in_world = scan.points_in(sim.pose)
    assert np.all(np.abs(in_world) <= 4.0 + 0.1)
    mapper = nav_rs.Mapper(0.05, 160, 160, origin=(-4.0, -4.0))
    seen = mapper.integrate(sim.pose, scan)
    assert seen > 1000
    m = mapper.map
    assert m.at(-2.5, -1.0) <= 0, "floor in front of the sensor reads free"
    assert m.at(-3.925, -2.0) > 0, "the outer wall reads occupied"
    with pytest.raises(ValueError, match="diagonal"):
        mapper.integrate((1e4, 0.0, 0.0), scan)
    # A range at or under zero has no return: its no-return rays would clear backwards.
    for max_range in (0.0, -2.0, -1e300):
        with pytest.raises(ValueError, match="max_range"):
            nav_rs.RangeScan(np.full(8, np.inf), 0.0, 0.1, max_range)


def test_a_map_with_no_walls_is_refused_as_a_reference():
    with pytest.raises(ValueError, match="map refused"):
        nav_rs.Localizer(OPEN)


def test_a_search_the_localizer_cannot_afford_is_refused_before_it_starts():
    points = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    loc = nav_rs.Localizer(ROOMS)
    with pytest.raises(ValueError, match="window"):
        loc.update(points, (0.0, 0.0, 0.0), (50.0, math.pi))
    assert loc.status["updates"] == 0, "a refused window is no update"
    assert loc.update(points, (0.0, 0.0, 0.0), (1.0, math.radians(45.0)))["updates"] == 1
    # A yaw window past a half turn is a full turn; a window with no extent is refused.
    assert loc.update(points, (0.0, 0.0, 0.0), (0.2, 2.0 * math.pi))["updates"] == 2
    for bad in [(0.0, 0.5), (0.5, 0.0), (-1.0, 0.5)]:
        with pytest.raises(ValueError, match="window|xy_m|yaw_rad"):
            loc.update(points, (0.0, 0.0, 0.0), bad)
    fine = nav_rs.Localizer(ROOMS, {"coarse_xy_m": 1e-4})
    with pytest.raises(ValueError, match="window"):
        fine.update(points, (0.0, 0.0, 0.0))


def test_the_localizer_corrects_odometry_that_slips():
    sim = nav_rs.Sim(ROOMS, (-2.5, -2.0, math.pi / 2), {"footprint": BOX, "navigator": {}})
    sim.set_slip({"w_gain": 0.1})
    loc = nav_rs.Localizer(ROOMS, correction=nav_rs.between(sim.odom, sim.pose))
    assert loc.status["updates"] == 0
    sim.set_goal((-2.5, 1.5, math.pi / 2))
    status = None
    for i in range(1200):
        if i % 4 == 0:
            status = loc.update(sim.scan().points(), sim.odom)
            sim.set_correction(loc.correction)
        if sim.step().state != "following":
            break
    assert status["adopted"] > 0 and status["quality"] == "tracking", status
    believed, truth = sim.believed, sim.pose
    assert math.hypot(believed[0] - truth[0], believed[1] - truth[1]) < 0.15
    assert set(status["refused"]) >= {"too_few_points", "one_direction", "ambiguous"}


def test_frontier_goals_never_sit_on_the_base():
    seen = np.full((80, 80), nav_rs.GRID_UNKNOWN, dtype=np.int8)
    seen[20:60, 20:60] = -10
    grid = nav_rs.LogitGrid(seen, 0.05, origin=(-2.0, -2.0))
    found = nav_rs.frontiers(grid, (0.0, 0.0, 0.0), clearance=0.2)
    assert found and all(len(f.nearest) == 2 for f in found)
    goals = nav_rs.next_goals(grid, (0.0, 0.0, 0.0), clearance=0.2, reached_m=0.25)
    assert goals and all(math.hypot(g[0], g[1]) > 0.25 for g in goals)
    a = nav_rs.approach_goal(grid, found[0], clearance=0.2)
    assert a is not None and nav_rs.known_free(grid, a[0], a[1], 0.2)


def test_clear_around_frees_occupied_cells_and_keeps_unknown_ones():
    cells = np.full((40, 40), -10, dtype=np.int8)
    cells[20, 20] = 54
    cells[0, 0] = nav_rs.GRID_UNKNOWN
    grid = nav_rs.LogitGrid(cells, 0.05)
    cleared = nav_rs.clear_around(grid, 1.0, 1.0, 0.2)
    assert grid.at(1.025, 1.025) > 0 and cleared.at(1.025, 1.025) <= 0
    assert nav_rs.clear_around(grid, 0.0, 0.0, 2.0).at(0.01, 0.01) == nav_rs.GRID_UNKNOWN
