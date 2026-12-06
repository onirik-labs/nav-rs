import math

import numpy as np
import pytest

import nav_rs
from conftest import BOX

START, GOAL = (-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)
PARAMS = {"footprint": BOX}


def make(world, **extra):
    return nav_rs.Sim(world, START, {**PARAMS, **extra})


def test_a_new_sim_is_idle_at_its_start(world):
    sim = make(world)
    assert (sim.state, sim.abort_reason, sim.goal, sim.time_s) == ("idle", None, None, 0.0)
    assert sim.pose == START
    assert sim.world.width == world.width and sim.crop.res == world.res
    assert sim.params["footprint"] == BOX, "the footprint is in every part"
    assert sim.params["guard"]["footprint"] == BOX and sim.params["cost"]["footprint"] == BOX


def test_the_stack_reaches_a_goal_round_the_wall(world):
    sim = make(world)
    sim.set_goal(GOAL)
    assert sim.state == "following" and sim.path.shape[1] == 2
    assert sim.run(120.0) == "succeeded"
    assert math.hypot(sim.pose[0] - 2.0, sim.pose[1]) < 0.3


def test_step_reports_what_the_tick_did(world):
    sim = make(world)
    sim.set_goal(GOAL)
    ticks = [sim.step() for _ in range(60)]
    last = ticks[-1]
    assert last.t_s == pytest.approx(60 * 0.05) and last.owner == "nav" and last.state == "following"
    assert last.verdict == "admit" and last.reason is None and not last.contact
    assert ticks[0].pose != last.pose and last.cmd[0] > 0.0
    assert "Tick(" in repr(last)


def test_an_unreachable_goal_raises_plan_error_and_aborts(world):
    sim = make(world)
    with pytest.raises(nav_rs.PlanError) as e:
        sim.set_goal((0.0, 0.0, 0.0))  # inside the wall
    assert e.value.code in (4, 5)
    assert sim.state == "aborted" and sim.abort_reason == "no_path"


def test_cancel(world):
    sim = make(world)
    sim.set_goal(GOAL)
    sim.cancel()
    assert sim.state == "canceled"


def test_mppi_runs_the_loop_too(world):
    sim = make(world, controller={"kind": "mppi", "mppi": {"samples": 100, "steps": 10, "budget": 1.0e6}})
    assert sim.params["controller"]["kind"] == "mppi"
    sim.set_goal(GOAL)
    assert sim.run(150.0) == "succeeded"


def test_teleop_pauses_the_goal_and_resume_continues(world):
    sim = make(world)
    sim.set_goal(GOAL)
    for _ in range(20):
        sim.step()
    sim.teleop((0.1, 0.0))
    tick = sim.step()
    assert tick.owner == "teleop" and sim.state == "paused_teleop"
    sim.resume()
    assert sim.state == "following"


def test_estop_holds_the_base(world):
    sim = make(world)
    sim.set_goal(GOAL)
    sim.set_estop(True)
    for _ in range(40):
        tick = sim.step()
    assert tick.owner == "estop" and tick.cmd == (0.0, 0.0)


def test_a_twist_of_the_callers_goes_through_the_guard(world):
    sim = make(world)
    contacts = stopped = 0
    for _ in range(2400):
        tick = sim.step_with((0.3, 0.0))  # straight at the wall, forever
        contacts += tick.contact
        stopped += tick.verdict == "stopped"
    assert contacts == 0 and stopped > 0
    assert sim.pose[0] < -0.3, "held short of the wall"
    assert tick.asked == (0.3, 0.0) and tick.cmd == (0.0, 0.0)
    assert sim.state == "idle", "the goal's state is left alone"


def test_the_same_twist_in_an_open_room_is_not_stopped():
    sim = nav_rs.Sim(nav_rs.room(6.0, 0.05), START, PARAMS)
    verdicts = {sim.step_with((0.3, 0.0)).verdict for _ in range(200)}
    assert verdicts <= {"admit", "slowed"} and sim.pose[0] > 0.0, "the wall, not the twist, is what stops it"


def test_set_world_shows_a_new_obstacle_to_the_guard():
    empty = nav_rs.room(6.0, 0.05)
    sim = nav_rs.Sim(empty, (-1.0, 0.0, 0.0), PARAMS)
    assert sim.step_with((0.3, 0.0)).verdict == "admit"
    sim.set_world(nav_rs.room(6.0, 0.05, [(-0.6, -1.0, -0.5, 1.0)]))
    verdicts = {sim.step_with((0.3, 0.0)).verdict for _ in range(60)}
    assert "stopped" in verdicts


def test_params_are_validated(world):
    with pytest.raises(ValueError):
        nav_rs.Sim(world, START, {"dt_s": -1.0})
    with pytest.raises(ValueError):
        nav_rs.Sim(world, START, {"controller": {"kind": "teleport"}})
    with pytest.raises(ValueError):
        nav_rs.Sim(world, START, {"nonsense": 1})


def test_room_builds_walls_and_checks_its_arguments():
    r = nav_rs.room(2.0, 0.1, [(-0.1, -0.1, 0.1, 0.1)])
    assert (r.width, r.height) == (20, 20) and r.at(0.0, 0.0) > 0 and r.at(0.8, 0.8) <= 0
    with pytest.raises(ValueError):
        nav_rs.room(1.0, 0.0)


def test_default_params_round_trip_into_the_constructors():
    for name in ("cost", "plan", "follow", "limits", "guard", "mppi", "sim"):
        d = nav_rs.default_params(name)
        assert isinstance(d, dict) and d
    sim = nav_rs.Sim(nav_rs.room(6.0, 0.05), START, nav_rs.default_params("sim"))
    assert sim.params == nav_rs.default_params("sim")
    nav_rs.Follower(nav_rs.default_params("follow"))
    nav_rs.Mppi(nav_rs.default_params("mppi"))
    with pytest.raises(ValueError):
        nav_rs.default_params("nope")
