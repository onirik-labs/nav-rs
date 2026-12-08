"""A blocked goal handed to the caller, and a goal refused before it is planned.

    python examples/agentic_loop.py

The simulator runs through the navigator with `on_block = "ask"`: when its own recovery runs
out it parks and reports why, with the choices it can carry out, instead of aborting or standing
against what blocks it. Here a wall drops across the way, the report is printed and answered
with `"abandon"`. Then `check_goal` says why a goal on that wall is refused, and where the
nearest free spot is, before anything is planned.
"""

import nav_rs

START = (-1.8, 0.0, 0.0)
GOAL = (1.8, 0.0, 0.0)
WALL = (0.6, -4.0, 0.7, 4.0)


def main(verbose=False):
    say = print if verbose else (lambda *a: None)
    box = nav_rs.reference_footprint()
    world = nav_rs.room(8.0, 0.05)
    sim = nav_rs.Sim(world, START, {"footprint": box, "navigator": {"on_block": "ask"}})
    sim.set_goal(GOAL)
    for _ in range(60):
        sim.step()
    sim.set_world(nav_rs.room(8.0, 0.05, [WALL]))  # the way is shut

    ticks = 0
    while sim.state == "following" and ticks < 600:
        sim.step()
        ticks += 1
    assert sim.state == "blocked", sim.state
    report = sim.report
    say(f"blocked after {ticks} more ticks: {report['cause']} at {report['blocked_at']}")
    for option in report["options"]:
        say(f"  {option['choice']:8} feasible={option['feasible']}")
    choices = {o["choice"]: o["feasible"] for o in report["options"]}
    assert set(choices) == {"reroute", "wait", "resume", "abandon"}
    assert not choices["reroute"], "there is no way round a wall across the room"

    try:
        sim.resolve(report["seq"] + 1, "abandon")
        stale_refused = False
    except ValueError as e:
        stale_refused = True
        say(f"an old report is refused: {e}")
    sim.resolve(report["seq"], "abandon")
    say(f"answered: {sim.state} ({sim.abort_reason})")
    assert (sim.state, sim.abort_reason) == ("aborted", "given_up")

    on_the_wall = (0.65, 0.0, 0.0)
    try:
        nav_rs.check_goal(on_the_wall, sim.pose, sim.world, footprint=box)
        refusal = None
    except nav_rs.GoalRefusal as e:
        refusal = e
        say(f"refused: {e}")
    assert refusal is not None and refusal.reason == "occupied"
    assert refusal.nearest_free is not None

    return {
        "blocked_cause": report["cause"],
        "stale_refused": stale_refused,
        "state": sim.state,
        "abort_reason": sim.abort_reason,
        "refusal": refusal.reason,
        "nearest_free": refusal.nearest_free,
    }


if __name__ == "__main__":
    for key, value in main(verbose=True).items():
        print(f"{key}: {value}")
