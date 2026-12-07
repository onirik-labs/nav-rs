"""The README's Python quick start, then the same sim driven to the goal by the stack itself.

    python examples/quickstart.py

A 6 m room with a wall across it and a gap at the top. One twist of your own goes through the
guard with `Sim.step_with`; then `Sim.set_goal` and `Sim.run` let the planner, the controller and
the guard take the base round the wall.
"""

import nav_rs

START = (-2.0, 0.0, 0.0)
GOAL = (2.0, 0.0, 0.0)


def main():
    world = nav_rs.room(6.0, 0.05, [(-0.1, -3.0, 0.1, 1.5)])  # int8 log-odds grid, numpy inside
    cost = nav_rs.costmap(world, {"footprint": nav_rs.reference_footprint()})
    path = nav_rs.plan(cost, START, GOAL)  # (N, 2) array, raises PlanError
    sim = nav_rs.Sim(world, START)
    tick = sim.step_with((0.2, 0.0))  # your own twist (v, w): guarded, muxed, integrated

    sim.set_goal(GOAL)
    state = sim.run(120.0)
    return {
        "state": state,
        "pose": sim.pose,
        "time_s": sim.time_s,
        "path_points": len(path),
        "verdict": tick.verdict,
    }


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key}: {value}")
