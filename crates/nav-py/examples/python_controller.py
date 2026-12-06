"""A plain Python callable as the controller inside the simulator, with the guard on its output.

The callable sees an observation and returns a twist `(v, w)`. It can be anything: a hand-written
rule, a search, a learned policy. `Sim.step_with` runs the twist through the same guard the
stack's own controllers pass through, so a policy proposes and the guard disposes.

    python examples/python_controller.py

Two policies cross the same room with a wall in it:

* `straight_at_goal` ignores the map and drives at the goal. The guard stops it short of the wall.
* `follow_waypoints` walks a planned path, with nothing but arithmetic of its own, and arrives.
"""

import math

import nav_rs

START = (-2.0, 0.0, 0.0)
GOAL = (2.0, 0.0, 0.0)
# A wall across the room's middle, with a gap at the top.
WALLS = [(-0.1, -3.0, 0.1, 1.5)]
LIMITS = {"v_max": 0.3, "w_max": 0.8}


def make_world():
    return nav_rs.room(6.0, 0.05, WALLS)


def drive_towards(pose, target, v_max=0.3, w_max=0.8):
    """Turn towards `target`, then drive at it: the whole of the policies' skill."""
    x, y, th = pose
    bearing = math.atan2(target[1] - y, target[0] - x)
    err = math.atan2(math.sin(bearing - th), math.cos(bearing - th))
    w = max(-w_max, min(w_max, 2.0 * err))
    v = v_max * max(0.0, math.cos(err)) if abs(err) < 0.6 else 0.0
    return v, w


def straight_at_goal(sim):
    return drive_towards(sim.pose, GOAL)


class FollowWaypoints:
    """Drives to each point of a planned path in turn."""

    def __init__(self, path, reach_m=0.25):
        self.path, self.reach_m, self.i = path, reach_m, 1

    def __call__(self, sim):
        x, y, _ = sim.pose
        while self.i < len(self.path) - 1 and math.hypot(*(self.path[self.i] - (x, y))) < self.reach_m:
            self.i += 1
        return drive_towards(sim.pose, self.path[self.i])


def run(policy, world, max_s=120.0, goal_tol_m=0.15):
    """Run `policy` in a fresh sim; what happened, as a dict."""
    sim = nav_rs.Sim(world, START, {"footprint": nav_rs.reference_footprint(), "limits": LIMITS})
    stops = contacts = 0
    ticks = int(max_s / sim.params["dt_s"])
    for _ in range(ticks):
        tick = sim.step_with(policy(sim))
        stops += tick.verdict == "stopped"
        contacts += tick.contact
        if math.hypot(tick.pose[0] - GOAL[0], tick.pose[1] - GOAL[1]) < goal_tol_m:
            break
    x, y, _ = sim.pose
    return {
        "reached": math.hypot(x - GOAL[0], y - GOAL[1]) < goal_tol_m,
        "stopped_ticks": stops,
        "contact_ticks": contacts,
        "pose": sim.pose,
        "time_s": sim.time_s,
    }


def main():
    world = make_world()
    cost = nav_rs.costmap(world, {"footprint": nav_rs.reference_footprint()})
    path = nav_rs.plan(cost, START, GOAL, plan={"footprint": nav_rs.reference_footprint()})
    return {
        "straight_at_goal": run(straight_at_goal, world),
        "follow_waypoints": run(FollowWaypoints(path), world),
    }


if __name__ == "__main__":
    for name, result in main().items():
        print(f"{name}: {result}")
