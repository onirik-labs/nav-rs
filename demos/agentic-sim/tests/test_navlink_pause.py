"""`NavLink.tick`'s own logic, without the extension: a lost localiser pauses the goal and a
recovered one resumes it; slipped (unconfirmed) scans are kept out of the map. The stack's calls
are stubbed; only the link's decisions are under test."""

import types

import pytest

from agentic_sim import navlink


@pytest.fixture(autouse=True)
def no_extension(monkeypatch):
    monkeypatch.setattr(navlink, "compose", lambda a, b: tuple(a))


class Nav:
    """A navigator that records pause/resume and keeps a goal held."""

    def __init__(self):
        self.state = "following"
        self.path_revision = 1
        self.abort_reason = None
        self.calls = []

    def pause(self):
        self.calls.append("pause")
        self.state = "paused_teleop"

    def resume(self, t):
        self.calls.append("resume")
        self.state = "following"

    def tick(self, est, t, crop, crop_seq=0):
        return types.SimpleNamespace(cmd=(0.2, 0.0), turn_to=None, fell_back=False)

    def judged(self, verdict, reason, t):
        pass


def bare_link():
    """A `NavLink` with no extension behind it: `localise` is driven by `script` (a list of
    `(loc_state, since_confirmed)`, one per scan), everything else is a stub."""
    link = navlink.NavLink.__new__(navlink.NavLink)
    link.p = navlink.LinkParams(footprint={"radius_m": 0.2}, limits={"v_max": 0.3, "w_max": 1.0})
    link.nav = Nav()
    link.loc = object()
    link.loc_state, link.since_confirmed = "ok", 0
    link.loc_status, link.last_correction = {}, {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0, "at_s": None}
    link.held_for_loc, link.turn_target, link.ticks, link.goal_rev0, link.tick_rev = False, None, 0, 0, 0
    link.speed, link.est, link.crop, link.crop_seq = [], (0.0, 0.0, 0.0), None, 0
    link.integrated = []
    link.script = []

    def localise(points, odom, t):
        link.loc_state, link.since_confirmed = link.script.pop(0)

    link.localise = localise
    link.estimate = lambda odom: tuple(odom)
    link.integrate_scan = lambda pose, scan: link.integrated.append(link.now)
    link._crop = lambda t: None
    link._serve = lambda t: None
    link._guard = lambda cmd, turn_to: types.SimpleNamespace(cmd=cmd, verdict="admit", reason=None)
    link._mission_tick = lambda t: None
    return link


def run(link, states):
    link.script = list(states)
    for i in range(len(states)):
        link.tick((0.0, 0.0, 0.0), 0.1 * (i + 1), scan=object(), scan_points=[])


def test_a_lost_localiser_pauses_the_goal_and_a_found_one_resumes_it():
    link = bare_link()
    run(link, [("ok", 0), ("lost", 40), ("lost", 41)])
    assert link.nav.calls == ["pause"] and link.held_for_loc and link.nav.state == "paused_teleop"
    run(link, [("ok", 0)])
    assert link.nav.calls == ["pause", "resume"] and not link.held_for_loc


def test_a_goal_sent_while_lost_is_held_as_well():
    """The hold is decided each tick: a goal sent while the localiser is still lost (the first one
    already paused) is paused too, not driven on the lost estimate."""
    link = bare_link()
    run(link, [("lost", 40)])
    assert link.nav.calls == ["pause"] and link.held_for_loc
    link.nav.state = "planning"  # a new goal, sent while still lost
    run(link, [("lost", 41)])
    assert link.nav.calls == ["pause", "pause"] and link.nav.state == "paused_teleop"
    run(link, [("ok", 0)])
    assert link.nav.calls == ["pause", "pause", "resume"] and not link.held_for_loc


def test_only_confirmed_scans_are_mapped():
    link = bare_link()
    run(link, [("ok", 0), ("ok", 1), ("degraded", 5), ("lost", 40), ("ok", 0)])
    assert link.integrated == [0.1, 0.5]
    link.loc = None  # bootstrapping: every scan builds the map the localiser will need
    link.script = []
    link.localise = lambda points, odom, t: None
    link.integrated.clear()
    link.tick((0.0, 0.0, 0.0), 1.0, scan=object(), scan_points=[])
    assert link.integrated == [1.0]
