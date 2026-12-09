"""The storyboard from a synthetic log: the speed map finds the beats from the events, the take
lasts 60 to 90 s of video, the GIF highlights cut has the expected frame count, the GIF auto-fit
ladder runs in its documented order (the encoder is stubbed). No ffmpeg, no rendering."""

import pytest

from agentic_sim import encode, render


def synthetic_run(t_end=300.0):
    ticks = [{"t": round(i * 0.05, 5)} for i in range(int(t_end / 0.05) + 1)]
    tools = [
        {"name": "nav_goto_pose", "t0": 2.0, "t1": 2.0, "ok": True, "args": {}},
        {"name": "camera_sweep", "t0": 80.0, "t1": 88.0, "ok": True, "args": {}},
        {"name": "speed_zones_set", "t0": 95.0, "t1": 95.0, "ok": True, "args": {}},
        {"name": "mission_start", "t0": 96.0, "t1": 96.0, "ok": True, "args": {}},
    ]
    events = [
        {"t": 110.0, "kind": "prop_drop", "data": {}},
        {"t": 114.0, "kind": "blocked_raised", "data": {}},
        {"t": 120.0, "kind": "blocked_resolved", "data": {}},
        {"t": 140.0, "kind": "slip_start", "data": {}},
        {"t": 142.0, "kind": "slip_end", "data": {}},
        {"t": 200.0, "kind": "refusal", "data": {"goal": [4.2, 0.1, 0.0], "refusal": {"reason": "occupied"}}},
    ]
    return render.Run(header={}, ticks=ticks, tools=tools, events=events, narrates=[], paths=[], maps=[],
                      zones=[], places=[], end=None)


def test_speed_map_covers_the_run_and_finds_the_beats():
    run = synthetic_run()
    segs = render.speed_map(run)
    assert segs[0].t0 == run.t_start and segs[-1].t1 == run.t_end
    for a, b in zip(segs[:-1], segs[1:]):
        assert a.t1 == pytest.approx(b.t0), "no gap, no overlap"
    beats = {s.beat for s in segs}
    assert {"transit", "look", "mission", "drop", "blocked", "slip", "refusal"} <= beats
    drop = next(s for s in segs if s.beat == "drop")
    assert drop.speed == pytest.approx(0.5) and drop.t0 == pytest.approx(109.5)
    slip = next(s for s in segs if s.beat == "slip")
    assert slip.speed == pytest.approx(2.0)
    transit = {s.speed for s in segs if s.beat == "transit"}
    assert len(transit) == 1 and 2.0 <= transit.pop() <= 30.0


def test_take_length_is_in_budget():
    for t_end in (240.0, 300.0, 420.0):
        d = render.duration(render.speed_map(synthetic_run(t_end)))
        assert render.MIN_S <= d <= render.MAX_S, (t_end, d)


def test_frame_times_are_a_pure_function_of_the_segments():
    segs = render.speed_map(synthetic_run())
    a = render.frame_times(segs)
    b = render.frame_times(render.speed_map(synthetic_run()))
    assert a == b
    ts = [t for t, _, _ in a]
    assert ts == sorted(ts)
    assert len(a) == pytest.approx(sum(s.video_s for s in segs) * render.FPS, abs=len(segs))


def test_gif_cut_has_four_beats_and_fits_the_frame_count():
    beats = render.gif_beats(synthetic_run())
    assert [b.title for b in beats] == ["explore", "blocked, resolved", "slip corrected", "refusal repaired"]
    assert beats[0].speed == 8.0 and all(b.speed == 2.0 for b in beats[1:])
    assert render.gif_frame_count(beats) == 160
    assert render.gif_frame_count(render.gif_beats(synthetic_run(), explore_s=3.0)) == 150


def test_gif_beats_skip_what_did_not_happen():
    run = synthetic_run()
    run.events = [e for e in run.events if e["kind"] != "slip_start"]
    assert "slip corrected" not in [b.title for b in render.gif_beats(run)]


def test_auto_fit_ladder_order():
    steps = list(encode.ladder())
    assert [(s.fps, s.width, s.colours, s.explore_s) for s in steps] == [
        (10, 480, 256, 4.0),
        (8, 480, 256, 4.0),
        (8, 432, 256, 4.0),
        (8, 384, 256, 4.0),
        (8, 384, 128, 4.0),
        (8, 384, 128, 3.0),
    ]


def test_fit_gif_stops_at_the_first_fit_and_fails_with_every_try():
    sizes = iter([9_500_000, 8_600_000, 7_900_000, 1, 1, 1])
    calls = []

    def fake(s):
        calls.append(s)
        return next(sizes)

    s, size, tried = encode.fit_gif(fake)
    assert size == 7_900_000 and len(tried) == 3 and s.width == 432 and s.fps == 8
    with pytest.raises(RuntimeError, match="does not fit"):
        encode.fit_gif(lambda s: encode.GIF_BUDGET + 1)


def test_gif_beats_are_in_time_order_and_skip_the_turn_room_refusals():
    run = synthetic_run()
    run.events.insert(0, {"t": 20.0, "kind": "refusal", "data": {"refusal": {"reason": "turn_blocked"}}})
    run.events.insert(0, {"t": 50.0, "kind": "refusal", "data": {"refusal": {"reason": "occupied"}}})  # before any leg
    run.events.append({"t": 100.0, "kind": "mission_leg", "data": {"leg": 0}})
    beats = render.gif_beats(run)
    assert [b.t0 for b in beats] == sorted(b.t0 for b in beats)
    assert beats[-1].title == "refusal repaired" and beats[-1].t0 == pytest.approx(199.0)


def test_gif_caption_keeps_the_last_narration_never_a_tool_name():
    run = synthetic_run()
    assert render.gif_caption(run, 120.0) == ""
    run.narrates.append({"t": 10.0, "text": "heading west"})
    assert render.gif_caption(run, 120.0) == "heading west"
