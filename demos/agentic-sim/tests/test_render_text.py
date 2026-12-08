"""The text a replay draws, from a synthetic run directory: a redaction map rewrites it once, at
load, so the captions, cards, place labels, GIF captions and the committed transcript all carry
the token the scrub check saw; and the barrier is sized from the logged drop. No mujoco, no
Pillow. The offending word is made up; the pattern list is the test's own."""

import json
import re

from agentic_sim import render

WORD = "zorblax"
PATS = [("test word", re.compile(WORD, re.IGNORECASE))]
REDACT = {WORD: "place 1"}


def write_run(d):
    recs = [
        {"type": "header", "schema": 1, "robot": "unicycle", "params": {}},
        *({"type": "tick", "t": round(i * 0.05, 5)} for i in range(400)),
        {"type": "tool", "seq": 1, "t0": 1.0, "t1": 1.0, "name": "places_set", "args": {"name": WORD},
         "ok": True, "reply": f'{{"saved": "{WORD}"}}', "image": None},
        {"type": "places", "t": 1.0, "places": {WORD: [1.0, 2.0, 0.0], "chair": [0.0, 0.0, 0.0]}},
        {"type": "narrate", "t": 2.0, "seq": 2, "text": f"heading for the {WORD.upper()} now"},
        {"type": "tool", "seq": 3, "t0": 3.0, "t1": 3.0, "name": "nav_goto_place", "args": {"name": WORD},
         "ok": True, "reply": "{}", "image": None},
        {"type": "event", "t": 4.0, "kind": "prop_drop", "data": {"kind": "barrier", "length": 1.1}},
        {"type": "event", "t": 5.0, "kind": "blocked_raised",
         "data": {"report": {"seq": 1, "cause": f"{WORD} in the way", "options": ["reroute", "wait"]}}},
        {"type": "event", "t": 6.0, "kind": "blocked_resolved", "data": {"seq": 1, "choice": "reroute"}},
        {"type": "event", "t": 9.0, "kind": "prop_drop", "data": {"kind": "box", "length": 0.4}},
        {"type": "event", "t": 10.0, "kind": "refusal",
         "data": {"goal": [1, 2, 0], "refusal": {"reason": "occupied", "nearest_free": [1.2, 2.0]}}},
    ]
    (d / "log.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    tr = [{"role": "assistant", "text": f"I will call it {WORD}", "thinking": "private"},
          {"role": "tool", "tool_result": f"saved {WORD}"}]
    (d / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in tr) + "\n", encoding="utf-8")
    (d / "render.json").write_text(json.dumps({"credits": ["scene by someone, CC-BY"]}), encoding="utf-8")


def drawn(run, credits=()):
    """What the frames draw over the whole run, through the frame code's own functions."""
    out = []
    for t in (0.5, 1.5, 2.5, 3.5, 5.5, 6.5, 10.5, 19.0):
        nar, calls, card = render.caption_at(run, t)
        out += [nar, *(c for c, _ in calls), render.gif_caption(run, t), *render.place_labels(run, t)]
        if card:
            out += [card["title"], *card["lines"]]
    return out


def test_without_a_map_every_place_the_word_reaches_is_caught(tmp_path):
    write_run(tmp_path)
    run = render.Run.load(tmp_path / "log.jsonl")
    hits, n = render.scrub_check(tmp_path, None, PATS)
    assert n == 0 and hits
    assert any(WORD in s.lower() for s in drawn(run))
    for s in drawn(run):  # every drawn string is among those the check reads
        if WORD in s.lower():
            assert s in render.frame_strings(run)


def test_a_redaction_map_reaches_the_frames_the_gif_and_the_transcript(tmp_path):
    write_run(tmp_path)
    hits, n = render.scrub_check(tmp_path, REDACT, PATS)
    assert hits == [] and n >= 8
    run = render.Run.load(tmp_path / "log.jsonl", REDACT)
    assert run.redactions > 0
    texts = drawn(run) + render.frame_strings(run)
    assert not any(WORD in s.lower() for s in texts)
    assert "place 1" in render.place_labels(run, 2.0)
    nar, calls, card = render.caption_at(run, 5.5)
    assert nar == "heading for the place 1 now" and card["title"] == "blocked: place 1 in the way"
    assert any("place 1" in c for c, _ in calls)
    dst = tmp_path / "out.jsonl"
    render.scrubbed_transcript(tmp_path / "transcript.jsonl", dst, REDACT)
    text = dst.read_text(encoding="utf-8")
    assert WORD not in text.lower() and "private" not in text and "place 1" in text


def test_the_barrier_is_sized_from_the_logged_drop(tmp_path):
    write_run(tmp_path)
    run = render.Run.load(tmp_path / "log.jsonl")
    assert render.barrier_length_at(run, 3.9) is None
    assert render.barrier_length_at(run, 4.0) == 1.1
    assert render.barrier_length_at(run, 15.0) == 1.1, "a box drop leaves the barrier as it was"


def test_an_unpublishable_take_renders_into_its_run_directory_only(tmp_path):
    from pathlib import Path

    run, asked = tmp_path / "run", Path("docs/media")
    assert render.output_dir({"publishable": True}, asked, run) == asked
    for header in ({"publishable": False}, {}, {"publishable": None}, {"publishable": "yes"}):
        assert render.output_dir(header, asked, run) == run / "media", header
