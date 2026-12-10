"""The text a replay draws, from a synthetic run directory: a redaction map rewrites it once, at
load, so the captions, cards, place labels, GIF captions and the committed transcript all carry
the token the scrub check saw; and the barrier is sized from the logged drop. No mujoco, no
Pillow. The offending word is made up; the pattern list is the test's own."""

import json
import re

import numpy as np
import pytest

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


def test_a_redaction_with_quotes_keeps_every_transcript_line_json(tmp_path):
    """The transcript is redacted on its decoded strings, not its JSON text: a value with a quote
    or a backslash comes out escaped, and a key inside a longer word is left alone."""
    write_run(tmp_path)
    token = 'the "blue" room \\'
    lines, n = render.transcript_lines(tmp_path / "transcript.jsonl", {WORD: token, "all": "x"})
    assert n >= 2
    strings = [s for line in lines for s in render._strings_of(line)]
    assert all(json.loads(line) for line in lines)
    assert f"I will call it {token}" in strings and f"saved {token}" in strings
    assert not any(WORD in s.lower() for s in strings)
    assert "I will call it" in " ".join(strings), "'call' is no whole-word 'all'"


def test_the_fresh_process_frames_are_held_to_the_rule_too():
    """Determinism: a frame rendered twice here (a, b) and once in a fresh process (c). Equal
    everywhere is "identical"; else each of b and c within 50 dB and 2/255 of a, the fresh process
    included, or the take is refused."""
    a = [np.full((4, 4, 3), 100, np.uint8) for _ in range(3)]
    same = lambda: [x.copy() for x in a]  # noqa: E731
    assert render.frames_agree(a, same(), same()) == {"rule": "identical", "frames": 3}
    near = same()
    near[1][0, 0, 0] += 1
    r = render.frames_agree(a, same(), near)
    assert r["rule"] == "psnr" and r["max_diff"] == 1 and r["psnr_db"] >= 50.0
    json.dumps(r, allow_nan=False)
    far = same()
    far[2][:] = 140
    with pytest.raises(RuntimeError):
        render.frames_agree(a, same(), far)  # here twice alike, the fresh process not
    with pytest.raises(RuntimeError):
        render.frames_agree(a, same(), same()[:2])
    with pytest.raises(RuntimeError):
        render.frames_agree(a, same(), [np.zeros((2, 2, 3), np.uint8)] * 3)


def test_a_render_starts_from_an_empty_frame_folder(tmp_path):
    """The encoders read every numbered PNG in the folder: frames of a longer earlier take must
    not trail this one's."""
    d = tmp_path / "frames"
    d.mkdir()
    for i in range(5):
        (d / f"{i:06d}.png").write_bytes(b"old")
    (d / "notes.txt").write_text("kept", encoding="utf-8")
    assert render.fresh_frames(d) == d
    assert sorted(p.name for p in d.iterdir()) == ["notes.txt"]
    assert render.fresh_frames(tmp_path / "new" / "frames").is_dir()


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


def test_the_committed_transcript_carries_the_replies_and_no_usage(tmp_path):
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"type": "tool", "seq": 1, "name": "robot_state", "ok": True, "reply": '{"pose":1}'},
        {"type": "tool", "seq": 2, "name": "nav_goto_pose", "ok": False, "reply": "refused: occupied"},
    ]) + "\n")
    (tmp_path / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"k": "assistant", "text": "", "thinking": "hmm", "usage": {"input_tokens": 2},
         "tool_uses": [{"name": "mcp__sim__robot_state", "input": {}}]},
        {"k": "user", "text": "", "tool_uses": []},
        {"k": "assistant", "text": "", "tool_uses": [{"name": "mcp__sim__nav_goto_pose", "input": {"x": 1}}]},
        {"k": "result", "text": "done", "total_cost_usd": 1.5, "model_usage": {}},
    ]) + "\n")
    lines, _ = render.transcript_lines(tmp_path / "transcript.jsonl")
    rows = [json.loads(x) for x in lines]
    assert [r["k"] for r in rows] == ["assistant", "assistant", "result"]
    assert rows[0]["tool_uses"][0]["reply"] == '{"pose":1}'
    assert rows[1]["tool_uses"][0]["reply"] == "error: refused: occupied"
    assert not {"thinking", "usage", "total_cost_usd", "model_usage"} & {k for r in rows for k in r}
