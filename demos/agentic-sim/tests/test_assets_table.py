"""The asset table, its licence gate, the generated attribution, integrity helpers, and the text
checks (patterns read from the repository's own gate at run time)."""

import hashlib
import re
import zipfile

import pytest

from agentic_sim import fetch_assets as fa, paths, scrub


def test_table_passes_its_gate_and_attribution_is_in_sync():
    t = fa.load_assets()
    assert fa.licence_problems(t) == []
    assert fa.ATTRIBUTION_MD.read_text(encoding="utf-8") == fa.attribution_text(t)


def test_defaults_are_pinned_and_publishable():
    a = fa.by_id(fa.load_assets())
    defaults = {i for i, x in a.items() if x.get("default")}
    assert defaults == {"go2w", "neverwhere-hurdle-226"}
    assert len(a["go2w"]["file"]) == 18
    assert all(len(f["git_sha1"]) == 40 for f in a["go2w"]["file"])
    assert len(a["neverwhere-hurdle-226"]["sha256"]) == 64
    assert a["reachy-mini"]["publishable"] is False


def test_the_gate_refuses():
    t = fa.load_assets()
    bad = {"licence_allow": t["licence_allow"], "asset": [
        {"id": "x", "licence": "GPL-3.0", "attribution": "x", "url": "http://example.invalid/x", "sha256": "0" * 64},
        {"id": "y", "licence": "MIT", "attribution": "", "url": "https://example.invalid/y"},
        {"id": "z", "licence": "MIT", "attribution": "z", "url": "https://example.invalid/z", "pin": "pending",
         "default": True},
    ]}
    text = " ".join(fa.licence_problems(bad))
    for frag in ("x: licence", "not https", "y: no attribution", "y: no sha256", "z: a default asset must be pinned",
                 "z: a default asset must be publishable"):
        assert frag in text


def test_scenes_point_at_known_assets():
    a = fa.by_id(fa.load_assets())
    for name, sc in fa.load_scenes().items():
        assert sc["asset"] in a and a[sc["asset"]]["kind"] == "scene", name
        assert sc["frame"] in ("given", "ransac", "identity")


def test_hashes(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"")
    s256, s1 = fa.file_hashes(p)
    assert s256 == hashlib.sha256(b"").hexdigest()
    assert s1 == fa.git_blob_sha1(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    fa.verify(p, s256, s1, 0)
    with pytest.raises(ValueError):
        fa.verify(p, "0" * 64)
    with pytest.raises(ValueError):
        fa.verify(p, size=1)


def test_a_gated_fetch_keeps_its_token_on_its_host_and_drops_a_file_failing_its_pin(tmp_path, monkeypatch):
    """The download redirects to another host (as a hub sends a file to its CDN): the bearer
    token goes to the first host only. The bytes fail the pin, and the file is deleted, so the
    next fetch downloads again rather than failing on the bad copy. No network: HTTPS is faked."""
    import email.message
    import io
    import urllib.parse
    import urllib.request
    import urllib.response

    seen = []

    def https_open(self, req):
        host = urllib.parse.urlsplit(req.full_url).hostname
        seen.append((host, req.get_header("Authorization")))
        hdrs = email.message.Message()
        if host == "hub.invalid":
            hdrs["Location"] = "https://cdn.invalid/blob"
            r = urllib.response.addinfourl(io.BytesIO(b""), hdrs, req.full_url, 302)
        else:
            r = urllib.response.addinfourl(io.BytesIO(b"not the pinned bytes"), hdrs, req.full_url, 200)
        r.msg = "fake"
        return r

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", https_open)
    monkeypatch.setattr(fa.paths, "assets_dir", lambda: tmp_path)
    monkeypatch.setenv("HF_TOKEN", "tok")
    asset = {"id": "t", "licence": fa.load_assets()["licence_allow"][0], "attribution": "t", "gated": True,
             "url": "https://hub.invalid/f.bin", "sha256": "0" * 64}
    for _ in range(2):
        with pytest.raises(ValueError, match="sha256"):
            fa.fetch(asset)
    one = [("hub.invalid", "Bearer tok"), ("cdn.invalid", None)]
    assert (seen, (tmp_path / "t" / "f.bin").exists()) == (one * 2, False)


def test_unpack_selects_and_refuses_escapes(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("top/3dgs/model.splat", b"x" * 32)
        f.writestr("top/other.bin", b"y")
    got = fa.unpack(z, ["*3dgs/model.splat"], tmp_path / "out")
    assert [g.name for g in got] == ["model.splat"]
    assert not (tmp_path / "out" / "top" / "other.bin").exists()
    evil = tmp_path / "e.zip"
    with zipfile.ZipFile(evil, "w") as f:
        f.writestr("../escape.txt", b"z")
    with pytest.raises(ValueError):
        fa.unpack(evil, ["*"], tmp_path / "out2")


def test_place_names_and_narration():
    assert scrub.check_place_name(" chair ") == "chair"
    for bad in ("Chair", "a" * 17, "", "chair!", "9lives"):
        with pytest.raises(scrub.WordingError):
            scrub.check_place_name(bad)
    assert scrub.check_narration("turning  toward the doorway") == "turning toward the doorway"
    date = "20" + "30-0" + "1-02"
    for bad in ("x" * 91, "café", f"on {date}", "mail " + "a" + "@" + "b.org", "see " + "/" + "etc/x"):
        with pytest.raises(scrub.WordingError):
            scrub.check_narration(bad, extra=[])


def test_a_place_name_on_a_generic_gate_pattern_is_refused():
    """Layer 2: a name that passes the charset rule but matches one of the gate's own generic
    classes (read from `scripts/denylist.sh`) is refused."""
    word = "re" + "pin"  # split so this file does not trip the gate itself
    assert any(rx.search(word) for _, rx in scrub.patterns())
    with pytest.raises(scrub.WordingError):
        scrub.check_place_name(word)
    assert scrub.check_place_name("cabinet") == "cabinet"


def test_a_refusal_never_names_the_pattern_class():
    label = "private label xyzzy"
    with pytest.raises(scrub.WordingError) as e:
        scrub.check_place_name("plugh", extra=[(label, re.compile("plugh"))])
    assert "xyzzy" not in str(e.value) and "not allowed" in str(e.value)


def test_patterns_come_from_the_gate():
    pats = scrub.patterns()
    assert len(pats) >= 10  # the generic classes at least
    hits = scrub.scrub_problems(["write to " + "someone" + "@" + "example.org", "nothing to see"], pats)
    assert len(hits) == 1


def test_a_list_line_python_reads_differently_stops_the_load(tmp_path, monkeypatch):
    """A line Python cannot compile, or a POSIX class it would read as another set, raises
    naming the list and the entry, not its label or pattern: skipped, it would pass text the gate
    refuses."""
    lst = tmp_path / "list"
    monkeypatch.setenv("NAV_RS_DENYLIST", str(lst))
    for line, cls in (("klass-a|bad|(", "klass-a"), ("klass-b|[[:alpha:]]+x", "klass-b"),
                      ("klass-c|a[^[:space:]]b", "klass-c")):
        lst.write_text(line + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="list entry 1") as e:
            scrub.patterns(root=tmp_path)
        assert cls not in str(e.value), e.value
    lst.write_text("klass-d|x[[:digit:]]{3}\n", encoding="utf-8")
    assert [(c, rx.pattern) for c, rx in scrub.patterns(root=tmp_path)] == [("klass-d", r"x\d{3}")]


def test_redact_counts():
    text, n = scrub.redact("The Lab and the lab", {"lab": "room"})
    assert text == "The room and the room" and n == 2


def test_redact_takes_whole_words_and_its_values_literally():
    text, n = scrub.redact("planning for Ann, and ann's plan", {"ann": "the guest"})
    assert text == "planning for the guest, and the guest's plan" and n == 2
    text, n = scrub.redact("the lab", {"lab": r"room \1 \g<0> \\"})
    assert text == r"the room \1 \g<0> \\" and n == 1
    text, n = scrub.redact("at #3. and x#3.y", {"#3.": "the hall"})
    assert text == "at the hall and xthe hally" and n == 2


def test_the_demo_text_passes_the_patterns():
    pats = scrub.patterns()
    hits = []
    for p in sorted(paths.DEMO_DIR.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".md", ".toml") and "__pycache__" not in p.parts:
            for cls, m in scrub.scrub_problems(p.read_text(encoding="utf-8").splitlines(), pats):
                hits.append((p.name, cls, m))
    assert hits == []


def test_a_take_is_publishable_only_when_every_asset_it_used_is():
    from agentic_sim import simloop

    a = fa.by_id(fa.load_assets())
    scene = fa.load_scenes()["default"]["asset"]
    reachy = simloop.assets_used("reachy", scene)
    assert reachy == [scene, "reachy-mini"]
    assert simloop.take_publishable("reachy", reachy, a) is False
    standin = simloop.assets_used("reachy", scene, standin=True)
    assert standin == [scene] and simloop.take_publishable("reachy", standin, a, standin=True) is True
    assert simloop.take_publishable("go2w", simloop.assets_used("go2w", scene), a) is True
    assert simloop.take_publishable("companion", simloop.assets_used("companion", scene), a) is True
    # the robot rule holds even if the table were edited to mark the model publishable
    marked = {**a, "reachy-mini": {**a["reachy-mini"], "publishable": True}}
    assert simloop.take_publishable("reachy", reachy, marked) is False
    unmarked = {**a, "go2w": {k: v for k, v in a["go2w"].items() if k != "publishable"}}
    assert simloop.take_publishable("go2w", [scene, "go2w"], unmarked) is False
