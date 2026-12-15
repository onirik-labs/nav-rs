"""Fetch the pinned third-party assets into the cache (outside the repository), behind a licence
gate, verifying each file's sha256 or git blob id. Archives are opened in place and only the
listed members are unpacked.

    python -m agentic_sim.fetch_assets --all              # the default robot and scene
    python -m agentic_sim.fetch_assets --id reachy-mini   # one asset
    python -m agentic_sim.fetch_assets --id mipnerf360-room --pin   # print the sha256 to pin
    python -m agentic_sim.fetch_assets --write-attribution          # regenerate ATTRIBUTION.md
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

from . import paths

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

DEMO = paths.DEMO_DIR
ASSETS_TOML = DEMO / "assets.toml"
SCENES_TOML = DEMO / "scenes.toml"
ATTRIBUTION_MD = DEMO / "ATTRIBUTION.md"
CHUNK = 1 << 20


def load_assets(path: Path = ASSETS_TOML) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_scenes(path: Path = SCENES_TOML) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def by_id(table: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {a["id"]: a for a in table["asset"]}


def licence_problems(table: dict[str, Any]) -> list[str]:
    """What the gate refuses: a licence outside the allow-list, a missing url or integrity pin, a
    missing attribution, a non-publishable asset marked default, a pending pin on a default."""
    allow = set(table["licence_allow"])
    out = []
    for a in table["asset"]:
        i = a.get("id", "?")
        if a.get("licence") not in allow:
            out.append(f"{i}: licence {a.get('licence')!r} is not in {sorted(allow)}")
        if not a.get("attribution"):
            out.append(f"{i}: no attribution line")
        if "file" in a:
            if not a.get("base_url"):
                out.append(f"{i}: files without base_url")
            for f in a["file"]:
                if not (f.get("sha256") or f.get("git_sha1")):
                    out.append(f"{i}: {f.get('path')} has no sha256 or git_sha1")
        else:
            if not a.get("url"):
                out.append(f"{i}: no url")
            if not a.get("sha256") and a.get("pin") != "pending":
                out.append(f"{i}: no sha256 and not marked pin = \"pending\"")
        if a.get("default") and a.get("pin") == "pending":
            out.append(f"{i}: a default asset must be pinned")
        if a.get("default") and not a.get("publishable"):
            out.append(f"{i}: a default asset must be publishable")
        for u in [a.get("url"), a.get("base_url"), a.get("source")]:
            if u and not u.startswith("https://"):
                out.append(f"{i}: {u} is not https")
    return out


def attribution_text(table: dict[str, Any]) -> str:
    """ATTRIBUTION.md, generated: one section per asset."""
    lines = [
        "# Attribution",
        "",
        "Generated from `assets.toml` by `python -m agentic_sim.fetch_assets --write-attribution`; do not",
        "edit by hand. None of these files is in the repository: they are fetched into a cache outside",
        "it. An asset marked not publishable may be run, but nothing made from it is published.",
        "",
    ]
    for a in table["asset"]:
        lines += [f"## {a['title']}", "", a["attribution"], ""]
        lines.append(f"- Licence: {a['licence']}" + (f" ({a['licence_note']})" if a.get("licence_note") else ""))
        lines.append(f"- Source: {a['source']}" + (f" at revision `{a['rev']}`" if a.get("rev") else ""))
        lines.append(f"- Used by default: {'yes' if a.get('default') else 'no'}; publishable: "
                     f"{'yes' if a.get('publishable') else 'no'}")
        lines.append("")
    return "\n".join(lines)


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def file_hashes(path: Path) -> tuple[str, str]:
    """`(sha256, git blob sha1)` of a file, streamed."""
    size = path.stat().st_size
    s256, s1 = hashlib.sha256(), hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            s256.update(chunk)
            s1.update(chunk)
    return s256.hexdigest(), s1.hexdigest()


def _verified(path: Path, sha256: Optional[str] = None, git_sha1: Optional[str] = None,
              size: Optional[int] = None) -> None:
    """`verify`, deleting a file that fails: left in place, it would be trusted as fetched and
    fail every later run without a new download."""
    try:
        verify(path, sha256, git_sha1, size)
    except ValueError:
        path.unlink(missing_ok=True)
        raise


def verify(path: Path, sha256: Optional[str] = None, git_sha1: Optional[str] = None,
           size: Optional[int] = None) -> None:
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"{path.name}: {path.stat().st_size} bytes, expected {size}")
    h256, h1 = file_hashes(path)
    if sha256 and h256 != sha256:
        raise ValueError(f"{path.name}: sha256 {h256} is not the pinned {sha256}")
    if git_sha1 and h1 != git_sha1:
        raise ValueError(f"{path.name}: git blob {h1} is not the pinned {git_sha1}")


class _TokenStaysOnHost(urllib.request.HTTPRedirectHandler):
    """Follows redirects, carrying the `Authorization` header only to the same scheme and host:
    urllib copies every header to the new URL, and a hub sends its files on to a CDN."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlsplit(new.full_url)[:2] != urlsplit(req.full_url)[:2]:
            new.remove_header("Authorization")
        return new


def download(url: str, dest: Path, token: Optional[str] = None) -> None:
    """Stream `url` to `dest` (through a temporary file beside it). The token goes to `url`'s
    host only, never to a host it redirects to."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "agentic-sim-fetch"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    tmp = dest.with_name("." + dest.name + ".part")
    opener = urllib.request.build_opener(_TokenStaysOnHost)
    with opener.open(req, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, CHUNK)
    tmp.replace(dest)


def unpack(archive: Path, members: list[str], out: Path) -> list[Path]:
    """Unpack the zip members matching `members` (globs) under `out`; refuses paths that leave
    `out`."""
    got = []
    root = out.resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir() or not any(fnmatch.fnmatch(info.filename, m) for m in members):
                continue
            target = (out / info.filename).resolve()
            if root not in target.parents:
                raise ValueError(f"{info.filename} leaves the cache directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            got.append(target)
    if not got:
        raise ValueError(f"{archive.name}: no member matches {members}")
    return got


def fetch(a: dict[str, Any], pin: bool = False) -> Path:
    problems = licence_problems({"licence_allow": load_assets()["licence_allow"], "asset": [a]})
    if problems and not (pin and a.get("pin") == "pending"):
        raise ValueError("; ".join(problems))
    out = paths.assets_dir() / a["id"]
    out.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") if a.get("gated") else None
    if a.get("gated") and not token:
        raise ValueError(f"{a['id']} is gated: accept its terms and set HF_TOKEN")
    if "file" in a:
        for f in a["file"]:
            dest = out / f["path"]
            if not dest.exists():
                download(a["base_url"] + f["path"], dest)
            _verified(dest, f.get("sha256"), f.get("git_sha1"), f.get("bytes"))
        return out
    name = a["url"].rsplit("/", 1)[-1]
    dest = out / name
    if not dest.exists():
        download(a["url"], dest, token)
    if a.get("pin") == "pending":
        h256, _ = file_hashes(dest)
        print(f'{a["id"]}: sha256 = "{h256}"  (write it into assets.toml and drop pin = "pending")')
        if not pin:
            raise ValueError(f"{a['id']} is not pinned yet: run with --pin, then write the hash in")
    else:
        _verified(dest, a.get("sha256"), None, a.get("bytes"))
    if a.get("archive") == "zip":
        unpack(dest, a["members"], out)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--all", action="store_true", help="every default asset")
    ap.add_argument("--id", action="append", default=[], help="an asset id (repeatable)")
    ap.add_argument("--pin", action="store_true", help="print the sha256 of assets still pending")
    ap.add_argument("--write-attribution", action="store_true")
    ap.add_argument("--check", action="store_true", help="licence gate and attribution sync only")
    a = ap.parse_args(argv)
    table = load_assets()
    problems = licence_problems(table)
    text = attribution_text(table)
    if a.write_attribution:
        ATTRIBUTION_MD.write_text(text, encoding="utf-8")
        print(f"wrote {ATTRIBUTION_MD.name}")
        return 0
    if a.check:
        if ATTRIBUTION_MD.read_text(encoding="utf-8") != text:
            problems.append("ATTRIBUTION.md is out of date: run --write-attribution")
        for p in problems:
            print(p, file=sys.stderr)
        return 1 if problems else 0
    if problems:
        for p in problems:
            print(p, file=sys.stderr)
        return 1
    assets = by_id(table)
    ids = a.id or ([i for i, x in assets.items() if x.get("default")] if a.all else [])
    if not ids:
        ap.error("give --all or --id")
    for i in ids:
        out = fetch(assets[i], pin=a.pin)
        print(f"{i}: ok ({out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
