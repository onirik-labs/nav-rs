"""Text checks for everything an agent writes that can reach a caption or a committed transcript.

Two layers:
- `check_place_name` / `check_narration`: a length and charset rule plus a few generic classes
  (dates, emails, paths, addresses), applied by the tools before a name or a line is accepted.
- `scrub_problems`: the repository's own disclosure patterns, read at run time from
  `scripts/denylist.sh` (its generic classes) and from the optional extra list it reads
  (`$NAV_RS_DENYLIST`, else `.git/info/denylist`). Nothing from either list is copied here.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, Optional

from .paths import repo_root

PLACE_MAX = 16
NARRATE_MAX = 90
_PLACE_RE = re.compile(r"^[a-z][a-z0-9 _-]*$")
_GENERIC = [
    ("a date", re.compile(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}")),
    ("a clock time", re.compile(r"\b\d{1,2}:\d{2}\b")),
    ("an email address", re.compile(r"\S@\S")),
    ("a file path", re.compile(r"(^|\s)(/|~/|\./)\S")),
    ("a network address", re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("a long number", re.compile(r"\d{7,}")),
]


class WordingError(ValueError):
    """The text is refused; the message says why and asks for another wording."""


def _generic(text: str) -> Optional[str]:
    for what, rx in _GENERIC:
        if rx.search(text):
            return what
    return None


def check_place_name(name: str, extra: Optional[list[tuple[str, re.Pattern]]] = None) -> str:
    """The name, trimmed; `WordingError` unless it is lowercase ASCII words of at most 16
    characters naming an object."""
    n = name.strip()
    if not n or len(n) > PLACE_MAX or not _PLACE_RE.match(n):
        raise WordingError(
            f"place names are lowercase ASCII, at most {PLACE_MAX} characters, naming an object "
            "(for example 'hurdle', 'cabinet', 'chair'): choose another name"
        )
    _private(n, extra)
    return n


def check_narration(text: str, extra: Optional[list[tuple[str, re.Pattern]]] = None) -> str:
    t = " ".join(text.split())
    if not t or len(t) > NARRATE_MAX:
        raise WordingError(f"one line of at most {NARRATE_MAX} characters, please")
    if not t.isascii() or not t.isprintable():
        raise WordingError("plain ASCII text, please")
    what = _generic(t)
    if what:
        raise WordingError(f"the line contains {what}: say it another way")
    _private(t, extra)
    return t


def _private(text: str, extra: Optional[list[tuple[str, re.Pattern]]]) -> None:
    # The class is never named: the extra list's labels are private, and the reply reaches the agent.
    for _cls, rx in extra if extra is not None else patterns():
        if rx.search(text):
            raise WordingError("that wording is not allowed: use another, plain object words only")


_cache: Optional[list[tuple[str, re.Pattern]]] = None


def _parse_generic(script: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    inside = False
    for line in script.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("generic=("):
            inside = True
            continue
        if inside:
            if s == ")":
                break
            if s.startswith("'") and s.endswith("'") and "|" in s:
                body = s[1:-1]
                cls, rx = body.split("|", 1)
                out.append((cls, rx))
    return out


def _parse_list(path: Path) -> list[tuple[str, str]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or "|" not in line:
            continue
        cls, rx = line.split("|", 1)
        out.append((cls, rx))
    return out


_POSIX_CLASS = re.compile(r"\[:[a-z]+:\]")


def _ere_to_python(rx: str) -> Optional[str]:
    """`rx` as Python reads it, or `None` when Python would read it otherwise: grep -E and
    Python agree on what these lists use, except POSIX classes, and only two map."""
    py = rx.replace("[[:space:]]", r"\s").replace("[[:digit:]]", r"\d")
    return None if _POSIX_CLASS.search(py) else py


def patterns(root: Optional[Path] = None, refresh: bool = False) -> list[tuple[str, re.Pattern]]:
    """The disclosure patterns the repository's gate uses (generic + the extra list if present),
    compiled case-insensitively. Empty outside a checkout."""
    global _cache
    if _cache is not None and not refresh and root is None:
        return _cache
    root = repo_root() if root is None else root
    lists: list[tuple[str, list[tuple[str, str]]]] = []
    script = root / "scripts" / "denylist.sh"
    if script.is_file():
        lists.append((script.name, _parse_generic(script)))
    extra = Path(os.environ.get("NAV_RS_DENYLIST", root / ".git" / "info" / "denylist"))
    if extra.is_file():
        lists.append((extra.name, _parse_list(extra)))
    out = []
    for name, raw in lists:
        for n, (cls, rx) in enumerate(raw, 1):
            # A pattern left out would pass text the gate refuses: refuse the list instead. The
            # error names the list and the entry's place only: it can reach a tool's reply, and a
            # private list's labels and patterns stay out of the agent's view and the log.
            py = _ere_to_python(rx)
            try:
                compiled = None if py is None else re.compile(py, re.IGNORECASE)
            except re.error:
                compiled = None
            if compiled is None:
                raise ValueError(f"denylist {name} entry {n}: Python reads it otherwise")
            out.append((cls, compiled))
    if root == repo_root():
        _cache = out
    return out


def scrub_problems(texts: Iterable[str], pats: Optional[list[tuple[str, re.Pattern]]] = None) -> list[tuple[str, str]]:
    """`(class, matched text)` for every pattern hit in `texts`."""
    pats = patterns() if pats is None else pats
    hits = []
    for t in texts:
        for cls, rx in pats:
            m = rx.search(t)
            if m:
                hits.append((cls, m.group(0)))
    return hits


def redact(text: str, mapping: dict[str, str]) -> tuple[str, int]:
    """Replace each key of `mapping` (case-insensitive, whole words: never inside a longer word)
    by its value, taken literally: the new text and the number of replacements."""
    n = 0
    for k, v in mapping.items():
        if not k:
            continue
        # A word character at an edge of the key may not touch another: "ann" is not in "planning".
        lead = r"(?<!\w)" if re.match(r"\w", k) else ""
        tail = r"(?!\w)" if re.search(r"\w\Z", k) else ""
        text, c = re.subn(lead + re.escape(k) + tail, lambda _m, v=v: v, text, flags=re.IGNORECASE)
        n += c
    return text, n
