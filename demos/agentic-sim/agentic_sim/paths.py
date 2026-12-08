"""Where fetched assets and run outputs live: always outside the repository.

The cache defaults to `$AGENTIC_SIM_HOME`, else `$XDG_CACHE_HOME/nav-rs-agentic-sim`, else
`~/.cache/nav-rs-agentic-sim`. Assets go under `assets/`, world bundles under `worlds/`, runs
under `runs/`. A location inside the repository is refused: vendor files and run logs must never
land in the tree.
"""

from __future__ import annotations

import os
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent.parent


def repo_root() -> Path:
    """The repository holding this demo: the nearest parent with a `.git` entry, else the
    directory two levels above the demo (`demos/agentic-sim`)."""
    for p in [DEMO_DIR, *DEMO_DIR.parents]:
        if (p / ".git").exists():
            return p
    return DEMO_DIR.parent.parent


class InTreeError(ValueError):
    """A cache or run location inside the repository."""


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def checked(path: Path | str) -> Path:
    """`path`, resolved; `InTreeError` if it lies inside the repository."""
    p = Path(path).expanduser().resolve()
    if _inside(p, repo_root().resolve()):
        raise InTreeError(f"{p} is inside the repository; set AGENTIC_SIM_HOME to a place outside it")
    return p


def home(env: dict[str, str] | None = None) -> Path:
    """The cache root (not created)."""
    env = dict(os.environ) if env is None else env
    if env.get("AGENTIC_SIM_HOME"):
        return checked(env["AGENTIC_SIM_HOME"])
    if env.get("XDG_CACHE_HOME"):
        return checked(Path(env["XDG_CACHE_HOME"]) / "nav-rs-agentic-sim")
    return checked(Path.home() / ".cache" / "nav-rs-agentic-sim")


def assets_dir(env: dict[str, str] | None = None) -> Path:
    return home(env) / "assets"


def worlds_dir(env: dict[str, str] | None = None) -> Path:
    return home(env) / "worlds"


def runs_dir(env: dict[str, str] | None = None) -> Path:
    return home(env) / "runs"


def new_run(name: str, env: dict[str, str] | None = None) -> Path:
    """A fresh run directory `runs/<name>`, or `<name>-2`, `-3`, ... if taken. Created."""
    base = runs_dir(env)
    base.mkdir(parents=True, exist_ok=True)
    for i in range(1, 10000):
        d = base / (name if i == 1 else f"{name}-{i}")
        if not d.exists():
            d.mkdir()
            return checked(d)
    raise RuntimeError(f"no free run directory for {name}")
