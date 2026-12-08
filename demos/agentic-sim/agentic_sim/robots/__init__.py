"""Robot adapters: `make("go2w")`, `make("reachy")`, `make("reachy", standin=True)`."""

from __future__ import annotations

from typing import Any


def make(name: str, standin: bool = False) -> Any:
    if name == "go2w":
        from .go2w import Go2w

        return Go2w()
    if name in ("reachy", "companion"):
        from .reachy_base import ReachyBase, ReachyParams

        return ReachyBase(ReachyParams(standin=standin or name == "companion"))
    raise ValueError(f"robot {name!r} is not go2w, reachy or companion")
