"""Train a Gaussian splat for a scene that ships images and a COLMAP model but no splat (the
non-default scenes), with gsplat's own example trainer, and put the `.ply` where `scenes.toml`
looks for it. GPU host only.

    python -m agentic_sim.train --scene room --trainer /path/to/gsplat/examples/simple_trainer.py

The trainer is gsplat's `examples/simple_trainer.py` from a checkout of the gsplat version pinned
in `pyproject.toml` (it is not part of the pip package). The command line used here (`mcmc`,
`--data_dir`, `--data_factor`, `--result_dir`, `--max_steps`, `--save_ply`) and the output folder
(`ply/`) follow that trainer at the pinned version; check them against your checkout.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from . import fetch_assets, paths


def data_dir(asset_dir: Path) -> Path:
    """The folder holding `images/` and `sparse/` (an archive may add a top folder)."""
    for d in sorted([asset_dir, *asset_dir.rglob("*")]):
        if d.is_dir() and (d / "images").is_dir() and (d / "sparse").is_dir():
            return d
    raise FileNotFoundError(f"no images/ + sparse/ folder under {asset_dir}: fetch the scene first")


def command(trainer: Path, data: Path, out: Path, steps: int, factor: int) -> list[str]:
    return [sys.executable, str(trainer), "mcmc", "--data_dir", str(data), "--data_factor", str(factor),
            "--result_dir", str(out), "--max_steps", str(steps), "--save_ply"]


def main(argv: Optional[list[str]] = None) -> int:  # pragma: no cover - GPU host
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--trainer", type=Path, required=True, help="gsplat's examples/simple_trainer.py")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--data-factor", type=int, default=4)
    a = ap.parse_args(argv)
    scene = fetch_assets.load_scenes()[a.scene]
    if scene.get("frame") == "given":
        raise SystemExit(f"scene {a.scene!r} ships its own splat: nothing to train")
    asset_dir = paths.assets_dir() / scene["asset"]
    data = data_dir(asset_dir)
    out = paths.checked(paths.home() / "train" / a.scene)
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(command(a.trainer, data, out, a.steps, a.data_factor), check=True)
    plys = sorted((out / "ply").glob("*.ply"), key=lambda p: p.stat().st_mtime)
    if not plys:
        raise SystemExit(f"the trainer wrote no .ply under {out / 'ply'}")
    dst = asset_dir / scene["splat"]
    shutil.copyfile(plys[-1], dst)
    print(f"splat: {dst}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
