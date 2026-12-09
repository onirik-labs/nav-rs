"""Encoding frames with ffmpeg (from imageio-ffmpeg, imported here): a two-pass H.264 MP4 under a
byte budget, and a palette GIF under its own budget, fitted by a fixed ladder.

GIF auto-fit, in order, until the file fits: fps 10 to 8; width 480 to 432 to 384; colours 256 to
128; the explore beat 4 s to 3 s. Still too big at the floor: fail with every size tried.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterator, Optional

MP4_BUDGET = 12 * 1000 * 1000
GIF_BUDGET = 8 * 1000 * 1000


@dataclass(frozen=True)
class GifSettings:
    fps: int = 10
    width: int = 480
    colours: int = 256
    explore_s: float = 4.0


def ladder(start: GifSettings = GifSettings()) -> Iterator[GifSettings]:
    """The settings tried, in order (the first is `start`)."""
    s = start
    yield s
    if s.fps > 8:
        s = replace(s, fps=8)
        yield s
    for w in (432, 384):
        if s.width > w:
            s = replace(s, width=w)
            yield s
    if s.colours > 128:
        s = replace(s, colours=128)
        yield s
    if s.explore_s > 3.0:
        s = replace(s, explore_s=3.0)
        yield s


def fit_gif(encode: Callable[[GifSettings], int], budget: int = GIF_BUDGET,
            start: GifSettings = GifSettings()) -> tuple[GifSettings, int, list[tuple[GifSettings, int]]]:
    """Encode down the ladder until a file fits `budget`: the settings, the size, every try."""
    tried = []
    for s in ladder(start):
        size = encode(s)
        tried.append((s, size))
        if size <= budget:
            return s, size, tried
    raise RuntimeError("the GIF does not fit: " + "; ".join(f"{s} -> {n} bytes" for s, n in tried))


def ffmpeg() -> str:  # pragma: no cover - GPU host
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list[str]) -> None:  # pragma: no cover
    subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def mp4(frames_glob: str, out: Path, fps: int, duration_s: float, width: int = 960, height: int = 540,
        budget: int = MP4_BUDGET, passlog: Optional[Path] = None) -> int:  # pragma: no cover
    """Two-pass H.264 at `budget * 8 / duration` bits per second; no audio, no metadata."""
    rate = int(budget * 8 / max(duration_s, 1.0) * 0.97)
    log = str(passlog or out.with_suffix(".passlog"))
    common = ["-framerate", str(fps), "-i", frames_glob, "-vf", f"scale={width}:{height}:flags=lanczos",
              "-c:v", "libx264", "-pix_fmt", "yuv420p", "-b:v", str(rate), "-passlogfile", log,
              "-map_metadata", "-1", "-an"]
    _run([*common, "-pass", "1", "-f", "mp4", "/dev/null"])
    try:
        _run([*common, "-pass", "2", "-movflags", "+faststart", str(out)])
    finally:
        for f in Path(log).parent.glob(Path(log).name + "*"):
            f.unlink(missing_ok=True)  # x264's pass logs (`.log`, `.log.mbtree`) are not output
    size = out.stat().st_size
    if size > budget:
        raise RuntimeError(f"{out.name} is {size} bytes, over {budget}")
    return size


def gif(frames_glob: str, out: Path, s: GifSettings, src_fps: int) -> int:  # pragma: no cover
    """A palette GIF of the frames at `s`."""
    scale = f"fps={s.fps},scale={s.width}:-1:flags=lanczos"
    pal = out.with_suffix(".palette.png")
    _run(["-framerate", str(src_fps), "-i", frames_glob, "-vf",
          f"{scale},palettegen=max_colors={s.colours}:stats_mode=diff", str(pal)])
    _run(["-framerate", str(src_fps), "-i", frames_glob, "-i", str(pal), "-lavfi",
          f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0", str(out)])
    pal.unlink(missing_ok=True)
    return out.stat().st_size
