# Agentic simulation demo

[![A wheeled quadruped exploring a scanned office, with the agent's narrated line below and the live map inset](https://github.com/user-attachments/assets/512aa822-e04f-4218-b01c-28a8c3ba212f)](https://github.com/user-attachments/assets/495b3e0f-ba2a-4d89-8d06-533c2d243b92)

*Highlights of one live take; [full video](https://github.com/user-attachments/assets/495b3e0f-ba2a-4d89-8d06-533c2d243b92) and
[transcript](../../docs/media/agentic-go2w.transcript.jsonl). How they were made:
[below](#how-the-committed-media-were-made).*

A Claude agent drives a simulated wheeled robot through the nav_rs stack over MCP. The robot
starts in a room it has never seen with an empty map. The agent explores and looks around with a
camera. It names three things it sees as places, sets a speed zone, and runs a two-leg mission.
A barrier dropped across its way produces a blocked report, which the agent answers. A wheel slip
is corrected by the scan matcher, and the agent repairs a goal the stack refused. Then it goes
back to the start.

- **Physics:** MuJoCo at 500 Hz.
- **Picture:** a Gaussian splat of a real scan, with the robot composited over it.
- **The rule the demo shows:** every twist the wheels receive is the nav_rs guard's output,
  ramped up at the base's acceleration limits and followed down at once: the wheels never get
  more than the guard gave, and a stop reaches them on the next tick. The session asserts this
  on every tick. The agent sends goals, places and missions, never velocities. No tool switches the guard off, and
  no tool reveals ground truth.

There are two takes:

- a Unitree Go2-W, legs held in a stance, on its four wheels (skid-steer, MPPI);
- a Reachy Mini on a modelled two-wheel base (diff-drive, RPP). Its vendor meshes carry an
  unclear licence (see [ATTRIBUTION.md](ATTRIBUTION.md)), so a take with them is not
  publishable. The publishable version is `--robot companion`: the same base with a primitive
  head and no third-party mesh.

This directory is not a cargo workspace member and is not part of `just gates`. Its media files
are recorded runs of a live agent. `just media` does not produce them.

## What runs where

| Where | What |
|---|---|
| Any machine, numpy and the nav_rs extension only | `just demo-test`: the pure-Python suite (fakes for physics, the stack's real Python bindings where present) |
| A CUDA host | asset fetch, world building, the MuJoCo smoke takes, the camera tools, the live agent takes, rendering |

The package is never installed: its modules run as `python -m agentic_sim.<name>` from this
directory, so no build folder or egg-info appears in the tree.

Everything the demo downloads or writes lives in a cache outside the repository:

- `$AGENTIC_SIM_HOME`, else `$XDG_CACHE_HOME/nav-rs-agentic-sim`, else
  `~/.cache/nav-rs-agentic-sim`;
- under it: `venv/`, `wheels/`, `assets/`, `worlds/`, `runs/`, `train/`.

`agentic_sim/paths.py` refuses any location inside the repository.

## Setting up the CUDA host

You need:

- Python 3.12 and [uv](https://docs.astral.sh/uv/);
- a Rust toolchain (for the nav_rs wheel);
- an NVIDIA driver with EGL (MuJoCo's offscreen renderer: `MUJOCO_GL=egl`);
- `nvcc` if no prebuilt gsplat wheel matches your torch and CUDA (gsplat compiles its kernels on
  first use).

1. Install torch from the CUDA wheel index that matches the driver, into the demo's venv, before
   everything else. For example:

   ```sh
   python3.12 -m venv ~/.cache/nav-rs-agentic-sim/venv
   uv pip install --python ~/.cache/nav-rs-agentic-sim/venv/bin/python \
       --index-url https://download.pytorch.org/whl/cu128 torch==2.15.0
   ```

2. Run `just demo-setup`. It installs the pinned dependencies from `pyproject.toml` (extras
   `sim`, `render`, `agent`, `test`). It builds the nav_rs wheel from `crates/nav-py` with
   maturin and installs it into the venv (a wheel, not `maturin develop`, so nothing is built
   into the tree).
3. Credentials for the agent takes: `ANTHROPIC_API_KEY` in the environment, or a logged-in
   Claude Code. Nothing is written to the tree.

Check these against the installed versions:

- MuJoCo 3.x calls (`mj_multiRay`, `Renderer.enable_depth_rendering`);
- the `mcp` 2.x server class and its image content block (isolated in `server.py`'s
  `image_block`);
- whether the Agent SDK's `tools=[]` empties the built-in tool set (if not, pass
  `disallowed_tools`);
- gsplat's example trainer flags (`agentic_sim/train.py`).

## The recipes

| Recipe | What it does |
|---|---|
| `just demo-setup` | venv, dependencies, the nav_rs wheel (above) |
| `just demo-fetch` | the default assets through the licence gate (`fetch_assets.py`, sha256 or git blob id per file); the Reachy Mini meshes are not a default asset: the Reachy take also needs `python -B -m agentic_sim.fetch_assets --id reachy-mini` |
| `just demo-world [SCENE]` | the cached world bundle for a scene: frame, scale, ground-truth grid, collision boxes, start pose |
| `just demo-smoke` | a 30 s scripted take per robot, headless, no model, no splat, with `--check`: it fails unless every beat happened (cap bound in the zone, the drop answered, a blocked report raised and resolved, the slip corrected, the mission done, the refusal with its hint, home); a health abort ends the take with `FAIL health abort: <reason>` and exit code 1 |
| `just demo-run-go2w`, `just demo-run-reachy` | a live take with the agent; prints the run directory |
| `just demo-render RUN` | MP4, GIF and the scrubbed transcript into `docs/media`, after the scrub check and a determinism check |
| `just demo-test` | the pure-Python tests (`-m "not gpu"`); without the demo venv it uses the repo's `.venv`; `just demo-test /path/to/python` picks one |
| `just demo-train-scene NAME TRAINER` | train a splat for a non-default scene with gsplat's `examples/simple_trainer.py` |

The same steps by hand, from this directory, with the venv's python:

```sh
python -B -m agentic_sim.fetch_assets --all
python -B -m agentic_sim.fetch_assets --id reachy-mini              # the Reachy take's meshes (not default)
python -B -m agentic_sim.fetch_assets --id mipnerf360-room --pin     # print a hash still pending
python -B -m agentic_sim.fetch_assets --write-attribution           # regenerate ATTRIBUTION.md
python -B -m agentic_sim.world --scene default --contact-sheet      # 8 views to accept the look
MUJOCO_GL=egl python -B -m agentic_sim.script --robot go2w --seconds 30 --check
MUJOCO_GL=egl python -B -m agentic_sim.script --robot go2w --calibrate-spin
python -B -m agentic_sim.agent --robot go2w --scene default --seed 7 --model claude-opus-5-5
python -B -m agentic_sim.render --run RUN --scrub-check
python -B -m agentic_sim.render --run RUN --out ../../docs/media --check-determinism
python -B -m pytest -p no:cacheprovider tests -m gpu                # the MuJoCo smoke tests
```

Always pass `-B` (or set `PYTHONDONTWRITEBYTECODE=1` without `-I`): bytecode caches in the tree
fail the disclosure gate. `just clean-py` removes any that appear.

To drive the server from a Claude Code session instead of `agent.py`, print its MCP stanza
and keep it outside the tree:

```sh
python -B -m agentic_sim.server --robot go2w --scene default --seed 7 --print-mcp-config
```

## Scenes and robots

Every asset is pinned in `assets.toml`: URL, revision, sha256 or git blob id, SPDX licence,
attribution, and whether its media may be published. `ATTRIBUTION.md` is generated from that
table, and a test keeps the two in sync. `fetch_assets` deletes a file that fails its size or
hash, so the next run downloads it again. The `HF_TOKEN` goes to the asset's own host only,
never to a host it redirects to.

- **Scene `default`:** a metric scan with a collision mesh (MIT). Its frame is given by the
  scene's own metadata and checked: the RANSAC floor of the splat lies at z = 0, and the splat's
  obstacles overlap the mesh's with IoU at least 0.6.
- **Scenes `room` and `lounge`:** they ship images and a COLMAP model, not a splat. Train one
  with `demo-train-scene`. They are aligned by RANSAC and scaled by an assumed ceiling height, so
  their metric scale is approximate. They are not publishable: their provenance is not
  confirmed. The `lounge` set is gated (accept its terms and set `HF_TOKEN`). Its COLMAP `sparse/`
  files are not listed in `assets.toml`, so `demo-fetch` does not download them.

The scene's world frame is the stack's map frame. The ground-truth grid (from the splat, unioned
with the collision mesh) only feeds physics, the events and the picture's faint reference layer.
The stack's own map starts empty and is built from the range scan.

## The tools the agent sees (`mcp__sim__<name>`)

- **The stack's MCP surface, mirrored on this back end:** `map_view`, `robot_state`, `plan_path`,
  `preview_goal`, `is_route_clear`, `frontiers`, `nearest_free`, `set_keepouts`, `nav_goto_pose`,
  `nav_goto_place`, `nav_status`, `nav_cancel`, `step_sim`, `places_set`, `places_list`,
  `places_remove`, `mission_start`, `mission_status`, `mission_cancel`, `nav_blocked`,
  `resolve_blocked`, `speed_zones_set`, `localization_status`.
- **For the demo:**
  - `camera_image` (one JPEG from the robot's eye camera);
  - `look` (aims the Reachy head; the Go2-W has no pan joint);
  - `camera_sweep` (one strip of 2 to 6 headings, 4 by default; the Go2-W turns in place through the guard);
  - `move_straight` (a signed straight move along the heading, at most 1 m, through the guard: the
    way out of a gap too narrow to turn in);
  - `narrate` (one caption line, word-checked).

Sim time moves only inside `step_sim` and the two camera tools that move something. Every other
tool is instantaneous. So a run is a function of the seed and the tool-call sequence, and the
agent's thinking time costs nothing.

## Reading a run

A run directory (under the cache's `runs/`) holds:

- **`log.jsonl`:** one JSON object per line, `schema: 1`, sim time only, no wall clock.
  `agentic_sim/log.py` owns the record layout:
  - `header`: parameters, assets and world;
  - `tick` (20 Hz): qpos, true and estimated pose, the asked and guarded twist, the verdict and
    its reason, the speed cap, the localiser;
  - `path`, `map` (zlib + base64), `zones`, `places`: on change;
  - `tool`: every call, with its reply;
  - `event`: drops, slips, blocked reports, refusals;
  - `narrate`;
  - `end`: counters (verdict histogram, contacts, replans, refusals, corrections).
- **`transcript.jsonl`:** one record per agent message, aligned to the log by `after_tool_seq`.
- **`img/<seq>.jpg`:** what each camera call returned.

`render.py` replays the log alone. It sets MuJoCo's qpos from each tick and never re-simulates.
The frame list is a pure function of the log. Before anything is written under `docs/media`,
`--scrub-check` runs the repository's disclosure patterns over every string a frame can draw
(tool calls, narrated lines, cards, place labels, credits) and every line of the committed
transcript. If it fails, nothing is written. A pattern Python reads differently from `grep -E`
raises `ValueError` naming the list and the entry number. Either redo the take, or pass
`--redact map.toml` (kept outside the tree) to replace each offending string with a neutral
token. The map is applied when the log is loaded, so the frames, the GIF captions and the
transcript carry the same tokens the check saw. The count of replacements goes into the run's
`media.json`.

### How the committed media were made

The video, the GIF and `docs/media/agentic-go2w.transcript.jsonl` come from one unedited live take: seed 7,
the default scene, the Go2-W, `claude-opus-5-5` driving through `agent.py`
(`just demo-run-go2w`), then `just demo-render RUN`. Nothing in the take was scripted beyond the
brief and the event engine (barrier drop, wheel slip, barrier lift). The scrub check found no hit
and made no redaction. The GIF captions are the agent's own narrated lines. The committed
transcript is the agent's messages and tool calls, each call with the reply the stack gave (from
the run log); thinking, token usage and cost are left out.

The video and the GIF are not in git: they are hosted as attachments on the repository (the links
above). `just demo-render RUN` still writes both to `docs/media`, which git ignores for them. The
hosted video is that render re-encoded to 9.1 MB (two-pass H.264 at 920 kb/s, same 960x540 and
30 fps) to fit the 10 MB attachment cap.

Budgets: the MP4 is at most 12 MB (two-pass H.264). The GIF is at most 8 MB: a highlights cut of
four 4 s beats, fitted by a fixed ladder (fps, then width, then colours, then a shorter explore
beat).

## Tests

```sh
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider tests -m "not gpu"
```

The pure-Python suite covers:

- the asset table and attribution, the cache paths, the splat readers;
- floor RANSAC and scale, occupancy and the rectangle merge, the MJCF merges;
- the low-level wheel laws, odometry and slip, the events;
- every tool over fakes, the log layout, the camera math, the compositing;
- the palette against `tools/media`, the storyboard, the agent's brief;
- the contract with the built nav_rs extension: a closed loop on a kinematic base that reaches a
  goal, raises and resolves a blocked report, caps speed in a zone, keeps a slip burst out of
  the map and recovers the pose after it, and refuses a goal in a wall.
  It is skipped with the reason when the extension is not built.

`tests/gpu/` needs MuJoCo, the fetched assets and a world bundle. It is skipped anywhere else.

The suite keeps its test data small: it runs in well under 1.5 GB of RAM.
