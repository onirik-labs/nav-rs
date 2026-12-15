# nav-rs developer commands. `just gates` is what a change must pass.

# List the recipes.
default:
    @just --list

# Format every crate.
fmt:
    cargo fmt --all

# Formatting and clippy with warnings denied, in every feature set.
lint:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo clippy -p nav-rs --all-targets --no-default-features -- -D warnings
    cargo clippy -p nav-rs --all-targets --features serde -- -D warnings
    cargo clippy -p nav-rs --features mcp -- -D warnings
    cargo clippy -p nav-rs --all-targets --features mcp -- -D warnings
    cargo clippy -p nav-py --no-default-features -- -D warnings

# Every test, then nav-rs again without the worker pool, then the serde round trips, then the MCP
# server (module tests and the stdio tests against the `nav-mcp` binary).
test:
    cargo test --workspace
    cargo test -p nav-rs --no-default-features
    cargo test -p nav-rs --features serde --test serde_params
    cargo test -p nav-rs --features mcp --lib --test mcp_stdio

# MPPI's control tick: timings, and per scene a decision hash that must not change.
bench *ARGS:
    cargo run --release -p nav-rs --example mppi_bench -- {{ARGS}}

# Every Rust example, run to the end: each asserts the outcome it prints.
examples:
    cargo run --release -p nav-rs --example quickstart
    cargo run --release -p nav-rs --example bring_your_own_loop
    cargo run --release -p nav-rs --example custom_controller
    cargo run --release -p nav-rs --example keepout_zones
    cargo run --release -p nav-rs --example explore
    cargo run --release -p nav-rs --example navigator_recovery
    cargo run --release -p nav-rs --example mission
    cargo run --release -p nav-rs --example localize_slip
    cargo run --release -p nav-odometry --example wheel_odometry

# Rustdoc with warnings denied.
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# License, advisory and source policy (needs cargo-deny).
deny:
    cargo deny check

# nav-rs without `mcp` depends on glam alone (serde is optional and off by default).
deps:
    test "$(cargo tree -p nav-rs -e normal --prefix none | sort -u | wc -l)" -eq 2

# nav-rs for the browser: no worker pool. Skipped with a note where the target is missing.
wasm:
    @if rustup target list --installed | grep -q '^wasm32-unknown-unknown$'; then \
        cargo check --target wasm32-unknown-unknown -p nav-rs --no-default-features; \
    else \
        echo "skipped: target wasm32-unknown-unknown is not installed"; \
    fi

# The Python bindings: build into ./.venv (create it with `python3 -m venv .venv` and
# `.venv/bin/pip install maturin numpy pytest`), then the pytest suite and the examples.
py:
    VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH" maturin develop -m crates/nav-py/Cargo.toml
    .venv/bin/pytest crates/nav-py/tests
    .venv/bin/python crates/nav-py/examples/python_controller.py
    .venv/bin/python crates/nav-py/examples/quickstart.py
    .venv/bin/python crates/nav-py/examples/plot_plan.py
    .venv/bin/python crates/nav-py/examples/agentic_loop.py

# Delete what `py` leaves in the tree: the compiled extension and Python caches embed absolute
# build paths, and the denylist refuses them.
clean-py:
    rm -rf crates/nav-py/python/nav_rs/*.so crates/nav-py/.pytest_cache
    find crates/nav-py demos -name __pycache__ -type d -prune -exec rm -rf {} +

# The disclosure gate (see scripts/denylist.sh).
denylist:
    scripts/denylist.sh

# The README's animations and figures, rendered from seeded simulator runs into docs/media.
media:
    cargo run --release -p nav-media --bin render -- --out docs/media

# Fails when docs/media is not what `just media` writes.
media-check:
    cargo run --release -p nav-media --bin render -- --out docs/media --check

# Everything a change must pass. `cargo semver-checks --baseline-rev v0.1.1` is run on its own:
# it needs the tool installed. `media-check` is not here: the rendered bytes are only promised on
# one platform (see tools/media/README.md). The denylist runs first, before `py` leaves build
# artifacts in the tree.
gates: denylist lint test examples doc deny deps wasm py

# ---------------------------------------------------------------------------------------------
# The agentic simulation demo (demos/agentic-sim, see its README). Not part of `gates`: only
# `demo-test` runs on a machine without a GPU. The venv, the fetched assets and the runs live in
# a cache outside the tree (AGENTIC_SIM_HOME, else XDG_CACHE_HOME, else ~/.cache).
demo_home := env_var_or_default("AGENTIC_SIM_HOME", env_var_or_default("XDG_CACHE_HOME", env_var_or_default("HOME", "") + "/.cache") + "/nav-rs-agentic-sim")
demo_py := demo_home + "/venv/bin/python"

# Create the demo's venv and install its dependencies and the nav_rs wheel (CUDA host). Install
# torch from the CUDA wheel index matching the driver first (see the demo README).
demo-setup:
    python3.12 -m venv {{demo_home}}/venv
    uv pip install --python {{demo_py}} -r demos/agentic-sim/pyproject.toml --extra sim --extra render --extra agent --extra test
    uv pip install --python {{demo_py}} "maturin>=1.9.4,<2"
    {{demo_home}}/venv/bin/maturin build --release -m crates/nav-py/Cargo.toml -i {{demo_py}} -o {{demo_home}}/wheels
    uv pip install --python {{demo_py}} --reinstall-package pynav-rs --no-index --find-links {{demo_home}}/wheels pynav-rs

# Download the pinned assets through the licence gate (sha256 / git blob checks).
demo-fetch:
    cd demos/agentic-sim && {{demo_py}} -B -m agentic_sim.fetch_assets --all

# Build the cached world bundle of a scene (alignment, occupancy, collision boxes).
demo-world SCENE="default":
    cd demos/agentic-sim && {{demo_py}} -B -m agentic_sim.world --scene {{SCENE}}

# The scripted smoke take for each robot: headless, no model, no splat.
demo-smoke:
    cd demos/agentic-sim && MUJOCO_GL=egl {{demo_py}} -B -m agentic_sim.script --robot go2w --seconds 30 --no-camera --check
    cd demos/agentic-sim && MUJOCO_GL=egl {{demo_py}} -B -m agentic_sim.script --robot companion --seconds 30 --no-camera --check

# A live take with the agent (needs credentials).
demo-run-reachy:
    cd demos/agentic-sim && {{demo_py}} -B -m agentic_sim.agent --robot reachy --scene default --seed 7

demo-run-go2w:
    cd demos/agentic-sim && {{demo_py}} -B -m agentic_sim.agent --robot go2w --scene default --seed 7

# Render a run into the MP4, the GIF and the scrubbed transcript.
demo-render RUN:
    cd demos/agentic-sim && MUJOCO_GL=egl {{demo_py}} -B -m agentic_sim.render --run {{RUN}} --out ../../docs/media --check-determinism

# The demo's pure-Python tests (any machine: numpy and the nav_rs extension, nothing else). The
# interpreter is the argument if given (`just demo-test /path/to/python`), else the demo venv's,
# else the repo's ./.venv (see `py`), so it runs where `demo-setup` cannot. The suite is light; on
# a small board run it under a cap anyway:
#   systemd-run --user --scope -p MemoryMax=1500M -p MemorySwapMax=0 just demo-test
demo-test PY="":
    py="{{PY}}"; if [ -z "$py" ]; then py="{{demo_py}}"; [ -x "$py" ] || py="{{justfile_directory()}}/.venv/bin/python"; fi; \
    cd demos/agentic-sim && PYTHONDONTWRITEBYTECODE=1 "$py" -B -m pytest -p no:cacheprovider tests -m "not gpu"

# Train a splat for a scene that ships none (non-default scenes only).
demo-train-scene NAME TRAINER:
    cd demos/agentic-sim && {{demo_py}} -B -m agentic_sim.train --scene {{NAME}} --trainer {{TRAINER}}
