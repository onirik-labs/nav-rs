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

# Every test, then nav-rs again without the worker pool, then the serde round trips.
test:
    cargo test --workspace
    cargo test -p nav-rs --no-default-features
    cargo test -p nav-rs --features serde --test serde_params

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
    find crates/nav-py -name __pycache__ -type d -prune -exec rm -rf {} +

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
gates: denylist lint test examples doc deny wasm py
