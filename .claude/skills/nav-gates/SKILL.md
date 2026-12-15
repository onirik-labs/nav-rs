---
name: nav-gates
description: Use before proposing or finishing any nav-rs change: the exact checks to run (fmt, clippy, tests per feature set, rustdoc, deny, semver, denylist, bench hash, maturin and pytest) and the 0.x semver rule.
---

# nav-rs gates

Run from the repo root.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p nav-rs --all-targets --no-default-features -- -D warnings
cargo clippy -p nav-rs --all-targets --features serde -- -D warnings
cargo clippy -p nav-rs --features mcp -- -D warnings
cargo clippy -p nav-rs --all-targets --features mcp -- -D warnings
cargo clippy -p nav-py --no-default-features -- -D warnings
cargo test --workspace                # the examples' smoke tests included
cargo test -p nav-rs --no-default-features
cargo test -p nav-rs --features serde --test serde_params
cargo test -p nav-rs --features mcp --lib --test mcp_stdio
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo deny check
cargo semver-checks check-release -p nav-rs --baseline-rev <last tag>
scripts/denylist.sh            # --strict needs the extra list; --history scans every commit
just examples                  # every Rust example run to the end; each asserts what it prints
```

A change that moves a picture (anything `tools/media` draws, or the simulator behaviour it shows):
`just media` to re-render `docs/media`, `just media-check` to confirm the committed files match.
The bytes are promised on one platform only, so `media-check` is not in `just gates`.

The denylist's generic classes live in the script. Optional extra patterns are read from
`$NAV_RS_DENYLIST` or `.git/info/denylist` (CI: the `DENYLIST_PATTERNS` secret). Without them the
script says it ran the generic classes only.

`just gates` bundles most of these. For MPPI or guard changes also run `just bench` and compare the
decision hash and the evaluated/free/fell_back sums to the previous run (timings vary; decisions must not).
For Python changes: `just py` (maturin develop, pytest, the Python examples), then `just clean-py`
before the denylist (see the nav-python skill).

Semver on 0.x: removing or changing any public item, signature, trait bound or the meaning of an
argument is breaking and bumps MINOR. Never ship it in a PATCH. Record it in `CHANGELOG.md`.
