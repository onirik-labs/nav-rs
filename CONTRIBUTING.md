# Contributing

1. Run `just gates` before you propose a change. It runs fmt, clippy with warnings denied, tests in
   each feature set, rustdoc, cargo-deny and the wasm check. Also run `scripts/denylist.sh` (it
   also reads extra patterns from `$NAV_RS_DENYLIST` or `.git/info/denylist` when present), and
   `cargo semver-checks` for any public API change.
2. Keep the guard in the path: no code sends a command to a base without `guard`.
3. Small, behavior-preserving commits. A cleanup that removes a public item says so in
   `docs/removed-api.md` and bumps MINOR (0.x) in the same change.
4. A fix to safety logic comes with a test that fails without it.
5. MPPI changes must keep `just bench` decision hashes identical unless the change is meant to
   alter decisions, and then say so.
6. Python: build with maturin and run pytest (see `.claude/skills/nav-python`).
7. Style: `cargo fmt`, edition 2024, no `unsafe` without a comment saying why it is sound.

License: contributions are under Apache-2.0.
