# Contributing

1. Run `just gates` before you propose a change. It runs fmt, clippy with warnings denied, tests in
   each feature set (the examples included), rustdoc, cargo-deny and the wasm check. Also run
   `scripts/denylist.sh` (it also reads extra patterns from `$NAV_RS_DENYLIST` or
   `.git/info/denylist` when present). A change that moves a picture in `docs/media` runs
   `just media-check`; a public API change runs `cargo semver-checks --baseline-rev <last tag>`.
2. Keep the guard in the path: no code sends a command to a base without `guard`.
3. Small, behavior-preserving commits. A cleanup that removes a public item says so in
   `CHANGELOG.md` and bumps MINOR (0.x) in the same change.
4. A fix to safety logic comes with a test that fails without it.
5. MPPI changes must keep `just bench` decision hashes identical unless the change is meant to
   alter decisions, and then say so.
6. Python: build with maturin and run pytest (see `.claude/skills/nav-python`).
7. Style: `cargo fmt`, edition 2024, no `unsafe` without a comment saying why it is sound.
8. A new public item gets a doc comment, a line in its crate's `tests/paths.rs` (`nav-rs` and
   `nav-odometry` have one), and a changelog entry.
9. A new example follows the `run` / `main` / `smoke` shape and is added to the README's examples
   table.
10. Docs state what the code does now; history goes in `CHANGELOG.md`.

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md). A way round the guard, or
any other security problem, goes to a private report: see [SECURITY.md](SECURITY.md).

License: contributions are under Apache-2.0.
