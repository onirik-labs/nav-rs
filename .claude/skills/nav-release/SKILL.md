---
name: nav-release
description: Use when cutting a nav-rs release (patch or minor): choosing the version, the changelog, the tag, publishing nav-rs to crates.io and the Python wheels to PyPI as pynav-rs, and the checks after it ships.
---

# Release nav-rs

The three crates share one version (`[workspace.package] version` in `Cargo.toml`). Only `nav-rs`
goes to crates.io, with the MCP server behind its `mcp` feature; `nav-py` goes to PyPI as
`pynav-rs` (module `nav_rs`, every wheel with the `nav-mcp` script); `nav-odometry` and
`nav-media` are never published. A release is the owner's decision: never tag,
publish or push a tag without being asked.

## 1. Pick the version

- 0.x rule: anything breaking (a removed or changed public item, signature, trait bound, the
  meaning of an argument, a renumbered frozen code) bumps MINOR. Fixes and additions bump PATCH.
- Confirm with `cargo semver-checks check-release -p nav-rs --baseline-rev <last tag>`.
  A breaking finding in a planned PATCH means the version is MINOR, or the change waits.

## 2. Prepare, in one pull request

1. Bump `version` in `[workspace.package]` and the `version` of each internal dependency in
   `[workspace.dependencies]` (crates.io needs one on `nav-rs`; `nav-odometry` keeps one too,
   since `cargo deny` refuses a path dependency without a version as a wildcard). Bump the
   server's version string too: `#[tool_handler(version = ...)]` in
   `crates/nav-rs/src/mcp/server.rs`.
2. `CHANGELOG.md`: rename the top section to `## [X.Y.Z] - YYYY-MM-DD`, keep Breaking first, and
   add the compare link at the bottom. Every public change since the last tag must be there.
3. Remove "not on crates.io yet" / "not on PyPI yet" wording only in the release that publishes
   (README, crate READMEs, `llms.txt`, `docs/roadmap.md`).
4. Run the nav-gates skill in full, plus `just bench` (decision hash unchanged unless the
   changelog says why) and `just media-check` when pictures moved.
5. Dry run: `cargo publish --dry-run -p nav-rs`, and again with `--features mcp`.
   `cargo package --list -p nav-rs` must show `LICENSE`, `NOTICE`, `MCP.md`,
   `src/bin/nav-mcp.rs`, `src/mcp/` and `tests/mcp_stdio.rs`.

## 3. Publish (after the pull request is merged)

1. Tag the merge commit on `main`: `git tag -a vX.Y.Z -m "nav-rs X.Y.Z"`, then push the tag.
   The `release` workflow builds the wheels (Linux x86_64 and aarch64, macOS, Windows) and the
   sdist and publishes `pynav-rs` through the PyPI trusted publisher (environment `pypi`).
2. crates.io: `cargo publish -p nav-rs`, or run the `crates-io` workflow by hand with the tag (it
   needs the secret `CRATES_IO_TOKEN`; delete the secret after the release).
3. A GitHub release from the tag, its text copied from the changelog section.

## 4. After it ships

- docs.rs built `nav-rs` (check its docs.rs page for a failed build).
- `pip install pynav-rs` in a clean venv, then `python -c "import nav_rs"`, on x86_64 and on an
  aarch64 board.
- `cargo new` scratch project depending on `nav-rs = "X.Y"` builds.
- `cargo install nav-rs --features mcp` in a clean environment, and `nav-mcp` from the pip
  install, each answer an MCP client.
- Open a fresh `## [Unreleased]` section at the top of `CHANGELOG.md`.

## If a release is broken

Never delete a published version. `cargo yank --version X.Y.Z -p <crate>` stops new resolves;
yank the PyPI release from its web page. Fix forward with a PATCH release that says what it fixes.
