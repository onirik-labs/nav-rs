---
name: nav-release
description: Use when cutting a nav-rs release (patch or minor): choosing the version, the changelog, the tag, publishing the four crates to crates.io in order and the Python wheels to PyPI as pynav-rs, and the checks after it ships.
---

# Release nav-rs

The five crates share one version (`[workspace.package] version` in `Cargo.toml`). `nav-core`,
`nav-odometry`, `nav-rs` and `nav-mcp` go to crates.io; `nav-py` goes to PyPI as `pynav-rs`
(module `nav_rs`); `nav-media` is never published. A release is the owner's decision: never tag,
publish or push a tag without being asked.

## 1. Pick the version

- 0.x rule: anything breaking (a removed or changed public item, signature, trait bound, the
  meaning of an argument, a renumbered frozen code) bumps MINOR. Fixes and additions bump PATCH.
- Confirm with `cargo semver-checks check-release -p nav-core -p nav-rs -p nav-odometry --baseline-rev <last tag>`.
  A breaking finding in a planned PATCH means the version is MINOR, or the change waits.

## 2. Prepare, in one pull request

1. Bump `version` in `[workspace.package]` and the `version` of each internal dependency in
   `[workspace.dependencies]` (crates.io needs a version on every path dependency).
2. `CHANGELOG.md`: rename the top section to `## [X.Y.Z] - YYYY-MM-DD`, keep Breaking first, and
   add the compare link at the bottom. Every public change since the last tag must be there.
3. Remove "not on crates.io yet" / "not on PyPI yet" wording only in the release that publishes
   (README, crate READMEs, `llms.txt`, `docs/roadmap.md`).
4. Run the nav-gates skill in full, plus `just bench` (decision hash unchanged unless the
   changelog says why) and `just media-check` when pictures moved.
5. Dry runs: `cargo publish --dry-run -p nav-core`, then the others once their dependencies
   exist on crates.io (a dry run of `nav-rs` fails before `nav-core` is published: expected).
   `cargo package --list -p <crate>` must show `LICENSE` and `NOTICE`.

## 3. Publish (after the pull request is merged)

1. Tag the merge commit on `main`: `git tag -a vX.Y.Z -m "nav-rs X.Y.Z"`, then push the tag.
   The `release` workflow builds the wheels (Linux x86_64 and aarch64, macOS, Windows) and the
   sdist and publishes `pynav-rs` through the PyPI trusted publisher (environment `pypi`).
2. crates.io, in dependency order, waiting for each to appear in the index:
   `nav-core`, `nav-odometry`, `nav-rs`, `nav-mcp`. `cargo publish -p <crate>`.
3. A GitHub release from the tag, its text copied from the changelog section.

## 4. After it ships

- docs.rs built all four crates (check each crate's docs.rs page for a failed build).
- `pip install pynav-rs` in a clean venv, then `python -c "import nav_rs"`, on x86_64 and on an
  aarch64 board.
- `cargo new` scratch project depending on `nav-rs = "X.Y"` builds.
- Open a fresh `## [Unreleased]` section at the top of `CHANGELOG.md`.

## If a release is broken

Never delete a published version. `cargo yank --version X.Y.Z -p <crate>` stops new resolves;
yank the PyPI release from its web page. Fix forward with a PATCH release that says what it fixes.
