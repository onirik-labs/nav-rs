---
name: nav-maintain
description: Use when maintaining nav-rs: triaging issues, checking an outside pull request, dependency and action updates, the MSRV, a security report, or deciding whether a change belongs in this crate.
---

# Maintain nav-rs

## Triage an issue

1. Reproduce it first: ask for a failing test or a `sim::room` world if it has none.
2. Label it: `bug`, `enhancement`, `question`, `safety` (anything about `guard`, the planner's
   collision checks or a command reaching a base). A safety bug is handled before anything else.
3. A way round the guard reported in public: thank the reporter, ask them to use private
   vulnerability reporting (see `SECURITY.md`), and keep the details out of the issue.

## Check an outside pull request

- CI green, including `msrv`, `deny` and `semver`. Fork pull requests run the denylist without the
  secret extra patterns: run `scripts/denylist.sh` locally with them before merging.
- The AGENTS.md invariants hold: guard in the path, dependencies one way, frozen codes appended
  only, new public enums `#[non_exhaustive]`, MPPI decision hash kept.
- A safety change carries a test that fails when the change is reverted (nav-safety skill).
- A new public item has docs, a line in `tests/paths.rs` and a changelog entry under
  `## [Unreleased]`.
- Read new dependencies: licence allowed by `deny.toml`, maintained, no build-script surprises.
  `nav-rs` itself takes no new runtime dependency beyond `nav-core` and optional `serde`.
- Merge with a merge commit or a squash, never a force push to `main`. Then check the merge
  commit's author and committer are not a personal email.

## Does it belong here?

In scope: 2D navigation that a robot's own loop can call (costmaps, planners, controllers, the
guard, goals, mapping and localisation from scans, the simulator). Out of scope: middleware,
I/O, drivers, a SLAM front end. Sensor adapters (a 3D point cloud to a costmap by height, for
example) fit as a module that produces the existing grid types, with no I/O.

## Dependencies and the MSRV

- Dependabot opens weekly pull requests for cargo and GitHub Actions. Actions in
  `release.yml` are pinned to commit SHAs: keep the tag in the comment when updating.
- A yanked or vulnerable crate in `Cargo.lock` (cargo-deny reports it) is updated in its own
  pull request, with the gates run.
- Raising `rust-version` is allowed in a MINOR release only, says so in the changelog, and moves
  the `msrv` CI job to the same version.

## Security reports

Acknowledge within a week (the promise in `SECURITY.md`). Fix on a private branch or a GitHub
security advisory, release a PATCH, then publish the advisory and credit the reporter in
`CHANGELOG.md` unless they asked not to be named.

## Releases

See the nav-release skill.
