## What and why

<!-- Two lines: what the change does, and why. -->

## Checklist

- [ ] `just gates` passes.
- [ ] `scripts/denylist.sh` is clean.
- [ ] `just bench` decision hashes are unchanged, or this description says which decisions the change means to alter.
- [ ] A public item removed or changed bumps MINOR and is in `CHANGELOG.md`.
- [ ] No public path is removed (`tests/paths.rs` still compiles).
- [ ] A safety fix comes with a test that fails without it.
- [ ] The guard is still in every path to the base.
- [ ] Docs and examples are updated.
