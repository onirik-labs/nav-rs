# nav-media

Renders the animations and the figure the top-level README shows, into `docs/media`. Not
published: a tool of this repository.

Every asset is a seeded run of `nav_rs::sim` in a synthetic `sim::room` world, drawn as it ran:

| File | Shows |
|---|---|
| `hero.gif` | MPPI crossing a cluttered room: the plan, a fifth of each solve's rollouts (free and in collision), the best rollout, the trail, the outline in the guard's verdict colour |
| `rpp-vs-mppi.gif` | RPP (top) and MPPI (bottom) on one goal, stepped together, while a box lands on the straight path and both plan round it |
| `guard.gif` | a policy of the caller's own drives at a wall through `Sim::step_with`; the guard's sweep of each command, and the stop |
| `keepout.png` | one plan with no keep-out zone and one with a zone over the near door (`planner::plan_with_zones`) |
| `frontiers.gif` | a base that sees only what is near it and in line of sight explores two rooms, frontier after frontier, until none is left |

Each scene asserts the run it draws (the goal reached, no contact, the stop short of the wall, the
longer zoned plan, the whole floor explored) and panics when that does not hold, so a picture never
shows a run the stack did not make.

## Use

```sh
just media          # render every asset into docs/media
just media-check    # fail when docs/media is not what `just media` writes
cargo run --release -p nav-media --bin render -- --out /tmp/media guard keepout
```

`render [--out DIR] [--check] [NAME ...]` prints each asset's size, frame count, byte count and
what its run did. It fails when a file, or the five together, are over the size budget set in
`src/main.rs`.

## Determinism

The same bytes on every run, on one machine and toolchain:

- No clock: MPPI runs unbudgeted, on one thread, from a fixed seed.
- No randomness but MPPI's seeded stream, and no hash-map iteration while drawing.
- One fixed 32-colour palette, fixed frame order and encoder settings, no metadata or comments in
  the files.

The simulator's floating-point results depend on the platform's `sin`, `cos` and `exp`, so another
platform may move a pixel. The committed files are the reference; `just media-check` is not part of
`just gates` for that reason.

## Layout

- `src/main.rs`: the command line.
- `src/scenes/`: one file per asset.
- `src/layers.rs`: what every scene draws the same way (cost shading, plan, rollouts, outline, goal).
- `src/canvas.rs`: the indexed raster, lines, shapes and the label font.
- `src/encode.rs`: the delta-frame GIF writer (`gif`) and an indexed PNG with stored deflate blocks
  (no compression dependency).
- `src/palette.rs`: the palette.
