# Changelog

All notable changes to the nav-rs crates. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the crates follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): while the version is 0.x, a breaking
change bumps the minor number and a patch release never removes or changes a public item.
The three crates share one version; `nav-rs` is the one published to crates.io.

## [Unreleased]

### Breaking

- `controller::ControlInput` has a new field, `legs`, and `navigator::Planned` too: a literal that
  names every field needs it (`legs: &[]`; `..Planned::default()`). Empty, everything is driven
  and checked by the path as before.
- `navigator::View` has a new field, `points`: give it the points the guard gets, or `None`.
- `navigator::NavigatorParams` has two new fields, `park_within_m` and `block_slack_m`: a literal that
  names every field needs them. `None` and 0 keep what it did before.
- `controller::ControllerSpec` and `controller::LocalController` have a new variant, `Curves`, and
  `footprint::Footprint` has one, `Hull`. All three are now `#[non_exhaustive]`: a `match` on them
  outside the crate needs a wildcard arm, and the next variant breaks nothing.
- `navigator::Planned` has a new field, `outline`: `None` keeps the navigator's own.
- `explore::Ahead` has a new variant, `Nearest`, and is now `#[non_exhaustive]`: a `match` on it outside the
  crate needs a wildcard arm.

### Changed

- `footprint::Footprint::keeps_off`, and with it the guard, lets a base turn away from what it is on: a
  cell no more than `REFERENCE_PADDING_M` (3.5 cm) under its left or right side may leave by that
  side, where before only a straight move was admitted. It may still go no deeper under the nearest
  side, and a deeper cell is judged as before. So the guard admits arcs that it used to stop.
- `explore::Explorer`: a target that no way leads to any more is waited for, as long as `ExplorerParams::patience_s`,
  before the base goes to the spot nearest to it. Who walked through its way sent it to a corner.
- `explore::Explorer` with a `Strategy::target`: when `ExplorerParams::patience_s` is over it tries
  what it had given up once more from each place where it is stuck, and only then ends. With
  `patience_s` 0 it ends at once, as before.
- `explore::Explorer`, on a way over unseen floor, looks for the next goal less and less often while its
  looks show no more: the pause between two of them doubles each time.
- `planner::SpinAStar` gives memory back: its table of states (256 bytes a cell) is made anew where the map takes less
  than half of it, and grows by an eighth more than it takes, no longer to twice as much.
- `explore::Explorer`: a way to the target that opens begins the patience anew.

### Fixed

- `explore::Explorer`: with a pose that wavers while the base stands, the views from where it stood were new ones at
  each step, and with no way to any of them it went on trying them and never came to an end.
- `navigator::Navigator`: a blocked path that clears is followed on from where the base stands; a
  controller of legs no longer begins again with the first one.

### Added

- `explore::Explorer` is `Clone`: a caller may ask what the next step would be and not take it.
- `explore::Ahead::Nearest`: no way leads to the target, and this is as near as the base gets. The patience of the
  explorer then runs from there on, and not anew from where the base has got to. The base goes to the end of
  it before it takes another such place, and where no better way shows there it ends as `End::Nearest`, also
  without `Ways::nearest`.
- `planner::CurveHold`: keeps to the place that `CurveAStar` has come back with where no way leads to the
  goal. One return more or less in a gap that is about as wide as the base makes another place the
  nearest; `CurveHold::yields_to` says when the new one is to be taken: a gap has opened, the way left or
  the one from the base to the place is shut on two maps, or it is nearer by the map as it was.
  `CurveHold::is_in_doubt` says that the last of them had it shut: then it is no place to end at yet.
- `planner::SpinTable` and `SpinAStar::with_table`: planners that take turns can share the table of states.
- `footprint::Hull` and `Footprint::Hull`: a box with its corners cut off, for a base whose wheels stand
  out from its frame. `Hull::new` makes it of the corners of its left half and refuses what is no such
  outline; in a config it is `{"Hull": {"left_m": [[x, y], ...]}}`, in Python `{"left_m": [...]}`.
  `Hull::corners` gives them back. The guard and the planners keep it clear exactly; zones,
  `gap` and MPPI take the box round it.
- `footprint::Footprint::grown`, an outline with some length more on every side (its padding), and
  `Footprint::bounds`, the box round it.
- `navigator::Planned::outline` and `Navigator::outline`: a way may bring the outline that it was
  planned for, a slimmer one where there is no other way. The navigator checks the way with it, the
  controller is given it, and the host guards with `Navigator::outline`. A pause, a new goal and the
  goal's end give back the navigator's own.
- `navigator::NavigatorParams::park_within_m`: a block farther off than this no longer stops a base
  whose controller does not steer round it; it drives on while a way round is asked for. A way
  round that begins where the base no longer is is asked for once more, the base standing.
  `block_slack_m`: the way is checked with an outline this much smaller, so that the noise of a
  sensor does not read as a block where the way has no room to spare. The guard keeps the whole one.
- `planner::Leg` and `planner::Gear`: a way as legs, straight or on an arc, forwards or back, or
  turned on the spot. `planner::legs_of` makes them of a path, `planner::round_corners` drives its corners
  on the largest arc of 0.6, 0.4 or 0.25 m that the whole outline has room for, `planner::path_of`
  gives their points, and `planner::legs_clear` and `planner::legs_blocked` check them facing as
  they say, so a base that goes back is judged by its tail. Given the points seen now
  (`footprint::Points`), all three judge a cell that holds any at them, as the guard does.
- `follow_curve::CurveFollower` and `ControllerSpec::Curves`: a controller that drives legs
  without a stop where they join smoothly. `CurveFollowParams` caps the speed going back and
  takes the distance between the wheels, for a drive limited by its faster wheel, and a
  `RoomSpeed`: the top speed where there is room round the outline, less where it is narrow,
  slowed down to ahead of the narrow part.
- `Controller::follows_legs` and `Controller::legs_ahead`, both with a default, and
  `Navigator::legs`: with a controller that follows legs the navigator checks those, not the
  path's points.
- `planner::SpinAStar::nearest_by_way`: for a goal out of reach, the nearest spot is the one with
  the shortest way left for a disc as wide as the body, not the shortest line.
- `planner::CurveAStar`: a search over x, y and heading for a box on a differential drive that
  returns such legs. It finds the way out of a spot with no room for a whole turn and into a door
  beside a wall. The outline (`planner::CurveParams`) is kept clear exactly, all along every leg:
  of the points and cells the guard judges, by the guard's own rule, and of floor nobody has seen.
  It goes back only over the floor given for it (`planner::CurveFloor::back`). Costs are times. The
  goal (`planner::CurveGoal`) is a place, a pose or any test of a pose. `plan` answers in one call;
  `begin` and `go_on` search in slices of so many states (`planner::CurveProgress`). Where it finds
  no way, `planner::CurveUnreached` holds the nearest pose and the way there
  (`planner::CurveNearest`): nearest by the way left over the floor, and where every way is too narrow
  by the one through the gap that lacks the least, not by the straight line through a wall.

## [0.3.0] - 2026-12-25

### Breaking

- Python `Localizer.update` raises `ValueError` for a window `SearchWindow::validate` refuses,
  and takes a yaw window past pi as a full turn.
- `Sim::set_keepouts` returns `Result`: a disc that is not `Circle::is_valid` is refused and the
  set before is kept.
- The MCP tool `set_keepouts` takes at most 32 discs (`mcp::backend::MAX_KEEPOUTS`); a longer
  list is refused.
- `sim::SimParams::validate` checks `limits`, the follower's and the planner's parameters;
  `localize::Reference::locate` refuses (`NoOverlap`) a parameter set or window `validate`
  refuses.
- Python `Follower`, `Mppi`, `guard`, `plan`, `Integrator.diff_drive` and `Integrator.kiwi3`
  raise `ValueError` for limits, follower or planner parameters, or an encoder resolution that
  `Limits::validate`, `FollowParams::validate`, `PlanOpts::validate` or `OdomConfig::validate`
  refuses.
- Python parameter dicts: a `controller` block with a key other than `kind`, `follow` and `mppi`,
  or an `mppi` block under `kind="rpp"`, raises `ValueError`.
- Python `room` raises `ValueError` past 25 million cells or for a corner farther than
  1e5 m from the origin; `LogitGrid`, `CostGrid` and `LogitGrid.from_occupancy` raise it for an
  origin farther than 1e5 m; `plan(turning=False)` on a `LogitGrid` raises it.
- `controller::ControllerSpec` and `controller::LocalController` have a new variant, `Legs`: a
  `match` on them needs an arm for it.
- `guard::Areas` has a new field, `points`: a literal that names every field needs it, or
  `..Areas::default()`.

### Added

- `footprint::Points` and `guard::Areas::points`: with the points the sensors see now, by the crop's
  cells, the guard judges the outline at them instead of at the centres of their cells. A gap that
  the base fits is not closed by the grid, and what stands nearer than its cell's centre stops the
  base sooner. A point in a cell the crop has not marked, or off the crop, blocks too. Without
  points every command is judged as before.
- `explore::ExplorerParams::patience_s`: with no way left the explorer waits (`Step::Wait`) and
  asks anew for this long before it ends. 0, the default, ends at once as before.
- `planner::SpinAStar`: a `Planner` over cells and sixteen headings for a box that turns on the
  spot and drives straight. It finds a way made of short legs and part turns where a whole turn
  does not fit, also to a goal behind the base. `SpinAStar::plan_or_nearest` returns
  `planner::Unreached` on a refusal: the error and, as `planner::Nearest`, the reachable spot
  nearest to the goal with the way there.
  `SpinAStar::guarded_by` takes the guard's and the follower's parameters where they are not the
  defaults, so that no leg ends where that guard would hold the base short of it.
- `planner::Through`: a `SpinAStar` that, where that finds no path, crosses a gap without room to
  turn on one straight leg, its heading and place fitted to the points the sensors see. The leg is
  checked with the outline grown by how far off its line the base may be and by what a scan may
  miss between two beams. A plan of `SpinAStar` is returned as it is. A refusal
  (`planner::Refused`) names the tightest place (`planner::Tight`): where it is, the room there,
  the room needed and what else is missing (`planner::TightWhy`).
- `gap::steer`: the turn rate that keeps the outline farthest from the points seen ahead on a
  straight leg, with the room it leaves; no room means the caller must stop. `gap::Drift` learns
  the turn rate a base adds by itself, to be taken off what is sent.
- `follow_legs::LegFollower` and `ControllerSpec::Legs`: a controller that drives a path's legs
  straight and turns on the spot at its corners, for the paths of `SpinAStar`.
  A corner whose bend, driven ahead of time, keeps the outline clear is taken without a stop.
- `explore::Explorer`: goal after goal until nothing is left to see or a budget of time and metres
  is spent. It waits until the base has seen enough floor round it to turn, takes the goal with
  the most gain for the time of its path and does not repeat one that showed nothing. A step
  routes at most five spots, none that known floor does not lead to; while all of them fail, the
  search goes on in the next step.
- `explore::Strategy`, the trait for where to look next, with `Frontiers` for a sensor that looks
  all round and `Views` for one that sees a `Cone` of floor ahead.
- `explore::Toward`: another strategy's goals on the way to places, one after the other, which may
  lie in floor not seen yet. Goals nearer to the place go first; once it is seen floor and a path
  reaches it, it is the goal. The base passes it without a stop, and the run ends at the last one
  with `End::Reached`. A strategy names the place in `Strategy::target` and moves on in
  `next_target`; `Explorer::strategy` shows those still ahead.
- `explore::Ways` and `Explorer::step_by`: a planner that also knows of ways over floor nobody has
  seen (`Ways::ahead`) takes the base toward a place along the part of such a way that has been
  seen, and the next goal is set before the one in hand is reached. `explore::seen_part` works that
  part out. Where no way leads there, the base goes to the nearest spot (`Ways::nearest`) and the
  run ends with `End::Nearest`. A closure is a `Ways` with neither, and `Explorer::step` is as
  before.
- `planner::Turns::goal_yaw` may be NaN: any heading will do at the goal.
- `explore::Known`: the floor a base may drive on, from a range sensor, a sensor that sees the
  floor and where the base has driven; small blanks between seen floor are filled. Read with
  `floor` and `unseen`; `Known::from_grids` takes two grids of the caller's own.
- `explore::Known::without_gaps`: floor seen through gaps narrower than the base, such as the slits
  between the pallets of a rack, counts as occupied, so that nobody explores it.
- `explore::Frontiers::drop_seen`: the explorer leaves a goal for the next one once the edge it was
  to look at has been seen from afar. Off by default. A strategy of the caller's own says so in
  `Strategy::still_shows`.
- `Circle::is_valid`: a finite centre and a finite, positive radius.
- `mcp::backend::MAX_KEEPOUTS`.
- `follow::Limits::validate`, `follow::FollowParams::validate`, `planner::PlanOpts::validate` and
  `localize::SearchWindow::validate`.
- `nav_odometry`: `OdomConfig::validate`, `CovParams::validate`, `GravityYawConfig::validate` and
  `GyroFuseConfig::validate`. The constructors that take them do not check them.
- `planner::PlanError::name`: the snake_case name goal refusals and the Python bindings use.

### Changed

- `explore::Known::new` keeps floor beside a cell the floor sensor is not sure of (`Sight::Unsure`).
  Beside a cell never seen it is left out as before.
- `simplify`, and with it `plan_turning`, also takes a shortcut that costs no more than the run it
  replaces, though it crosses a costlier cell: paths beside obstacles have fewer corners.
- `guard`, `guard_aimed`, `guard_zoned`, `Mux::tick`, `Follower::step`, `Controller::step`,
  `Navigator::tick` and `Mission::tick` are `#[must_use]`: a dropped command or verdict is a
  warning.
- Python `Sim.set_goal`, `Sim.resume` and `Sim.resolve` release the GIL while they plan.
- The Python stub types `Places.load` and `Places.save` paths as `str` or `os.PathLike[str]`,
  and gives the classes the module alone makes a `__new__` that returns `NoReturn`.

### Fixed

- A goal resumed after an operator or the estop held the base, and a goal that follows ticks at
  rest, start from rest: the navigator and the simulator's plain loop tell the controller the base
  stopped.
- The guard stops a command (`Unsweepable`) when the base gives a negative or NaN stop time (the
  differential drive's acceleration limits are not positive) or a keep-out is not
  `Circle::is_valid`.
- These public calls return instead of panicking: the RPP follower handed a shorter path without a
  reset (followed from its start, as after a reset), `Mppi::solve` after `params.steps` changes (a
  zero horizon is no command), `SpeckFilter::new` with more hits than a cell's history holds (taken
  as that many), and `person::velocity` on a track with stamps out of order (`None`).
- The navigator waits for a hold reroute it asked for, up to the plan timeout, before giving the
  goal up.
- `Mapper::recentre` on a centre more than `i32::MAX` cells out leaves the window as it is instead
  of overflowing; a ray from a sensor off the grid walks only the cells of its part on the grid,
  so a sensor far away returns at once.
- `plan_turning` on a grid with no positive cell size returns `PlanError::StartOffGrid` instead of
  overflowing.
- `explore::nearest_free` takes a query off the grid (the free cells within reach count), and its
  search visits only cells on the grid.
- A progress window that expires while the host may still answer another request (owed under the
  plan timeout) does not spend the goal's one progress replan.
- The simulator gives the guard the age of its costmap crop and its keep-outs, so a crop older than
  `GuardParams::max_costmap_age_ms` stops the base (`StaleCostmap`), and inside a keep-out a move
  towards its centre stops as `Keepout`.
- The guard judges a box's sweep between samples too: no point of the outline moves more than a
  quarter cell between two judged poses, so a cell a corner passes over inside one sample period
  stops the command. Where a quarter cell would take more than 32 poses a sample, a box in contact
  with a cell (one under it, or within the rest of the step of it) is slowed on the same arc until
  it fits (`Slowed`); any other box is judged at 32 with the outline grown by the rest of the step.
  A cell already under the box is followed a quarter cell at a time until it leaves: it may be
  driven off, never deeper. Each sample is judged against the whole crop whatever the base does
  between samples, and a sample period whose travel is not finite stops a box (`Unsweepable`).

## [0.2.0] - 2026-12-15

### Breaking

- `nav-core` is part of `nav-rs`: the crate is removed and its items are at the `nav_rs` root.
  `nav_core::Pose2` is `nav_rs::Pose2`, `nav_core::Twist2` is `nav_rs::Twist2`,
  `nav_core::wrap_pi` is `nav_rs::wrap_pi` (`nav_rs::wrap` stays, the same function),
  `nav_core::Grid` is `nav_rs::Grid`, and `nav_core::cells::{GRID_UNKNOWN, GRID_LOGIT_CLAMP,
  CLEARED_LOGIT, is_occupied}` are in `nav_rs::cells`. The types, their fields and the frozen
  cell values are the same. Replace a `nav-core` dependency with `nav-rs`; the feature
  `nav-core/serde` is `nav-rs/serde`. `nav-rs` depends on `glam` directly.
- `nav-odometry` depends on `nav-rs` in place of `nav-core`: `nav_odometry::{Pose2, Twist2,
  wrap_pi}` are `nav_rs`'s. Its own paths are the same.
- `nav-mcp` is part of `nav-rs`, behind the feature `mcp` (off by default): the crate is removed,
  `nav_mcp::{backend, maps, server, view}` are `nav_rs::mcp::{backend, maps, server, view}`, and
  the binary is built from `nav-rs` with `--features mcp`. The binary's name, its tools and
  `NAV_MCP_DATA_DIR` are the same. Install it with `cargo install nav-rs --features mcp` or
  `pip install pynav-rs`, then run `nav-mcp`; from a checkout,
  `cargo run --release -p nav-rs --features mcp --bin nav-mcp`.
- Only `nav-rs` is published to crates.io. `nav-odometry` is `publish = false` (a git or path
  dependency); `nav-py` ships to PyPI as `pynav-rs`.
- nav-mcp's file tools (`places_load`, `places_save`, a map file in `load_map`) take a bare file
  name in the directory `NAV_MCP_DATA_DIR` names, and are off without it. A path is refused:
  an agent's arguments are untrusted.
- `guard::StopReason::Unsweepable`: a command the guard cannot sweep (a twist or a pose that is
  not finite, a sweep too long to sample, a parameter set `GuardParams::validate` refuses) is
  stopped with this reason and not with `Collision`. Python reports it as `"unsweepable"`.
- `#[non_exhaustive]` on `guard::StopReason`, `guard::Verdict`, `planner::PlanError` and
  `state::AbortReason`: a `match` on them needs a wildcard arm.
- `guard::Verdict::Limited`: a command held to a speed zone's limit. Python reports it as
  `"limited"`.
- `explore::FREE` is `explore::FREE_CELL` and `explore::OCCUPIED` is `explore::OCCUPIED_CELL`;
  `footprint::occupied_within` is `footprint::lethal_within`. `costmap::FREE` and
  `explore::occupied_within` keep their names.
- `blocked::options::unknown_length_m` is removed: `explore::unknown_m` is the one measure of a
  path's length over unknown cells, sampled every half cell. `RerouteOpt::unknown_m` uses it.
- `sim::SimParams` has three more fields (`navigator`, `sensor`, `slip`) and `explore::Frontier`
  one (`nearest`): a struct literal without `..` needs them.
- `sim::SimParams::validate` checks the guard's parameters (`guard::GuardParams::validate`).
- `zones::ZoneError::BadSpeed`; the texts of `ZoneError` say "zone".
- `nav-mcp`: `NavBackend` has more required methods (`check_goal`, `report`, `resolve`,
  `set_speed_zones`, `speed_zones`, `localization`, `set_slip`, `start_mission`, `mission`,
  `cancel_mission`); `Status` has `blocked` and `cause`, `StepReport` has `limited`, `blocked`
  and `mission`; `maps::SYNTHETIC` lists four rooms. The simulator behind the server runs the
  navigator and reports a blocked goal instead of standing against it.
- `nav-mcp`: a refused goal is not sent, so `nav_status` does not show it aborted; a goal held
  when another is refused stops. A refusal's JSON carries `reason`, `why` and `nearest_free`
  beside the planner's `code` and `name`, which are `null` for a refusal the planner did not
  make.
- `nav-py`: `Step` has a `turn_to` field.

### Added

- `nav_rs::mcp::serve_stdio()` (feature `mcp`): the MCP server on the process's stdin and
  stdout, the entry point of the `nav-mcp` binary.
- `pynav-rs` carries the MCP server: `nav_rs.mcp.serve()` and the `nav-mcp` console script
  (`python -m nav_rs.mcp`). nav-py's cargo feature `mcp` is on by default.
- `Pose2::{compose, inverse, between, apply, IDENTITY}`.
- `navigator`: a goal's supervision as a pure state machine. Blocks are confirmed over several
  crops, small detours are taken at once, a base the guard holds is rerouted another way, a base
  that makes no progress is replanned once; when recovery runs out the goal aborts with its cause
  or, with `OnBlock::Ask`, waits on a `BlockedReport` answered through `Navigator::resolve`.
  A replan refused with `PlanError::TurnBlocked` while following is no way round, not the goal
  given up; a hold is one run of stops, so time parked between two stops is not time held.
  A block's crops age against the newest crop, not the clock: crops that stop coming are no new
  reading, and a confirmed block does not read clear for them. Time blocked before a pause still
  counts against `NavigatorParams::blocked_budget_s` after the resume.
- `sim::SimParams::navigator`: the simulator runs through the navigator when set. Unset, the
  loop is the plain one, tick for tick. `Sim::{navigator, report, resolve}` reach it;
  `Sim::{set_speed_zones, speed_zones}` hold the zones every command is guarded against.
- `goals`: `check_goal` says why a goal is refused before it is planned (`GoalRefusal`, with the
  nearest free spot); `places` are named poses; `mission` drives goals in sequence with dwell,
  timeout and retries (not of a leg a decision gave up, `AbortReason::GivenUp`).
- `zones::SpeedZones` and `guard::guard_zoned`: polygons with a top speed that the guard applies
  to every command, passed with the keep-outs in `guard::Areas`. No zone's top speed is under
  `zones::MIN_SPEED_LIMIT_MPS`: a zone nothing may move in is a keep-out.
- `localize`: a correlative scan matcher that refines a pose against a map, agreement over
  several scans before a correction is adopted, a quality reading and the reason of each refusal.
- `mapping`: a log-odds occupancy grid built from range scans. A scan whose `max_range_m` is not
  above zero sees nothing, and no ray walks past one cell beyond the grid's farthest corner.
- `sim`: a range sensor with seeded noise, odometry with slip, a believed pose
  (`Sim::set_correction`) and a true world apart from the mapped one (`Sim::set_truth`).
  `Slip::validate` takes gains in (-1, 1] and noises in 0..=1: past them the believed pose runs
  off any grid within a tick. A sensor of one ray looks along the heading. `sim::Noise` is the
  seeded generator they draw from.
- `sim::Sim::set_keepouts`: discs the planner and the crop round the base read as walls, painted
  in after the clearing a plan request asks for, so no clearing lifts one. The sensor and
  `Tick::contact` read the world without them. Not in Python.
- `explore::next_goals` and `explore::approach_goal`: frontier goals that are never the spot the
  base already stands on.
- `guard::GuardParams::validate`; `controller::Controller::avoids`.
- `planner::PlanError::depends_on_start`: the refusal may hold only from where the base stands
  (a start off the grid, in an obstacle or in a keep-out zone, or a turn in place).
- `localize::LocalizeParams::search_poses`: the poses one search scores for a window.
- Python: all of the above (`Navigator`, `Mission`, `Places`, `SpeedZones`, `Localizer`, `Mapper`,
  `RangeScan`, `check_goal`, `GoalRefusal`, `compose`, `inverse`, `between`, `clear_around`,
  `next_goals`, `approach_goal`), the `Sim` additions (`report`, `resolve`, `set_speed_zones`,
  `set_truth`, `scan`, `odom`, `believed`, `set_slip`, `set_correction`), `Controller.avoids`,
  `Frontier.nearest`, `PlanError.from_start`, `Navigator.holds_goal`, a `speed_zones` keyword on
  `guard`, and seven more parameter sets in `default_params`. `Navigator.resolve` takes the time,
  as every other navigator call does.
  `Navigator.tick` needs a `crop_seq` with a crop: a block is counted once per crop number.
  `Localizer.update` refuses a window whose search would score more than 4e6 poses, before the
  search starts. `RangeScan` refuses a `max_range` at or under zero.
- MCP tools: `places_list`, `places_set`, `places_remove`, `places_load`, `places_save`,
  `nav_goto_place`, `mission_start`, `mission_status`, `mission_cancel`, `nav_blocked`,
  `resolve_blocked`, `speed_zones_set`, `localization_status`, `sim_set_slip`; the `rooms` map.
  Refusals carry a reason name and the nearest free spot. `step_sim` reports `limited`,
  `blocked` and the mission's phase, and stops when the goal becomes blocked; `nav_status`
  reports `blocked` and `cause`; `frontiers` gives each frontier's `nearest` cell.
- Examples `navigator_recovery`, `mission`, `localize_slip`, `agentic_loop.py`; scenario tests for
  a cluttered room in which the guard holds RPP and MPPI goes round, and for exploring with a
  short sight.

### Changed

- `glam` 0.34 and `tokio` 1.54.2. glam is used inside `Pose2::shifted` only; no glam type is in
  nav-rs's API.
- The `explore` example picks its goals with `explore::next_goals`.
- The MCP server needs `nav-rs`'s `serde` feature, for the places files: `mcp` turns it on.

### Fixed

- `nav-mcp`: a map file's resolution is kept as written, not narrowed to `f32`. A 0.005 m map
  loads; narrowed, it read as finer than the finest cell a session takes and was refused.
- `nav-mcp`: keep-outs are rules for the stack, not things in the room. The simulated range
  sensor does not see them, a base inside one is not in contact, and a plan asked again on a map
  cleared round the base keeps them (`Sim::set_keepouts`). `NavBackend::map` and the evidence
  image still show them.
- `mapping`: an invalid ray (NaN or a negative range, REP 117) is skipped: it neither marks nor
  clears a cell.
- `MppiFollower`: a path's opening turn in place goes to RPP only where the guard would let a
  boxed footprint turn (`turn_clear`), as `hands_over` already did mid-path. From a spot with no
  room to spin, RPP asked the same turn every tick and the guard held it for as long as the path
  stood; MPPI now keeps the opening and arcs out.

## [0.1.1] - 2026-12-07

### Fixed

- `guard::guard` and `guard::guard_aimed` stop a command they cannot sweep. A twist or a pose
  with a NaN or infinite field, and a sweep longer than 10 000 samples (an infinite stop time, a
  zero sample period, an absurd speed), return `Verdict::Stopped(StopReason::Collision)` with a
  zero twist. A turn target that is not finite counts as no target. A zero twist is admitted as
  it always is. Every finite command with a shorter sweep keeps its verdict.

### Added

- `mppi::Mppi::rollouts()`: the sampled control sequences of the last solve with their costs.
- `sim::Sim::controller()`: the simulator's controller, for inspection.
- Examples: `quickstart`, `bring_your_own_loop`, `custom_controller`, `keepout_zones`, `explore`
  (`nav-rs`), `wheel_odometry` (`nav-odometry`), `quickstart.py` and `plot_plan.py` (`nav-py`).
- `tools/media`: renders the README's animations and figures from seeded simulator runs
  (`just media`).
- A README per crate, `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue and pull request templates,
  `docs/roadmap.md`, and this file.
- Crate metadata: `rust-version` (1.93), `keywords`, `categories`, `readme`.

### Changed

- `planner` and `mppi` are directories of smaller files. Every public path is the same, and
  `crates/nav-rs/tests/paths.rs` imports each of them.
- `docs/removed-api.md` is folded into this file.

## [0.1.0] - 2026-12-06

The first tagged version: `nav-core`, `nav-rs`, `nav-odometry`, `nav-py` and `nav-mcp`.

For code written against an untagged revision, these are the public changes that led to it.

### Removed

- `nav_rs::mppi::cost_to_go(crop, x, y) -> Grid<f32>`. Nothing in the workspace called it. A
  caller that needs the field can build it from `costmap::INSCRIBED` with its own search.

### Changed

- `behaviors::ActParams::refusal` names the struct's own fields in its messages:
  `"dx_m and dy_m are at most max_m each"`, `"dyaw_rad is at most pi"`,
  `"a contact move is straight: dy_m = dyaw_rad = 0"`. Which requests are refused is unchanged.
- The grid queries in `nav_rs::explore` read cell classes, so they work on any log-odds grid and
  not only on one decoded from an occupancy message: `known_free`, `nearest_free` and `frontiers`
  take a cell as free when `explore::is_free` says so (observed, logit at most 0), and
  `occupied_within` takes it as occupied when `nav_core::cells::is_occupied` does (logit above 0).
  On a grid from `explore::decode` the answers are the same.
- `explore::Frontier::goal` is a `Pose2` with its heading in radians.

[Unreleased]: https://github.com/onirik-labs/nav-rs/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/onirik-labs/nav-rs/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/onirik-labs/nav-rs/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/onirik-labs/nav-rs/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/onirik-labs/nav-rs/releases/tag/v0.1.0
