//! Navigation scenarios as headless closed loops: the planner on the world's costmap, replanned
//! at 1 Hz when the kept path is blocked; a crop at 10 Hz (80 cells, the reference inflation); the
//! controller at 20 Hz with a small base's limits, prepared off the control tick as a real control
//! loop does; the guard on every command; unicycle kinematics. The reference box
//! (`footprint::REFERENCE_BOX`) throughout.
//!
//! Each scene must: reach the goal within RPP's tolerances (of the planner's goal, itself within
//! 0.25 m of the asked one), never have an occupied cell under
//! the box, never need the guard to stop it, inside its time limit. MPPI and RPP both,
//! and straight legs on `SpinAStar`'s paths. MPPI is
//! unbudgeted here, so the runs are the same on any machine; `mppi_fits_a_1_ms_budget` (ignored:
//! run it `--release -- --ignored`) runs them again at a 1 ms budget and counts the cuts.

use std::time::{Duration, Instant};

use nav_rs::controller::{ControlInput, Controller, ControllerSpec, LocalController};
use nav_rs::costmap::{CostParams, UnknownPolicy, costmap, crop_costmap};
use nav_rs::follow::{Base, DiffDriveBase, FollowParams};
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::guard::{Aimed, GuardParams, Verdict, guard_aimed};
use nav_rs::mppi::MppiParams;
use nav_rs::planner::{PlanOpts, Planner, SpinAStar, Turns, first_blocked, plan_turning};
use nav_rs::sim::{Rect, room};
use nav_rs::zones::{DEFAULT_MARGIN_M, ZoneLayer, footprint_touches};
use nav_rs::{Grid, Pose2};

mod common;
use common::{LIMITS, pose};

const DT: f64 = 0.05;

/// A small base's limits: v_max 0.2, w_max 0.5, a_lin 0.4, a_ang 1.5.
fn base() -> DiffDriveBase {
    DiffDriveBase { limits: LIMITS }
}

/// Goal tolerances: xy_tol_m 0.05 and yaw_tol_deg 5.
fn follow() -> FollowParams {
    FollowParams {
        xy_tol_m: 0.05,
        yaw_tol_rad: 5f64.to_radians(),
        ..FollowParams::default()
    }
}

/// The cost model: the box, inflation 0.8 m, scaling 4, unknown forbidden.
fn costs() -> CostParams {
    CostParams {
        footprint: REFERENCE_BOX,
        inflation_radius_m: 0.8,
        cost_scaling: 4.0,
        unknown_policy: UnknownPolicy::Forbid,
        ..CostParams::default()
    }
}

struct Scene {
    name: &'static str,
    /// Occupied from the start.
    walls: Vec<Rect>,
    /// Occupied from this many seconds on: an obstacle that appears mid-path.
    appears: Option<(f64, Rect)>,
    /// The same, its x measured from the box's nose where the base is then.
    appears_ahead: Option<(f64, Rect)>,
    start: Pose2,
    /// `(x, y, yaw)`.
    goal: (f64, f64, f64),
    /// The goal must be reached where asked, not where the planner may move it (0.25 m).
    exact: bool,
    max_s: f64,
}

/// An 8 x 8 m room at 0.05 m, all of it seen: free, `walls` occupied.
fn world(walls: &[Rect]) -> Grid<i8> {
    room(8.0, 0.05, walls)
}

fn scenes() -> Vec<Scene> {
    let wall = 0.05;
    vec![
        Scene {
            name: "open floor",
            walls: vec![],
            appears: None,
            appears_ahead: None,
            start: pose(0.0, 0.0, 0.0),
            goal: (3.0, 0.5, 90f64.to_radians()),
            exact: false,
            max_s: 40.0,
        },
        // The planner's 0.7 m corridor: wall cells' centres 0.375 m either side of y = 0, in a
        // wall across the room, so there is no way round.
        Scene {
            name: "0.7 m corridor",
            walls: vec![(0.6, 0.35, 2.6, 4.0), (0.6, -4.0, 2.6, -0.35)],
            appears: None,
            appears_ahead: None,
            start: pose(0.0, 0.0, 0.0),
            goal: (3.2, 0.0, 0.0),
            exact: false,
            max_s: 60.0,
        },
        // Up the block's west side and round its north-west corner.
        Scene {
            name: "L-corner",
            walls: vec![(0.6, -1.5, 3.0, 0.8)],
            appears: None,
            appears_ahead: None,
            start: pose(0.0, 0.0, 90.0),
            goal: (2.0, 1.6, 0.0),
            exact: false,
            max_s: 50.0,
        },
        // Along a wall to the wall-limited goal: wall cell centres at y 0.625, the goal 0.004 m
        // inside where the corner circle (0.4714 m) still clears them, so RPP may make its final
        // turn there. Nearer, the planner moves the goal off the wall.
        Scene {
            name: "goal near a wall",
            walls: vec![(-4.0, 0.6, 4.0, 0.6 + wall)],
            appears: None,
            appears_ahead: None,
            start: pose(0.0, 0.15, 0.0),
            goal: (2.0, 0.15, 0.0),
            exact: true,
            max_s: 40.0,
        },
        // A door 0.035 m wider than the box each side (cell centres at y -0.325 and 0.375, the
        // path at 0.025): a weave of a few degrees puts a corner on its jamb.
        Scene {
            name: "tight doorway",
            walls: vec![(1.5, -4.0, 1.5 + wall, -0.3), (1.5, 0.35, 1.5 + wall, 4.0)],
            appears: None,
            appears_ahead: None,
            start: pose(0.0, 0.025, 0.0),
            goal: (3.0, 0.025, 0.0),
            exact: true,
            max_s: 40.0,
        },
        // The 0.7 m corridor with a post standing a cell out of its left wall (centre y 0.325):
        // passed 0.035 m from the box's padded side each way, at y -0.025.
        Scene {
            name: "post in a corridor",
            walls: vec![
                (0.6, 0.35, 2.6, 4.0),
                (0.6, -4.0, 2.6, -0.35),
                (1.5, 0.3, 1.55, 0.35),
            ],
            appears: None,
            appears_ahead: None,
            start: pose(0.0, 0.0, 0.0),
            goal: (3.2, 0.0, 0.0),
            exact: false,
            max_s: 60.0,
        },
        // A corridor 0.95 m between wall cell centres turning 90 degrees left: the inner corner
        // (0.525, 0.475) is what a rollout scored by cost alone cuts.
        Scene {
            name: "corridor corner",
            walls: vec![
                (-4.0, -4.0, 4.0, -0.45),
                (-4.0, 0.45, 0.55, 4.0),
                (1.45, -4.0, 4.0, 4.0),
            ],
            appears: None,
            appears_ahead: None,
            start: pose(0.0, 0.0, 0.0),
            goal: (1.0, 2.0, 90f64.to_radians()),
            exact: false,
            max_s: 60.0,
        },
        // A wall across the room at x 1.5 with a 0.8 m door round y 0, in and out diagonally.
        Scene {
            name: "doorway",
            walls: vec![(1.5, -4.0, 1.5 + wall, -0.4), (1.5, 0.4, 1.5 + wall, 4.0)],
            appears: None,
            appears_ahead: None,
            start: pose(0.0, 0.5, 0.0),
            goal: (3.0, -0.5, 0.0),
            exact: false,
            max_s: 50.0,
        },
        // The sim's swerve: a 0.4 x 0.6 m box lands on the path 6 s in.
        Scene {
            name: "obstacle appears mid-path",
            walls: vec![],
            appears: Some((6.0, (2.2, -0.3, 2.6, 0.3))),
            appears_ahead: None,
            start: pose(0.0, 0.0, 0.0),
            goal: (3.6, 0.0, 0.0),
            exact: false,
            max_s: 60.0,
        },
    ]
}

#[derive(Debug, Default)]
struct Outcome {
    arrived: bool,
    t: f64,
    /// The last plan's end: the goal the planner settled on, within its 0.25 m tolerance.
    goal_used: (f64, f64),
    end: Pose2,
    /// Control ticks with an occupied cell under the box.
    contacts: usize,
    /// Control ticks the guard stopped, or slowed, the command.
    guard_stops: usize,
    guard_slowed: usize,
    replans: usize,
    /// MPPI only: steps it fell back to RPP, solves the budget cut, every solve's wall time.
    fallbacks: usize,
    budget_cuts: usize,
    solve_ms: Vec<f64>,
    /// Σ|Δv| of the commands the guard let through, m/s.
    dv_sum: f64,
    /// MPPI only: where a solved step gave way to RPP (not a fallback), after the opening.
    handed: Vec<Pose2>,
    /// MPPI only: steps `hands_over` gave RPP that turned in place, with a target, where the
    /// corner circle is blocked.
    handed_turns: usize,
}

fn mppi(budget: Duration) -> ControllerSpec {
    ControllerSpec::Mppi {
        follow: follow(),
        mppi: MppiParams {
            budget,
            ..MppiParams::default()
        },
    }
}

fn plan_from(cost: &Grid<u8>, q: Pose2, goal: (f64, f64, f64)) -> Vec<(f64, f64)> {
    let opts = PlanOpts {
        goal_tolerance_m: 0.25,
        footprint: REFERENCE_BOX,
        ..PlanOpts::default()
    };
    let turns = Turns::rpp(&follow(), base().limits.v_max, q.theta_rad, goal.2);
    plan_turning(cost, (q.x_m, q.y_m), (goal.0, goal.1), &opts, &turns).unwrap_or_default()
}

/// The way from `q`, by the planner whose paths `spec` drives as they are meant.
fn plan_for(
    spec: &ControllerSpec,
    cost: &Grid<u8>,
    q: Pose2,
    goal: (f64, f64, f64),
) -> Vec<(f64, f64)> {
    if !matches!(spec, ControllerSpec::Legs(_)) {
        return plan_from(cost, q, goal);
    }
    let opts = PlanOpts {
        goal_tolerance_m: 0.25,
        footprint: REFERENCE_BOX,
        ..PlanOpts::default()
    };
    let to = Pose2 {
        x_m: goal.0,
        y_m: goal.1,
        theta_rad: goal.2,
    };
    SpinAStar::new(opts, base().limits)
        .plan(cost, q, to)
        .unwrap_or_default()
}

fn run(scene: &Scene, spec: ControllerSpec) -> Outcome {
    run_guarded(scene, spec, true)
}

/// [`run`], the guard on every command or (`guarded` false) on none: what the controller does
/// on its own.
fn run_guarded(scene: &Scene, spec: ControllerSpec, guarded: bool) -> Outcome {
    run_painted(scene, spec, guarded, &|_| {}, &mut |_| {})
}

/// [`run_guarded`] on a world `paint` writes into after it is built (keep-out zones, as
/// a caller paints them: the planner, the crops and the truth all see them), `each` told every
/// pose the base reaches.
fn run_painted(
    scene: &Scene,
    spec: ControllerSpec,
    guarded: bool,
    paint: &dyn Fn(&mut Grid<i8>),
    each: &mut dyn FnMut(Pose2),
) -> Outcome {
    let world = |walls: &[Rect]| {
        let mut g = world(walls);
        paint(&mut g);
        g
    };
    let (b, params) = (base(), costs());
    let static_world = world(&scene.walls);
    let mut walls = scene.walls.clone();
    if let Some((_, r)) = scene.appears {
        walls.push(r);
    }
    let mut late_world = world(&walls);
    let mut appears = scene.appears.map(|(t, _)| t);
    let gp = GuardParams {
        footprint: REFERENCE_BOX,
        unknown_policy: UnknownPolicy::Forbid,
        ..GuardParams::default()
    };
    let mut c = LocalController::new(spec);
    let mut out = Outcome::default();
    let mut q = scene.start;
    let mut cost = costmap(&static_world, &params);
    let mut path = plan_for(&spec, &cost, q, scene.goal);
    assert!(path.len() >= 2, "{}: no plan", scene.name);
    if std::env::var_os("SCENARIO_PATHS").is_some() {
        println!("{}: {:?}", scene.name, path);
    }
    let mut crop = crop_costmap(&static_world, q.x_m, q.y_m, 80, &params);
    let mut last_v = 0.0;
    let (mut solved, mut was_rpp) = (false, false);
    for n in 0..(scene.max_s / DT) as usize {
        let t = n as f64 * DT;
        if let Some((at, (x0, y0, x1, y1))) = scene.appears_ahead
            && appears.is_none()
            && t >= at
        {
            let nose = q.x_m + REFERENCE_BOX_NOSE_M;
            walls.push((nose + x0, y0, nose + x1, y1));
            late_world = world(&walls);
            appears = Some(at);
        }
        let g = match appears {
            Some(at) if t >= at => &late_world,
            _ => &static_world,
        };
        if n % 2 == 0 {
            crop = crop_costmap(g, q.x_m, q.y_m, 80, &params);
        }
        if n % 20 == 0 {
            // A global plan at 1 Hz; the kept path is swapped only when the crop blocks it.
            cost = costmap(g, &params);
            if first_blocked(&path, &crop, &REFERENCE_BOX).is_some() {
                let fresh = plan_for(&spec, &cost, q, scene.goal);
                if fresh.len() >= 2 {
                    path = fresh;
                    c.new_path();
                    out.replans += 1;
                }
            }
        }
        let input = ControlInput {
            pose: q,
            path: &path,
            legs: &[],
            goal_yaw: scene.goal.2,
            crop: Some(&crop),
            movers: &[],
            dt: DT,
            footprint: REFERENCE_BOX,
        };
        c.prepare(&b, &input);
        let t0 = Instant::now();
        let s = c.step(&b, &input);
        if s.samples > 0 {
            out.solve_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            out.budget_cuts += usize::from(s.evaluated < s.samples);
        }
        out.fallbacks += usize::from(s.fell_back);
        let rpp_drove = s.samples == 0;
        if solved && rpp_drove && !was_rpp {
            out.handed.push(q);
        }
        if let LocalController::Mppi(m) = &c
            && m.handed_over()
            && c.turning_to().is_some()
            && REFERENCE_BOX.turn_hit(&crop, q.x_m, q.y_m).is_some()
        {
            out.handed_turns += 1;
        }
        solved |= !rpp_drove;
        was_rpp = rpp_drove;
        let (cmd, v) = if guarded {
            let aimed = Aimed {
                cmd: s.cmd,
                turn_to: c.turning_to(),
            };
            guard_aimed(aimed, q, Some(&crop), 0, &[], &b, &gp)
        } else {
            (s.cmd, Verdict::Admit)
        };
        match v {
            Verdict::Stopped(_) => {
                out.guard_stops += 1;
                c.note_stopped();
            }
            Verdict::Slowed => out.guard_slowed += 1,
            _ => {}
        }
        out.dv_sum += (cmd.v - last_v).abs();
        last_v = cmd.v;
        q = b.step(q, cmd, DT);
        each(q);
        let truth = costmap(g, &params);
        out.contacts += usize::from(
            REFERENCE_BOX
                .first_hit(&truth, q.x_m, q.y_m, q.theta_rad)
                .is_some(),
        );
        out.t = t + DT;
        if c.done() {
            out.arrived = true;
            break;
        }
    }
    out.end = q;
    out.goal_used = *path.last().expect("a plan");
    out
}

/// Every pass criterion but the budget's, for `scene`'s outcome.
fn check(scene: &Scene, o: &Outcome, who: &str) {
    let (gx, gy, gyaw) = scene.goal;
    let f = follow();
    let d = (o.end.x_m - o.goal_used.0).hypot(o.end.y_m - o.goal_used.1);
    let moved = (o.goal_used.0 - gx).hypot(o.goal_used.1 - gy);
    let room = if scene.exact { 0.01 } else { 0.25 };
    let yaw = nav_rs::wrap(o.end.theta_rad - gyaw).abs();
    assert!(
        o.arrived && d <= f.xy_tol_m + 0.01 && moved <= room + 1e-9 && yaw <= f.yaw_tol_rad + 1e-6,
        "{who} {}: not at the goal after {:.1} s, {d:.3} m and {:.1} deg off, at {:?}, {} guard stops",
        scene.name,
        o.t,
        yaw.to_degrees(),
        o.end,
        o.guard_stops
    );
    assert_eq!(
        o.contacts, 0,
        "{who} {}: box on an occupied cell",
        scene.name
    );
    assert_eq!(
        o.guard_stops, 0,
        "{who} {}: the guard stopped it",
        scene.name
    );
}

#[test]
fn mppi_drives_every_scenario() {
    for s in scenes() {
        let o = run(&s, mppi(Duration::MAX));
        println!(
            "mppi {:28} {:5.1} s replans {} fallbacks {} slowed {} dv {:.3} end ({:.2},{:.2})",
            s.name, o.t, o.replans, o.fallbacks, o.guard_slowed, o.dv_sum, o.end.x_m, o.end.y_m
        );
        check(&s, &o, "mppi");
    }
}

#[test]
fn legs_drive_spin_plans_through_every_scenario() {
    for s in scenes() {
        let o = run(&s, ControllerSpec::Legs(follow()));
        println!(
            "legs {:28} {:5.1} s replans {} slowed {} end ({:.2},{:.2})",
            s.name, o.t, o.replans, o.guard_slowed, o.end.x_m, o.end.y_m
        );
        check(&s, &o, "legs");
    }
}

#[test]
fn rpp_drives_every_scenario() {
    for s in scenes() {
        let o = run(&s, ControllerSpec::Rpp(follow()));
        println!(
            "rpp  {:28} {:5.1} s replans {} slowed {} end ({:.2},{:.2})",
            s.name, o.t, o.replans, o.guard_slowed, o.end.x_m, o.end.y_m
        );
        check(&s, &o, "rpp");
    }
}

/// A goal in [`scenes`]' door, facing through it: its corner circle reaches both jambs, so the
/// planner has the base turn back on the door's axis and drive straight in. MPPI hands over up to
/// 4.9 deg off there; the guard admits that trim (`guard_aimed`), where a full-circle check
/// would hold the base.
fn doorway_goal() -> Scene {
    let wall = 0.05;
    Scene {
        name: "goal in a doorway",
        walls: vec![(1.5, -4.0, 1.5 + wall, -0.4), (1.5, 0.4, 1.5 + wall, 4.0)],
        appears: None,
        appears_ahead: None,
        start: pose(-1.0, -1.5, 0.0),
        goal: (1.525, 0.0, 0.0),
        exact: true,
        max_s: 60.0,
    }
}

#[test]
fn both_turn_before_a_doorway_goal_and_drive_straight_in() {
    let s = doorway_goal();
    for (who, spec) in both() {
        check(&s, &run(&s, spec), who);
    }
}

/// The scenarios at the default 1 ms budget on the machine running the test: no solve may be cut.
/// Timing, so ignored by default and meaningful only in a release build on the CPU you deploy to.
#[test]
#[ignore]
fn mppi_fits_a_1_ms_budget() {
    let mut all = Vec::new();
    for s in scenes() {
        // `MPPI_SCENARIO_UNBUDGETED=1`: the same timings with no cut, to see what a cut hid.
        let budget = match std::env::var_os("MPPI_SCENARIO_UNBUDGETED") {
            Some(_) => Duration::MAX,
            None => Duration::from_millis(1),
        };
        let mut o = run(&s, mppi(budget));
        check(&s, &o, "mppi at 1 ms");
        o.solve_ms.sort_by(f64::total_cmp);
        let n = o.solve_ms.len();
        println!(
            "{:28} solves {n} cuts {} p50 {:.3} p99 {:.3} max {:.3} ms",
            s.name,
            o.budget_cuts,
            o.solve_ms[n / 2],
            o.solve_ms[(n * 99).div_ceil(100) - 1],
            o.solve_ms[n - 1]
        );
        all.push((s.name, o.budget_cuts));
    }
    assert!(all.iter().all(|&(_, c)| c == 0), "{all:?}");
}

/// Driving straight at 0.2 m/s, a 0.2 m post appears on the path `ahead_m` in front of the box's
/// nose.
fn post_ahead(ahead_m: f64) -> Scene {
    Scene {
        name: "post appears ahead",
        walls: vec![],
        appears: None,
        appears_ahead: Some((4.0, (ahead_m, -0.1, ahead_m + 0.2, 0.1))),
        start: pose(0.0, 0.0, 0.0),
        goal: (3.6, 0.0, 0.0),
        exact: false,
        max_s: 60.0,
    }
}

fn both() -> [(&'static str, ControllerSpec); 2] {
    [
        ("rpp", ControllerSpec::Rpp(follow())),
        ("mppi", mppi(Duration::MAX)),
    ]
}

/// 0.03 m ahead, inside the 0.05 m a 0.4 m/s^2 base needs to stop: only the guard keeps either
/// controller off it (RPP drives on until the next 1 Hz plan). 0.5 m ahead both go round it
/// with the guard never stopping them.
#[test]
fn a_post_appearing_ahead_is_never_touched() {
    for (who, spec) in both() {
        let o = run(&post_ahead(0.03), spec);
        assert_eq!(
            o.contacts, 0,
            "{who} 0.03 m: touched it ({} guard stops)",
            o.guard_stops
        );
    }
    for (who, spec) in both() {
        let s = post_ahead(0.5);
        check(&s, &run(&s, spec), who);
    }
}

/// A post 0.15 m ahead: the 1 Hz replan routes round it, opening with a turn in place, and both
/// controllers arrive with the guard never stopping them. Driven by MPPI, the base would carry its
/// speed on into the turn and wedge against the post with every arc and the turn refused, so the
/// replan's opening turn is RPP's, as Nav2's rotation shim does it.
#[test]
fn both_go_round_a_post_appearing_0_15_m_ahead() {
    for (who, spec) in both() {
        let s = post_ahead(0.15);
        let o = run(&s, spec);
        assert!(o.replans >= 1, "{who}: never replanned");
        check(&s, &o, who);
    }
}

/// With no guard at all, MPPI's own refusals keep it off a post that appears 0.15 m ahead.
#[test]
fn mppi_keeps_off_a_post_by_itself() {
    let o = run_guarded(&post_ahead(0.15), mppi(Duration::MAX), false);
    assert_eq!(o.contacts, 0);
}

/// The padded box's nose, metres ahead of the axle.
const REFERENCE_BOX_NOSE_M: f64 = 0.3507;

/// A start the plan leaves with a 0.49 rad turn left, and a cell
/// behind it 0.426 m out, inside the corner circle but off that turn's arc. The planner's map
/// lacks the cell, the crop has it from the start, as when the plan is made on a coarser global
/// map. The circle rule would hold the turn there; judged on its arc, both controllers turn and
/// arrive with no stop.
fn opening_turn_cell_behind() -> Scene {
    Scene {
        name: "opening turn, cell behind",
        walls: vec![],
        appears: Some((0.0, (-0.45, -0.05, -0.40, 0.0))),
        appears_ahead: None,
        start: pose(0.0, 0.0, 0.0),
        goal: (3.0, 1.6, 1.6f64.atan2(3.0)),
        exact: false,
        max_s: 40.0,
    }
}

#[test]
fn both_open_with_a_turn_beside_a_cell_off_its_arc() {
    let s = opening_turn_cell_behind();
    let crop = crop_costmap(&world(&[s.appears.unwrap().1]), 0.0, 0.0, 80, &costs());
    assert!(
        REFERENCE_BOX.turn_hit(&crop, 0.0, 0.0).is_some(),
        "inside the circle"
    );
    let path = plan_from(&costmap(&world(&[]), &costs()), s.start, s.goal);
    for (who, spec) in both() {
        let mut c = LocalController::new(spec);
        let first = c.step(
            &base(),
            &ControlInput {
                pose: s.start,
                path: &path,
                legs: &[],
                goal_yaw: s.goal.2,
                crop: Some(&crop),
                movers: &[],
                dt: DT,
                footprint: REFERENCE_BOX,
            },
        );
        assert!(
            first.cmd.v == 0.0 && first.cmd.w > 0.0,
            "{who}: opens with {:?}",
            first.cmd
        );
        let o = run(&s, spec);
        assert_eq!(o.replans, 0, "{who}");
        check(&s, &o, who);
    }
}

/// Standing in [`doorway_goal`]'s door, facing through it, with a post 0.5 m ahead and right that
/// leaves no straight lead-out: the goal ahead and left opens with a turn of about 25 deg. The
/// corner circle reaches both jambs, the arc of that turn neither, so the planner plans it at
/// once (on the circle it refused it) and the guard admits it.
fn doorway_start() -> Scene {
    let wall = 0.05;
    Scene {
        name: "start in a doorway",
        walls: vec![
            (1.5, -4.0, 1.5 + wall, -0.4),
            (1.5, 0.4, 1.5 + wall, 4.0),
            (2.0, -0.25, 2.1, -0.15),
        ],
        appears: None,
        appears_ahead: None,
        start: pose(1.525, 0.0, 0.0),
        goal: (3.5, 0.9, 0.9f64.atan2(1.975)),
        exact: false,
        max_s: 40.0,
    }
}

#[test]
fn both_open_with_a_turn_in_a_doorway_on_its_arc() {
    let s = doorway_start();
    let cost = costmap(&world(&s.walls), &costs());
    let (x, y) = (s.start.x_m, s.start.y_m);
    assert!(REFERENCE_BOX.turn_hit(&cost, x, y).is_some(), "the jambs");
    let path = plan_from(&cost, s.start, s.goal);
    assert!(path.len() >= 2, "no plan");
    let h = (path[1].1 - y).atan2(path[1].0 - x);
    assert!(h > 0.2, "no lead-out: {path:?}");
    for (who, spec) in both() {
        let o = run(&s, spec);
        assert_eq!(o.replans, 0, "{who}");
        check(&s, &o, who);
    }
}

/// One occupied cell, 2 cm square, at `(x, y)`: a single grid cell in [`world`].
fn speck(x: f64, y: f64) -> Rect {
    (x - 0.01, y - 0.01, x + 0.01, y + 0.01)
}

/// Every cell `step` cells apart within the corner circle round `c`, off the box at `yaw`.
fn specks_round(
    cost_of: impl Fn(Rect) -> Grid<u8>,
    c: (f64, f64),
    yaw: f64,
    step: i32,
) -> Vec<Rect> {
    let mut out = Vec::new();
    for ix in (-10..=10).step_by(step as usize) {
        for iy in (-10..=10).step_by(step as usize) {
            let r = speck(c.0 + 0.05 * f64::from(ix), c.1 + 0.05 * f64::from(iy));
            let cost = cost_of(r);
            if REFERENCE_BOX.turn_hit(&cost, c.0, c.1).is_some()
                && REFERENCE_BOX.first_hit(&cost, c.0, c.1, yaw).is_none()
            {
                out.push(r);
            }
        }
    }
    out
}

/// The opening turn judged on its arc, swept: from rest facing east, a cell in the corner circle
/// every 0.1 m, goals 1.5 m out on four bearings. Wherever the plan opens with a turn in place both
/// controllers make it with the guard never stopping them and the box never on a cell.
#[test]
fn both_open_on_the_arc_from_rest_with_no_guard_stop() {
    let s0 = (0.025, 0.025);
    let (mut tried, mut bad) = (0, Vec::new());
    for deg in [30.0f64, 100.0, -45.0, 150.0] {
        let g = (
            s0.0 + 1.5 * deg.to_radians().cos(),
            s0.1 + 1.5 * deg.to_radians().sin(),
        );
        for cell in specks_round(|r| costmap(&world(&[r]), &costs()), s0, 0.0, 2) {
            let s = Scene {
                name: "opening sweep",
                walls: vec![cell],
                appears: None,
                appears_ahead: None,
                start: pose(s0.0, s0.1, 0.0),
                goal: (g.0, g.1, deg.to_radians()),
                exact: false,
                max_s: 40.0,
            };
            let path = plan_from(&costmap(&world(&s.walls), &costs()), s.start, s.goal);
            // A plan straight ahead is a lead-out: the circle's, not the arc's.
            if path.len() < 2 || (path[1].1 - s0.1).atan2(path[1].0 - s0.0).abs() < 0.15 {
                continue;
            }
            tried += 1;
            for (who, spec) in both() {
                let o = run(&s, spec);
                if o.guard_stops > 0 || o.contacts > 0 {
                    bad.push((who, deg, cell, o.guard_stops, o.contacts));
                }
            }
        }
    }
    println!("opening sweep from rest: {tried} plans, {} runs", 2 * tried);
    assert!(tried >= 20, "only {tried} opening turns on an arc");
    assert!(bad.is_empty(), "{} of {tried}: {bad:?}", bad.len());
}

/// Drives east from (-1, 0.025) on a straight path and at `t_swap`, at speed, swaps in a plan
/// to `goal` from where it is, as a control loop does on a new goal. `None` if that plan opens with no
/// turn, the box is on a cell there, or there is no plan. Else the run after the swap, where it
/// swapped, and whether the corner circle was blocked there.
fn run_swapped(
    walls: &[Rect],
    goal: (f64, f64, f64),
    spec: ControllerSpec,
    t_swap: f64,
) -> Option<(Outcome, Pose2, bool)> {
    let (b, params) = (base(), costs());
    let w = world(walls);
    let cost = costmap(&w, &params);
    let gp = GuardParams {
        footprint: REFERENCE_BOX,
        unknown_policy: UnknownPolicy::Forbid,
        ..GuardParams::default()
    };
    let mut c = LocalController::new(spec);
    let mut out = Outcome::default();
    let mut q = pose(-1.0, 0.025, 0.0);
    let mut path = vec![(-1.0, 0.025), (3.0, 0.025)];
    let (mut swapped, mut circle, mut at) = (false, false, q);
    for n in 0..(40.0 / DT) as usize {
        let t = n as f64 * DT;
        if !swapped && t >= t_swap {
            if REFERENCE_BOX
                .first_hit(&cost, q.x_m, q.y_m, q.theta_rad)
                .is_some()
            {
                return None;
            }
            circle = REFERENCE_BOX.turn_hit(&cost, q.x_m, q.y_m).is_some();
            let fresh = plan_from(&cost, q, goal);
            if fresh.len() < 2 {
                return None;
            }
            let h = (fresh[1].1 - q.y_m).atan2(fresh[1].0 - q.x_m);
            if nav_rs::wrap(h - q.theta_rad).abs() < 0.15 {
                return None;
            }
            path = fresh;
            c.new_path();
            (swapped, at) = (true, q);
        }
        let crop = crop_costmap(&w, q.x_m, q.y_m, 80, &params);
        let input = ControlInput {
            pose: q,
            path: &path,
            legs: &[],
            goal_yaw: if swapped { goal.2 } else { 0.0 },
            crop: Some(&crop),
            movers: &[],
            dt: DT,
            footprint: REFERENCE_BOX,
        };
        c.prepare(&b, &input);
        let s = c.step(&b, &input);
        let aimed = Aimed {
            cmd: s.cmd,
            turn_to: c.turning_to(),
        };
        let (cmd, v) = guard_aimed(aimed, q, Some(&crop), 0, &[], &b, &gp);
        if let Verdict::Stopped(_) = v {
            out.guard_stops += usize::from(swapped);
            c.note_stopped();
        }
        q = b.step(q, cmd, DT);
        out.contacts += usize::from(
            REFERENCE_BOX
                .first_hit(&cost, q.x_m, q.y_m, q.theta_rad)
                .is_some(),
        );
        out.t = t + DT;
        if swapped && c.done() {
            out.arrived = true;
            break;
        }
    }
    out.end = q;
    Some((out, at, circle))
}

/// The opening turn of a plan swapped in at speed (the carrot then further out than from rest),
/// judged on its arc: a cell every 0.1 m in the corner circle where the swap happens, goals on
/// three bearings. Both controllers arrive, the guard never stopping them.
#[test]
fn both_open_on_the_arc_after_a_swap_at_speed_with_no_guard_stop() {
    // Where it swaps with nothing in the way, at full speed: every cell below is placed round it.
    let (_, q0, _) = run_swapped(&[], (2.0, 2.0, 0.0), both()[0].1, 1.0).expect("a swap");
    let x0 = q0.x_m;
    let (mut tried, mut bad) = (0, Vec::new());
    for deg in [45.0f64, 135.0, -60.0] {
        let g = (
            x0 + 1.5 * deg.to_radians().cos(),
            0.025 + 1.5 * deg.to_radians().sin(),
            deg.to_radians(),
        );
        for ix in (-10..=10).step_by(2) {
            for iy in (-10..=10).step_by(2) {
                let cell = (
                    ((x0 / 0.05).round() * 0.05 + 0.025 + 0.05 * f64::from(ix)),
                    0.025 + 0.05 * f64::from(iy),
                );
                // Off the lane it drove in on.
                if (cell.0 - x0).hypot(cell.1 - 0.025) > 0.5
                    || (cell.1 - 0.025).abs() < 0.35 && cell.0 < x0 + 0.5
                {
                    continue;
                }
                let walls = [speck(cell.0, cell.1)];
                for (who, spec) in both() {
                    let Some((o, _, circle)) = run_swapped(&walls, g, spec, 1.0) else {
                        continue;
                    };
                    if !circle {
                        continue;
                    }
                    tried += 1;
                    if o.guard_stops > 0 || o.contacts > 0 || !o.arrived {
                        bad.push((who, deg, cell, o.guard_stops, o.contacts, o.arrived));
                    }
                }
            }
        }
    }
    println!("opening sweep after a swap: {tried} runs");
    assert!(tried >= 20, "only {tried} swaps with the circle blocked");
    assert!(bad.is_empty(), "{} of {tried}: {bad:?}", bad.len());
}

/// From (0.025, 0.025) facing east beside a wall 0.375 m to the right, to a goal 1.2 m out at
/// `deg`, with a cell at `cell` if any.
fn lead_out_scene(deg: f64, cell: Option<(f64, f64)>) -> Scene {
    let s0 = (0.025, 0.025);
    let mut walls = vec![(-0.3, -0.385, 1.4, -0.365)];
    walls.extend(cell.map(|c| speck(c.0, c.1)));
    Scene {
        name: "lead-out",
        walls,
        appears: None,
        appears_ahead: None,
        start: pose(s0.0, s0.1, 0.0),
        goal: (
            s0.0 + 1.2 * deg.to_radians().cos(),
            s0.1 + 1.2 * deg.to_radians().sin(),
            deg.to_radians(),
        ),
        exact: false,
        max_s: 30.0,
    }
}

/// The end of `path`'s straight lead-out along the start's heading, if it opens with one.
fn lead_out_end(path: &[(f64, f64)], start: Pose2) -> Option<(f64, f64)> {
    let p = *path.get(1)?;
    let (dx, dy) = (p.0 - start.x_m, p.1 - start.y_m);
    let along = dx * start.theta_rad.cos() + dy * start.theta_rad.sin();
    let off = -dx * start.theta_rad.sin() + dy * start.theta_rad.cos();
    (path.len() > 2 && along > 0.25 && off.abs() < 1e-9).then_some(p)
}

/// Hand-overs to RPP in one sweep run, at most. More is MPPI and RPP flapping on one turn.
const MAX_HANDED: usize = 5;

/// Each controller on `scenes`, keeping those `judged` says the planner judged on an arc: at
/// least `min` kept, and no run a guard stop, a contact, a failed arrival or more than
/// [`MAX_HANDED`] hand-overs spoiled.
fn sweep_clean(
    what: &str,
    scenes: impl IntoIterator<Item = Scene>,
    judged: impl Fn(&Scene, &[(f64, f64)], &Grid<u8>) -> bool,
    min: usize,
) {
    let (mut tried, mut bad) = (0, Vec::new());
    for s in scenes {
        let cost = costmap(&world(&s.walls), &costs());
        let path = plan_from(&cost, s.start, s.goal);
        if path.len() < 2 || !judged(&s, &path, &cost) {
            continue;
        }
        tried += 1;
        for (who, spec) in both() {
            let o = run(&s, spec);
            let d = (o.end.x_m - o.goal_used.0).hypot(o.end.y_m - o.goal_used.1);
            if !o.arrived
                || o.guard_stops > 0
                || o.contacts > 0
                || d > follow().xy_tol_m + 0.01
                || o.handed.len() > MAX_HANDED
            {
                bad.push(format!(
                    "{who} goal {:.0} deg walls {:?}: arrived {} in {:.1} s, {} stops, {} contacts, \
                     {} hand-overs, at ({:.3}, {:.3}, {:.1} deg)",
                    s.goal.2.to_degrees(),
                    s.walls.last(),
                    o.arrived,
                    o.t,
                    o.guard_stops,
                    o.contacts,
                    o.handed.len(),
                    o.end.x_m,
                    o.end.y_m,
                    o.end.theta_rad.to_degrees()
                ));
            }
        }
    }
    println!(
        "{what} sweep: {tried} plans, {} bad of {} runs",
        bad.len(),
        2 * tried
    );
    assert!(tried >= min, "only {tried} {what} turns on an arc");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// [`lead_out_scene`] with a cell every `step` cells over the box's way out and back, off the
/// box at the start, on goals behind at four bearings.
fn lead_out_scenes(step: usize) -> Vec<Scene> {
    let mut out = Vec::new();
    for deg in [120.0, 150.0, 180.0, -150.0] {
        for ix in (0..=28).step_by(step) {
            for iy in (0..=10).step_by(step) {
                let cell = (-0.375 + 0.05 * ix as f64, 0.175 + 0.05 * iy as f64);
                let s = lead_out_scene(deg, Some(cell));
                let cost = costmap(&world(&s.walls), &costs());
                let q = s.start;
                if REFERENCE_BOX
                    .first_hit(&cost, q.x_m, q.y_m, q.theta_rad)
                    .is_none()
                {
                    out.push(s);
                }
            }
        }
    }
    out
}

/// Whether `path` leads out and its turn back was judged on its arc: the corner circle at the
/// lead-out's end is blocked.
fn lead_out_on_arc(s: &Scene, path: &[(f64, f64)], cost: &Grid<u8>) -> bool {
    lead_out_end(path, s.start).is_some_and(|e| REFERENCE_BOX.turn_hit(cost, e.0, e.1).is_some())
}

/// Lead-out ends judged on their arc, swept: both controllers make the turn back with no guard
/// stop and arrive. The full sweep; the normal suite runs
/// [`both_make_the_hard_turns_in_place`]'s first row.
#[test]
#[ignore]
fn both_turn_back_at_a_lead_out_on_its_arc_swept() {
    sweep_clean("lead-out", lead_out_scenes(1), lead_out_on_arc, 40);
}

/// Straight from 2 m out on bearing `from_deg` (facing the goal) to a goal at (2.025, 0.025)
/// facing `deg`, a cell at `cell`.
fn final_scene(from_deg: f64, deg: f64, cell: (f64, f64)) -> Scene {
    let (s, c) = from_deg.to_radians().sin_cos();
    Scene {
        name: "final turn",
        walls: vec![speck(cell.0, cell.1)],
        appears: None,
        appears_ahead: None,
        start: pose(2.025 - 2.0 * c, 0.025 - 2.0 * s, from_deg),
        goal: (2.025, 0.025, deg.to_radians()),
        exact: false,
        max_s: 30.0,
    }
}

/// [`final_scene`] with a cell every `step` cells round the goal, inside its corner circle and
/// off the box arriving, on three arrivals and five goal headings.
fn final_scenes(step: usize) -> Vec<Scene> {
    let g = (2.025, 0.025);
    let mut out = Vec::new();
    for from in [0.0, 40.0, -40.0] {
        let cost_of = |r: Rect| costmap(&world(&[r]), &costs());
        for r in specks_round(cost_of, g, f64::to_radians(from), step as i32) {
            for deg in [45.0, 90.0, 135.0, -60.0, -120.0] {
                out.push(final_scene(
                    from,
                    from + deg,
                    ((r.0 + r.2) / 2.0, (r.1 + r.3) / 2.0),
                ));
            }
        }
    }
    out
}

/// Whether the plan's final turn was judged on its arc: it turns where the corner circle is
/// blocked, at its end or the tolerance short of it.
fn final_on_arc(s: &Scene, path: &[(f64, f64)], cost: &Grid<u8>) -> bool {
    let (a, b) = (path[path.len() - 2], path[path.len() - 1]);
    let l = (b.0 - a.0).hypot(b.1 - a.1).max(1e-9);
    let back = follow().xy_tol_m / l;
    let short = (b.0 + back * (a.0 - b.0), b.1 + back * (a.1 - b.1));
    let off = nav_rs::wrap(s.goal.2 - (b.1 - a.1).atan2(b.0 - a.0)).abs() > follow().yaw_tol_rad;
    off && [b, short]
        .iter()
        .any(|q| REFERENCE_BOX.turn_hit(cost, q.0, q.1).is_some())
}

/// Turns in place that are easy to get wrong, both controllers arriving with no guard stop and at
/// most [`MAX_HANDED`] hand-overs, each row a case that could stall:
/// - a lead-out (a wall 0.375 m to the right, a cell 0.4 m to the left, the goal
///   1.2 m back at 150 deg): the plan leads out to where the turn back clears its arc, its corner
///   circle still blocked, and MPPI hands RPP that turn (`hands`);
/// - RPP arriving 7 deg past its last legs, where a 175 deg turn runs the other way round into a
///   cell, and arriving off its last leg's line, where the arc reaches a cell it clears on the
///   line;
/// - MPPI 0.07 m past a goal on a bent arrival, creeping to its heading under 0.02 m/s;
/// - a start backed up to a wall (cell centres 0.35 m behind), the goal 1.2 m left facing north:
///   MPPI arrives beside it with the goal point over 0.6 rad off its nose, a turn the guard
///   refuses; handed to RPP, RPP would sit on it. Not handed over, MPPI's arcs get there.
#[test]
fn both_make_the_hard_turns_in_place() {
    let wall_behind = Scene {
        name: "wall behind",
        walls: vec![(-0.335, -4.0, -0.315, 4.0)],
        appears: None,
        appears_ahead: None,
        start: pose(0.025, 0.025, 0.0),
        goal: (0.025, 1.225, 90f64.to_radians()),
        exact: false,
        max_s: 30.0,
    };
    for (s, hands) in [
        (lead_out_scene(150.0, Some((0.025, 0.425))), true),
        (final_scene(40.0, 175.0, (1.925, -0.425)), false),
        (final_scene(-40.0, -160.0, (1.675, 0.275)), false),
        (lead_out_scene(120.0, Some((-0.075, 0.425))), false),
        (wall_behind, false),
    ] {
        if hands {
            let cost = costmap(&world(&s.walls), &costs());
            let path = plan_from(&cost, s.start, s.goal);
            let lead = lead_out_end(&path, s.start).expect("a lead-out");
            assert!(
                REFERENCE_BOX.turn_hit(&cost, lead.0, lead.1).is_some(),
                "{path:?}"
            );
        }
        for (who, spec) in both() {
            let o = run(&s, spec);
            check(&s, &o, who);
            let n = o.handed.len();
            assert!(n <= MAX_HANDED, "{who} {}: {n} hand-overs", s.name);
            // RPP's turns in place under MPPI: a target set, the circle blocked.
            assert!(
                !hands || who == "rpp" || o.handed_turns > 0,
                "{who}: MPPI turned itself"
            );
        }
    }
}

/// Final turns judged on their arc, swept: both controllers turn onto the goal's heading with no
/// guard stop. The full sweep.
#[test]
#[ignore]
fn both_make_the_final_turn_on_its_arc_swept() {
    sweep_clean("final", final_scenes(1), final_on_arc, 100);
}

/// A square zone across the straight line to the goal and a sliver beside it, painted into the
/// world as a caller paints them (after the speck filter, before inflating): the planner, the
/// controllers' crops and the guard all see the zones as obstacles. The straight plan without
/// them crosses the square; with them, MPPI and RPP both reach the goal, and on every tick
/// neither the padded box touches the zone mask (margin included) nor the bare box overlaps a
/// zone itself.
#[test]
fn mppi_and_rpp_never_put_the_box_in_a_zone() {
    let square = vec![[1.2, -0.4], [1.8, -0.4], [1.8, 0.4], [1.2, 0.4]];
    // 1 cm thick, missing every cell centre it lies across.
    let sliver = vec![[1.0, -1.205], [2.2, -1.205], [2.2, -1.195]];
    let polys = vec![square, sliver];
    let zones = ZoneLayer::new(polys.clone(), DEFAULT_MARGIN_M, 1).unwrap();
    let bare_zones = ZoneLayer::new(polys, 0.0, 1).unwrap();
    let scene = Scene {
        name: "zones across the way",
        walls: vec![],
        appears: None,
        appears_ahead: None,
        start: pose(0.0, 0.0, 0.0),
        goal: (3.0, 0.0, 0.0),
        exact: true,
        max_s: 60.0,
    };
    let empty = world(&[]);
    let mask = zones.rasterise(&empty);
    let bare = bare_zones.rasterise(&empty);
    let open = plan_from(&costmap(&empty, &costs()), scene.start, scene.goal);
    let crosses = open.windows(2).any(|w| {
        (0..=100).any(|k| {
            let f = f64::from(k) / 100.0;
            let (x, y) = (
                w[0].0 + f * (w[1].0 - w[0].0),
                w[0].1 + f * (w[1].1 - w[0].1),
            );
            footprint_touches(&bare, &REFERENCE_BOX, x, y, 0.0)
        })
    });
    assert!(
        crosses,
        "the plan without zones crosses the square: the scene tests something"
    );
    let unpadded = nav_rs::footprint::Footprint::Rect {
        x_min_m: nav_rs::footprint::REFERENCE_BOX_M[0],
        x_max_m: nav_rs::footprint::REFERENCE_BOX_M[1],
        y_min_m: nav_rs::footprint::REFERENCE_BOX_M[2],
        y_max_m: nav_rs::footprint::REFERENCE_BOX_M[3],
    };
    for (who, spec) in both() {
        let (mut in_margin, mut in_zone, mut ticks) = (0, 0, 0);
        let o = run_painted(
            &scene,
            spec,
            true,
            &|g| {
                zones.paint(g);
            },
            &mut |q| {
                ticks += 1;
                in_margin += usize::from(footprint_touches(
                    &mask,
                    &REFERENCE_BOX,
                    q.x_m,
                    q.y_m,
                    q.theta_rad,
                ));
                in_zone += usize::from(box_overlaps(&unpadded, q, &bare));
            },
        );
        println!(
            "{who} {}: {:.1} s, {ticks} ticks, replans {}, end ({:.2},{:.2})",
            scene.name, o.t, o.replans, o.end.x_m, o.end.y_m
        );
        check(&scene, &o, who);
        assert_eq!(in_margin, 0, "{who}: the padded box on a margin cell");
        assert_eq!(in_zone, 0, "{who}: the bare box over a zone cell");
    }
}

/// Whether the bare outline `fp` at `q` overlaps any marked cell of `mask` as a square: the
/// exact test (separating axes of the box and the cell), not the centre rule.
fn box_overlaps(fp: &nav_rs::footprint::Footprint, q: Pose2, mask: &Grid<bool>) -> bool {
    let nav_rs::footprint::Footprint::Rect {
        x_min_m,
        x_max_m,
        y_min_m,
        y_max_m,
    } = *fp
    else {
        unreachable!("a box")
    };
    let (s, c) = q.theta_rad.sin_cos();
    let corners: Vec<(f64, f64)> = [
        (x_min_m, y_min_m),
        (x_max_m, y_min_m),
        (x_max_m, y_max_m),
        (x_min_m, y_max_m),
    ]
    .iter()
    .map(|&(x, y)| (q.x_m + c * x - s * y, q.y_m + s * x + c * y))
    .collect();
    let h = mask.res / 2.0;
    (0..mask.data.len()).filter(|&i| mask.data[i]).any(|i| {
        let (cx, cy) = mask.center(i % mask.width, i / mask.width);
        let square = [
            (cx - h, cy - h),
            (cx + h, cy - h),
            (cx + h, cy + h),
            (cx - h, cy + h),
        ];
        // Separated along an axis: the cell's two, then the box's two.
        let apart = |ax: (f64, f64)| {
            let span = |pts: &[(f64, f64)]| {
                pts.iter()
                    .map(|p| p.0 * ax.0 + p.1 * ax.1)
                    .fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)))
            };
            let (a, b) = (span(&corners), span(&square));
            a.1 < b.0 || b.1 < a.0
        };
        ![(1.0, 0.0), (0.0, 1.0), (c, s), (-s, c)]
            .into_iter()
            .any(apart)
    })
}
