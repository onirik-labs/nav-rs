//! `guard.gif`: a policy of the caller's own drives straight at a wall; the guard sweeps each
//! command ahead and stops the base short of it.

use nav_rs::costmap::costmap;
use nav_rs::follow::{Base, DiffDriveBase, DiffTwist};
use nav_rs::footprint::{REFERENCE_BOX, REFERENCE_BOX_M};
use nav_rs::guard::Verdict;
use nav_rs::sim::{Sim, SimParams, room};
use nav_rs::wrap;

use super::Asset;
use crate::canvas::{Canvas, View};
use crate::encode::Gif;
use crate::layers::{self, pose, xy};
use crate::palette::{FLOOR, GHOST, TRAIL};

const VIEW: View = View::new(-2.8, -1.2, 2.4, 1.2);
/// The wall's face the base drives at.
const WALL_FACE_X: f64 = -0.1;
const TICKS: u64 = 140;
const STRIDE: u64 = 2;
const DELAY: u16 = 6;
const HOLD: u16 = 200;

/// Head for the goal: turn towards it, and drive only when roughly facing it.
fn policy(q: nav_rs::Pose2, goal: (f64, f64)) -> DiffTwist {
    let bearing = (goal.1 - q.y_m).atan2(goal.0 - q.x_m);
    let err = wrap(bearing - q.theta_rad);
    let w = (2.0 * err).clamp(-0.8, 0.8);
    let v = if err.abs() < 0.6 {
        0.3 * err.cos().max(0.0)
    } else {
        0.0
    };
    DiffTwist { v, w }
}

pub fn render() -> Asset {
    let world = room(6.0, 0.05, &[(-0.1, -3.0, 0.1, 1.5)]);
    let params = SimParams {
        footprint: REFERENCE_BOX,
        ..SimParams::default()
    };
    let mut sim = Sim::new(world.clone(), pose(-2.0, 0.0, 0.0), params).expect("params");
    let goal = pose(2.0, 0.0, 0.0);
    let guard = sim.params().guard;
    let base = DiffDriveBase {
        limits: sim.params().limits,
    };

    let mut bg = Canvas::new(VIEW, 6, FLOOR);
    layers::cost(&mut bg, &costmap(&world, &sim.params().cost));
    let mut gif = Gif::new(bg.width, bg.height);
    let mut trail = vec![xy(sim.pose())];
    let (mut stops, mut contacts, mut first_stop) = (0usize, 0usize, None);
    for n in 0..TICKS {
        let before = sim.pose();
        let asked = policy(before, (goal.x_m, goal.y_m));
        let t = sim.step_with(asked);
        if matches!(t.verdict, Verdict::Stopped(_)) {
            stops += 1;
            first_stop.get_or_insert(n);
        }
        contacts += usize::from(t.contact);
        if n.is_multiple_of(STRIDE) {
            let mut c = bg.clone();
            // What the policy wants.
            c.line(xy(before), xy(goal), 1, TRAIL);
            layers::trail(&mut c, &trail);
            // What the guard swept: the asked twist held from the tick's pose.
            let samples = ((base.stop_time(t.asked) + guard.extra_horizon_s) / guard.sample_s)
                .ceil() as usize;
            let mut q = before;
            for k in 1..=samples {
                q = base.step(q, t.asked, guard.sample_s);
                if k % 2 == 0 {
                    layers::outline(&mut c, q, 1, GHOST);
                }
            }
            layers::goal(&mut c, goal);
            layers::outline(&mut c, before, 2, layers::verdict_colour(t.verdict));
            gif.push(&c.px, DELAY);
        }
        trail.push(xy(t.pose));
    }
    // The last frame, held, is the stopped base still asked to drive into the wall.
    let end = sim.pose();

    let first_stop = first_stop.expect("guard: the guard never stopped the base");
    assert_eq!(contacts, 0, "guard: the base touched the wall");
    assert!(
        end.x_m + REFERENCE_BOX_M[1] < WALL_FACE_X,
        "guard: the bare nose is past the wall's face at {end:?}"
    );
    let (bytes, frames) = gif.finish(HOLD);
    Asset {
        file: "guard.gif",
        bytes,
        width: bg.width,
        height: bg.height,
        frames,
        note: format!(
            "first stop on tick {first_stop}, {stops} stops, {contacts} contacts, base ends at x = {:.3}",
            end.x_m
        ),
    }
}
