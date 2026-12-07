//! `hero.gif`: MPPI crossing a cluttered room, its rollouts drawn on every frame.

use nav_rs::costmap::costmap;
use nav_rs::sim::{Rect, Sim, room};
use nav_rs::state::NavState;

use super::{Asset, draw_run, mppi, params};
use crate::canvas::{Canvas, View};
use crate::encode::Gif;
use crate::layers::{self, pose, xy};
use crate::palette::FLOOR;

const WALLS: [Rect; 5] = [
    (-2.0, -1.0, -1.6, 1.2),
    (-0.5, -3.0, -0.1, -0.8),
    (-0.3, 0.6, 0.9, 1.0),
    (1.2, -1.6, 1.6, 0.2),
    (2.2, 0.9, 2.6, 2.6),
];
const VIEW: View = View::new(-4.0, -1.8, 4.0, 3.0);
const STRIDE: u64 = 4;
const DELAY: u16 = 6;
const HOLD: u16 = 150;
const MAX_TICKS: u64 = 3000;

pub fn render() -> Asset {
    let world = room(8.0, 0.05, &WALLS);
    let mut sim = Sim::new(world.clone(), pose(-3.2, 0.0, 0.0), params(mppi())).expect("params");
    sim.set_goal(pose(3.2, 0.0, 0.0)).expect("the goal plans");
    let plan_m = nav_rs::planner::path_length(sim.path());

    let mut bg = Canvas::new(VIEW, 5, FLOOR);
    layers::cost(&mut bg, &costmap(&world, &sim.params().cost));
    let mut gif = Gif::new(bg.width, bg.height);
    let mut trail = vec![xy(sim.pose())];
    let (mut ticks, mut stops, mut contacts) = (0u64, 0usize, 0usize);
    let mut verdict = nav_rs::guard::Verdict::Admit;
    let (mut y_min, mut y_max) = (f64::INFINITY, f64::NEG_INFINITY);
    while sim.state().is_active() {
        assert!(ticks < MAX_TICKS, "hero: still running after {ticks} ticks");
        let before = sim.pose();
        let t = sim.step();
        verdict = t.verdict;
        stops += usize::from(matches!(t.verdict, nav_rs::guard::Verdict::Stopped(_)));
        contacts += usize::from(t.contact);
        y_min = y_min.min(t.pose.y_m);
        y_max = y_max.max(t.pose.y_m);
        assert!(
            VIEW.holds(t.pose.x_m, t.pose.y_m, 0.5),
            "hero: the base left the view at {:?}",
            t.pose
        );
        if ticks.is_multiple_of(STRIDE) {
            let mut c = bg.clone();
            draw_run(
                &mut c,
                &sim,
                before,
                &trail,
                t.verdict,
                t.control.evaluated > 0,
            );
            gif.push(&c.px, DELAY);
        }
        trail.push(xy(t.pose));
        ticks += 1;
    }
    let mut c = bg.clone();
    draw_run(&mut c, &sim, sim.pose(), &trail, verdict, false);
    gif.push(&c.px, DELAY);

    assert_eq!(
        sim.state(),
        NavState::Succeeded,
        "hero: the goal was not reached"
    );
    assert_eq!(contacts, 0, "hero: the base touched a wall");
    assert_eq!(stops, 0, "hero: the guard stopped the base");
    let (bytes, frames) = gif.finish(HOLD);
    Asset {
        file: "hero.gif",
        bytes,
        width: bg.width,
        height: bg.height,
        frames,
        note: format!(
            "succeeded after {ticks} ticks, plan {plan_m:.2} m, {stops} stops, {contacts} contacts, y from {y_min:.2} to {y_max:.2}"
        ),
    }
}
