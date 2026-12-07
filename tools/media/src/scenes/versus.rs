//! `rpp-vs-mppi.gif`: RPP (top) and MPPI (bottom) on the same goal, stepped in lockstep, while a
//! box lands on the straight path.

use nav_rs::costmap::costmap;
use nav_rs::guard::Verdict;
use nav_rs::sim::{Sim, room};
use nav_rs::state::NavState;
use nav_rs::{Grid, Pose2};

use super::{Asset, draw_run, label, mppi, params, rpp};
use crate::canvas::{Canvas, View};
use crate::encode::Gif;
use crate::layers::{self, pose, xy};
use crate::palette::{FLOOR, GUTTER};

const VIEW: View = View::new(-2.6, -1.4, 2.6, 1.4);
/// The tick the box appears on.
const BOX_AT: u64 = 80;
const STRIDE: u64 = 3;
const DELAY: u16 = 5;
const HOLD: u16 = 150;
const GAP: usize = 8;
const MAX_TICKS: u64 = 2000;

/// One controller's run and what its panel shows.
struct Lane {
    name: &'static str,
    sim: Sim,
    bg: Canvas,
    trail: Vec<(f64, f64)>,
    verdict: Verdict,
    ticks: u64,
    replans: usize,
    stops: usize,
    contacts: usize,
}

impl Lane {
    fn new(name: &'static str, world: &Grid<i8>, sim: Sim) -> Self {
        let mut lane = Self {
            name,
            bg: Canvas::new(VIEW, 5, FLOOR),
            trail: vec![xy(sim.pose())],
            sim,
            verdict: Verdict::Admit,
            ticks: 0,
            replans: 0,
            stops: 0,
            contacts: 0,
        };
        lane.shade(world);
        lane
    }

    fn shade(&mut self, world: &Grid<i8>) {
        layers::cost(&mut self.bg, &costmap(world, &self.sim.params().cost));
    }

    /// One tick when the goal is still worked on: the panel of that tick when `draw`. A lane that
    /// has finished shows where it rests.
    fn step(&mut self, draw: bool) -> Option<Canvas> {
        if !self.sim.state().is_active() {
            return draw.then(|| self.panel(self.sim.pose(), false));
        }
        let before: Pose2 = self.sim.pose();
        let t = self.sim.step();
        self.verdict = t.verdict;
        self.ticks += 1;
        self.replans += usize::from(t.replanned);
        self.stops += usize::from(matches!(t.verdict, Verdict::Stopped(_)));
        self.contacts += usize::from(t.contact);
        let panel = draw.then(|| self.panel(before, t.control.evaluated > 0));
        self.trail.push(xy(t.pose));
        panel
    }

    /// The trail as it stands: up to `at` while a tick is drawn, its pose not yet pushed.
    fn panel(&self, at: Pose2, solved: bool) -> Canvas {
        let mut c = self.bg.clone();
        draw_run(&mut c, &self.sim, at, &self.trail, self.verdict, solved);
        label(&mut c, self.name);
        c
    }
}

pub fn render() -> Asset {
    let open = room(8.0, 0.05, &[]);
    let boxed = room(8.0, 0.05, &[(0.4, -0.3, 0.8, 0.3)]);
    let start = pose(-1.8, 0.0, 0.0);
    let goal = pose(1.8, 0.0, 0.0);
    let mut lanes = [("RPP", rpp()), ("MPPI", mppi())].map(|(name, spec)| {
        let mut sim = Sim::new(open.clone(), start, params(spec)).expect("params");
        sim.set_goal(goal).expect("the goal plans");
        Lane::new(name, &open, sim)
    });
    let (pw, ph) = (lanes[0].bg.width, lanes[0].bg.height);
    let (w, h) = (pw, 2 * ph + GAP);
    let mut gif = Gif::new(w, h);
    let compose = |panels: [Canvas; 2]| {
        let mut c = Canvas::blank(w, h, GUTTER);
        c.paste(&panels[0], 0, 0);
        c.paste(&panels[1], 0, ph + GAP);
        c
    };
    let mut tick = 0u64;
    while lanes.iter().any(|l| l.sim.state().is_active()) {
        assert!(
            tick < MAX_TICKS,
            "rpp-vs-mppi: still running after {tick} ticks"
        );
        if tick == BOX_AT {
            for lane in &mut lanes {
                lane.sim.set_world(boxed.clone());
                lane.shade(&boxed);
            }
        }
        let draw = tick.is_multiple_of(STRIDE);
        let panels = lanes.each_mut().map(|l| l.step(draw));
        if let [Some(a), Some(b)] = panels {
            gif.push(&compose([a, b]).px, DELAY);
        }
        tick += 1;
    }
    let last = lanes.each_ref().map(|l| l.panel(l.sim.pose(), false));
    gif.push(&compose(last).px, DELAY);

    let mut note = Vec::new();
    for l in &lanes {
        assert_eq!(
            l.sim.state(),
            NavState::Succeeded,
            "rpp-vs-mppi: {} did not reach the goal",
            l.name
        );
        assert_eq!(l.contacts, 0, "rpp-vs-mppi: {} touched the box", l.name);
        note.push(format!(
            "{} succeeded after {} ticks, {} replans, {} stops, {} contacts",
            l.name, l.ticks, l.replans, l.stops, l.contacts
        ));
    }
    let (bytes, frames) = gif.finish(HOLD);
    Asset {
        file: "rpp-vs-mppi.gif",
        bytes,
        width: w,
        height: h,
        frames,
        note: note.join("; "),
    }
}
