//! A [`CurveFollower`] on its way allocates nothing: it runs at the control rate on a small board.
//! In a file of its own: the counting allocator serves the whole test binary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use nav_rs::controller::{ControlInput, Controller};
use nav_rs::costmap::{CostParams, costmap};
use nav_rs::follow::{Base, DiffDriveBase, FollowParams};
use nav_rs::follow_curve::{CurveFollowParams, CurveFollower};
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::planner::{legs_of, round_corners};
use nav_rs::sim::room;

mod common;
use common::{LIMITS, pose};

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to `System` with the caller's own arguments; counting touches no memory
// it hands out.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        // SAFETY: the caller keeps `GlobalAlloc::alloc`'s contract, which is `System`'s.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System` through `alloc` above, with the same layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

#[test]
fn a_tick_of_a_curve_allocates_nothing() {
    let cost = CostParams {
        footprint: REFERENCE_BOX,
        ..CostParams::default()
    };
    let map = costmap(&room(6.0, 0.05, &[(-1.0, -1.7, 1.0, -1.6)]), &cost);
    let mut at = pose(-1.5, -1.0, 0.0);
    let path = [(-1.5, -1.0), (0.0, -1.0), (0.5, 1.0)];
    let legs = legs_of(&path, 0.0, f64::NAN);
    let legs = round_corners(&legs, &map, None, &REFERENCE_BOX);
    let base = DiffDriveBase { limits: LIMITS };
    let mut follower = CurveFollower::new(FollowParams::default(), CurveFollowParams::default());
    let mut ticks = 0;
    while !follower.done() {
        let input = ControlInput {
            pose: at,
            path: &path,
            legs: &legs,
            goal_yaw: f64::NAN,
            crop: Some(&map),
            movers: &[],
            dt: 0.05,
            footprint: REFERENCE_BOX,
        };
        let before = ALLOCATIONS.load(Relaxed);
        let cmd = follower.step(&base, &input).cmd;
        assert_eq!(ALLOCATIONS.load(Relaxed), before, "tick {ticks}");
        at = base.step(at, cmd, 0.05);
        ticks += 1;
        assert!(ticks < 2000, "{at:?}");
    }
    assert!(ticks > 200, "{ticks}");
}
