//! A [`SpinAStar`] that has planned once on maps of a size allocates nothing but the path it
//! returns. In a file of its own: the counting allocator serves the whole test binary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use nav_rs::costmap::{CostParams, costmap};
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::planner::{PlanOpts, SpinAStar};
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
fn a_warm_planner_allocates_only_the_path() {
    let cost = CostParams {
        footprint: REFERENCE_BOX,
        ..CostParams::default()
    };
    let maps = [
        costmap(&room(8.0, 0.05, &[(0.6, -1.5, 3.0, 0.8)]), &cost),
        costmap(&room(8.0, 0.05, &[(-0.6, 1.5, 3.0, 2.8)]), &cost),
    ];
    let opts = PlanOpts {
        footprint: REFERENCE_BOX,
        ..PlanOpts::default()
    };
    let mut planner = SpinAStar::new(opts, LIMITS);
    let start = pose(0.0, 0.0, 100.0);
    // A goal reached, one onto a heading, and one in the block: the last looks at every state.
    let goals = [
        pose(2.0, 1.3, f64::NAN),
        pose(-2.0, -1.6, 0.0),
        pose(1.8, 0.0, 0.0),
    ];
    let mut run = || -> usize {
        let before = ALLOCATIONS.load(Relaxed);
        for map in &maps {
            for goal in goals {
                let end = planner.plan_or_nearest(map, start, goal);
                assert!(end.is_ok() || end.is_err_and(|u| u.nearest.is_some()));
            }
        }
        ALLOCATIONS.load(Relaxed) - before
    };
    let cold = run();
    assert!(cold > 6, "{cold}");
    assert_eq!(run(), 6, "one path a plan");
}
