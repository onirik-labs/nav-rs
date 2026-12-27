//! A [`CurveAStar`] that has planned once on maps of a size allocates nothing but the way it
//! returns, from a start that is clear. In a file of its own: the counting allocator serves the
//! whole test binary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use nav_rs::costmap::{CostParams, UnknownPolicy, costmap};
use nav_rs::footprint::{Points, REFERENCE_BOX};
use nav_rs::planner::{CurveAStar, CurveFloor, CurveGoal, CurveParams};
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
fn a_warm_planner_allocates_only_the_way() {
    let cost = CostParams {
        footprint: REFERENCE_BOX,
        unknown_policy: UnknownPolicy::Forbid,
        ..CostParams::default()
    };
    let maps = [
        costmap(&room(8.0, 0.05, &[(0.6, -1.5, 3.0, 0.8)]), &cost),
        costmap(&room(8.0, 0.05, &[(-0.6, 1.5, 3.0, 2.8)]), &cost),
    ];
    let points = maps
        .each_ref()
        .map(|map| Points::new(map, (0..200).map(|k| (0.6 + 0.01 * f64::from(k), 0.8))));
    let mut planner = CurveAStar::new(CurveParams {
        footprint: REFERENCE_BOX,
        limits: LIMITS,
        ..CurveParams::default()
    });
    let start = pose(0.0, 0.0, 100.0);
    // A place reached, one onto a heading, and one in the block: the last looks at all it may.
    let goals = [
        CurveGoal::place((2.0, 1.3), 0.1),
        CurveGoal::pose(pose(-2.0, -1.6, 0.0), 0.1),
        CurveGoal::place((1.8, 0.0), 0.0),
    ];
    let mut run = || -> usize {
        let before = ALLOCATIONS.load(Relaxed);
        for (map, points) in maps.iter().zip(&points) {
            let mut floor = CurveFloor::new(map);
            (floor.points, floor.back) = (Some(points), Some(map));
            for goal in &goals {
                let end = planner.plan(&floor, start, goal);
                assert!(end.is_ok() || end.is_err_and(|u| u.nearest.is_some()));
            }
        }
        ALLOCATIONS.load(Relaxed) - before
    };
    let cold = run();
    assert!(cold > 6, "{cold}");
    assert_eq!(run(), 6, "one way a plan");
}
