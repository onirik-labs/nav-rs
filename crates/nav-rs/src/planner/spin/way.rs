//! How far it still is to a goal nothing can reach: the way for a disc, over floor seen or not.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::Grid;
use crate::costmap::LETHAL;

use super::cells::entry;

/// Metres to the goal from every cell, for the centre of a disc that only occupied cells stop.
/// Keeps its allocations.
#[derive(Clone, Debug, Default)]
pub(super) struct Way {
    /// Infinite where no way leads to the goal.
    left_m: Vec<f32>,
    /// Whether the disc fits, by cell.
    fits: Vec<bool>,
    open: BinaryHeap<Reverse<u64>>,
}

impl Way {
    /// To the cell of `goal` over `cost`, for a disc of `radius_m`. Where the disc does not fit at
    /// the goal the way starts beside it, on this side of what stands there or on the other, no
    /// more than a radius farther than the nearest place it does fit at: a goal beside a wall is
    /// not left along it, to a hole the disc is too wide for.
    pub fn flood(&mut self, cost: &Grid<u8>, goal: (f64, f64), radius_m: f64) {
        let (w, h) = (cost.width as isize, cost.height as isize);
        self.left_m.clear();
        self.left_m.resize(cost.data.len(), f32::INFINITY);
        self.open.clear();
        let Some((gx, gy)) = cost.cell_of(goal.0, goal.1) else {
            return;
        };
        self.fits.clear();
        self.fits.resize(cost.data.len(), true);
        let on = |x: isize, y: isize| {
            ((0..w).contains(&x) && (0..h).contains(&y)).then_some((y * w + x) as usize)
        };
        let lethal = |x, y| on(x, y).is_none_or(|i| cost.data[i] == LETHAL);
        let n = (radius_m / cost.res).floor() as isize;
        let r2 = (radius_m / cost.res).powi(2);
        for (i, _) in cost.data.iter().enumerate().filter(|(_, c)| **c == LETHAL) {
            let (x, y) = (i as isize % w, i as isize / w);
            self.fits[i] = false;
            // One with others all round it takes no cell that they do not.
            if [(1, 0), (-1, 0), (0, 1), (0, -1)]
                .iter()
                .all(|(dx, dy)| lethal(x + dx, y + dy))
            {
                continue;
            }
            for dy in -n..=n {
                for dx in -n..=n {
                    if (dx * dx + dy * dy) as f64 <= r2
                        && let Some(j) = on(x + dx, y + dy)
                    {
                        self.fits[j] = false;
                    }
                }
            }
        }
        let to = gy * cost.width + gx;
        self.left_m[to] = 0.0;
        let mut beside_m = f32::INFINITY;
        self.open.push(entry(0.0, to as u32));
        while let Some(Reverse(key)) = self.open.pop() {
            let (i, d) = (key as u32 as usize, f32::from_bits((key >> 32) as u32));
            if d > self.left_m[i] {
                continue;
            }
            if self.fits[i] {
                beside_m = beside_m.min(d + radius_m as f32);
            }
            let (x, y) = (i as isize % w, i as isize / w);
            for (dx, dy) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))) {
                let Some(j) = on(x + dx, y + dy) else {
                    continue;
                };
                let to = d + (cost.res * ((dx * dx + dy * dy) as f64).sqrt()) as f32;
                // Off a goal it does not fit at, and never again where it does not.
                if !self.fits[j] && (self.fits[i] || cost.data[j] == LETHAL || to > beside_m) {
                    continue;
                }
                // Nothing passes between two occupied cells that touch at a corner.
                if dx != 0 && dy != 0 && lethal(x + dx, y) && lethal(x, y + dy) {
                    continue;
                }
                if to < self.left_m[j] {
                    self.left_m[j] = to;
                    self.open.push(entry(to, j as u32));
                }
            }
        }
    }

    /// From cell `i`, `None` where no way leads to the goal.
    pub fn from(&self, i: usize) -> Option<f64> {
        let d = self.left_m[i];
        d.is_finite().then_some(f64::from(d))
    }
}
