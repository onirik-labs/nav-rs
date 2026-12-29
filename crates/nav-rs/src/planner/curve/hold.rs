//! [`CurveHold`]: keeps to one of the places nearest to a goal that no way leads to.

use crate::Grid;

use super::field::{Field, NO_WAY};
use super::{CurveAStar, CurveNearest};

/// The place nearest to a goal that no way leads to, and the map as the search had it that found it.
///
/// Which gap the base would get through first, were it a little narrower, is a matter of a cell or two:
/// one return of a sensor opens a gap to the disc that the way left is measured with, or shuts it, and
/// the nearest place is another one. So a place that was chosen stays until something is known that was
/// not known then: see [`CurveHold::yields_to`].
#[derive(Clone, Debug)]
pub struct CurveHold {
    place: CurveNearest,
    /// The way left from every cell, m, infinite where none leads on.
    left: Grid<f32>,
    /// Which of the discs may not stand there, by the same cells.
    kind: Vec<u8>,
    /// The way left from the place, where the disc that it is for may stand, and which one that is.
    way: Vec<(f64, f64)>,
    disc: usize,
    /// Where the search began.
    from: (f64, f64),
    /// The map on which that way, or the one from the base to the place, was first found shut.
    shut_on: Option<u64>,
}

impl CurveHold {
    /// `place` is what the last search of `search` has come back with.
    pub fn new(search: &CurveAStar, place: CurveNearest) -> Self {
        let (map, field, disc) = search.site.measure();
        let none = f32::INFINITY;
        let mut left = Grid::new(
            map.origin_x,
            map.origin_y,
            map.res,
            map.width,
            map.height,
            none,
        );
        if disc.is_some() {
            left.data.clear();
            left.data.extend(field.lefts());
        }
        let mut hold = Self {
            left,
            kind: field.kinds().to_vec(),
            way: Vec::new(),
            disc: disc.unwrap_or(NO_WAY),
            from: search.from(),
            shut_on: None,
            place,
        };
        if let Some((i, _)) = hold.nearest_wide((hold.place.at.x_m, hold.place.at.y_m), hold.disc)
            && disc.is_some()
        {
            let places = field.way(i);
            let places = places.map(|i| map.center(i % map.width, i / map.width));
            hold.way = places.filter(|p| hold.stands(*p, hold.disc)).collect();
        }
        hold
    }

    pub fn place(&self) -> &CurveNearest {
        &self.place
    }

    /// Whether the last map had the way from it, or that to it, shut. The next one says whether it stays: until then
    /// it is no end.
    pub fn is_in_doubt(&self) -> bool {
        self.shut_on.is_some()
    }

    /// Whether `new`, of a newer search for the same goal, is to take the place of this one. Not for a
    /// gap that is wider or narrower by about a cell, but
    ///
    /// - where not even the next narrower disc gets along the way left from this place any more, or the
    ///   base can no longer get to it from where the new search began, on two maps one after the other:
    ///   who walks by shuts it for one;
    /// - where the way left from the new one leads along where no such disc got through then: a gap has
    ///   opened;
    /// - where the new one is nearer by the way left as it was then: what kept the base from it is gone.
    ///
    /// `map` tells one map from another.
    pub fn yields_to(&mut self, new: &Self, map: u64) -> bool {
        let at = |hold: &Self| (hold.place.at.x_m, hold.place.at.y_m);
        let is_shut = self.way.iter().any(|p| !new.stands(*p, self.disc + 1));
        if is_shut || !new.leads_to(at(self)) {
            if *self.shut_on.get_or_insert(map) != map {
                return true;
            }
        } else {
            self.shut_on = None;
        }
        let has_opened = new.way.iter().any(|p| !self.stands(*p, new.disc + 1));
        let by = if has_opened || self.left_m(at(new)).is_none() {
            new
        } else {
            &*self
        };
        // Off by a cell at each end.
        let least_m = 2.0 * self.left.res;
        match (by.left_m(at(new)), by.left_m(at(self))) {
            (Some(new_m), Some(old_m)) => new_m + least_m < old_m,
            (new_m, _) => new_m.is_some(),
        }
    }

    /// The way left from a place, m.
    fn left_m(&self, at: (f64, f64)) -> Option<f64> {
        let (i, steps) = self.nearest_wide(at, self.disc)?;
        let left_m = f64::from(self.left.data[i]) + steps as f64 * self.left.res;
        left_m.is_finite().then_some(left_m)
    }

    /// Whether the base may get from where the search began to `to`. The widest disc is a cell narrower than it:
    /// where that does not get through, no base does. Yes too where there is no room for it at one end:
    /// then it says nothing.
    fn leads_to(&self, to: (f64, f64)) -> bool {
        let ends = (self.nearest_wide(self.from, 0), self.nearest_wide(to, 0));
        let (Some((from, _)), Some((to, _))) = ends else {
            return true;
        };
        self.flood(from, |i| self.is_wide(i, 0), |i| i == to)
            .is_some()
    }

    /// The nearest cell where the disc may stand, and how many steps off it is. The cells before that are too
    /// narrow for it, and the way left from them may lead on through a gap that is shut to it.
    fn nearest_wide(&self, (x, y): (f64, f64), disc: usize) -> Option<(usize, usize)> {
        let (x, y) = self.left.cell_of(x, y)?;
        let first = y * self.left.width + x;
        self.flood(
            first,
            |i| self.is_wide(i, NO_WAY),
            |i| self.is_wide(i, disc),
        )
    }

    /// The first cell that will do, of those that cells which may be passed lead to from `first`, and how many
    /// steps off it is.
    fn flood(
        &self,
        first: usize,
        may_pass: impl Fn(usize) -> bool,
        will_do: impl Fn(usize) -> bool,
    ) -> Option<(usize, usize)> {
        let (w, h) = (self.left.width, self.left.height);
        let mut is_seen = vec![false; w * h];
        is_seen[first] = true;
        let mut list = vec![(first, 0)];
        let mut k = 0;
        while let Some(&(i, steps)) = list.get(k) {
            k += 1;
            if will_do(i) {
                return Some((i, steps));
            }
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let (x, y) = (
                    (i % w).wrapping_add_signed(dx),
                    (i / w).wrapping_add_signed(dy),
                );
                let j = y.wrapping_mul(w).wrapping_add(x);
                if x < w && y < h && may_pass(j) && !std::mem::replace(&mut is_seen[j], true) {
                    list.push((j, steps + 1));
                }
            }
        }
        None
    }

    fn is_wide(&self, i: usize, disc: usize) -> bool {
        Field::stands(self.kind[i], disc)
    }

    fn stands(&self, (x, y): (f64, f64), disc: usize) -> bool {
        let cell = self.left.cell_of(x, y);
        cell.is_some_and(|(x, y)| self.is_wide(y * self.left.width + x, disc))
    }
}
