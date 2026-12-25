//! The floor a base may drive on, from a range sensor and one that sees the floor itself.

use super::{FREE_CELL, OCCUPIED_CELL, cell, is_free};
use crate::Grid;
use crate::cells::{GRID_UNKNOWN, is_occupied};

/// What a sensor that sees the floor (a depth camera, say) has made of a cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Sight {
    /// No measurement fell on it.
    #[default]
    Never,
    /// Measured, and neither floor nor obstacle by now.
    Unsure,
    Floor,
    Obstacle,
}

/// All that is known of one cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloorCell {
    /// By the range sensor, in log-odds ([`crate::cells`]).
    pub range: i8,
    pub sight: Sight,
    /// The base has stood on it.
    pub driven: bool,
}

impl Default for FloorCell {
    fn default() -> Self {
        Self {
            range: GRID_UNKNOWN,
            sight: Sight::Never,
            driven: false,
        }
    }
}

/// `data` on a grid of `g`'s shape and placement.
pub(super) fn like<T, U>(g: &Grid<T>, data: Vec<U>) -> Grid<U> {
    Grid {
        origin_x: g.origin_x,
        origin_y: g.origin_y,
        res: g.res,
        width: g.width,
        height: g.height,
        data,
    }
}

/// What exploration works on: two grids of one shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Known {
    floor: Grid<i8>,
    unseen: Grid<bool>,
}

impl Known {
    /// Drivable floor is what the floor sensor has seen, or the base has driven over, and where
    /// the range sensor shows nothing. A range sensor alone cannot vouch for it: it looks over
    /// what is lower than itself.
    ///
    /// A blank is floor too when it is at most `gap_m` wide between floor on both sides, along x
    /// or y, and no sensor has shown a thing in it: a floor sensor leaves such specks out, and
    /// one of them keeps a base from turning. `gap_m` is the widest thing the floor sensor could
    /// miss that the base may roll over. Floor beside unknown is left out, a cell wide: the edge
    /// of what was seen is no surer than the pose it was seen from. Beside a cell the floor sensor
    /// has seen and is not sure of ([`Sight::Unsure`]) it stays: that is no edge of what was seen, and
    /// the cell itself is unknown.
    pub fn new(map: &Grid<FloorCell>, gap_m: f64) -> Self {
        let class = |e: &FloorCell| match e.sight {
            _ if is_occupied(e.range) => OCCUPIED_CELL,
            Sight::Obstacle => OCCUPIED_CELL,
            Sight::Floor => FREE_CELL,
            Sight::Never if e.driven => FREE_CELL,
            _ => GRID_UNKNOWN,
        };
        let sure = like(map, map.data.iter().map(class).collect());
        let blank = |x: i64, y: i64| {
            cell(&sure, x, y) == Some(GRID_UNKNOWN)
                && map.at(x as usize, y as usize).sight == Sight::Never
        };
        // Cells from `(x, y)` to floor on one side over blanks only.
        let most = (gap_m / map.res + 1e-6) as i64;
        let to_floor = |x: i64, y: i64, dx: i64, dy: i64| {
            (1..=most)
                .find(|k| !blank(x + k * dx, y + k * dy))
                .filter(|k| cell(&sure, x + k * dx, y + k * dy).is_some_and(is_free))
        };
        let filled = |x: i64, y: i64| {
            [(1, 0), (0, 1)].iter().any(|&(dx, dy)| {
                let sides = (to_floor(x, y, dx, dy), to_floor(x, y, -dx, -dy));
                matches!(sides, (Some(a), Some(b)) if a + b - 1 <= most)
            })
        };
        let at = |i: usize| ((i % map.width) as i64, (i / map.width) as i64);
        let whole = like(
            map,
            (0..map.data.len())
                .map(|i| match at(i) {
                    (x, y) if blank(x, y) && filled(x, y) => FREE_CELL,
                    _ => sure.data[i],
                })
                .collect(),
        );
        let edge = |x: i64, y: i64| {
            (-1..=1).any(|dy| {
                (-1..=1).any(|dx| {
                    let (x, y) = (x + dx, y + dy);
                    let unsure = || map.at(x as usize, y as usize).sight == Sight::Unsure;
                    cell(&whole, x, y).is_none_or(|c| c == GRID_UNKNOWN && !unsure())
                })
            })
        };
        let floor = (0..map.data.len())
            .map(|i| match at(i) {
                (x, y) if is_free(whole.data[i]) && edge(x, y) => GRID_UNKNOWN,
                _ => whole.data[i],
            })
            .collect();
        let unseen = map
            .data
            .iter()
            .zip(&whole.data)
            .map(|(e, &c)| is_free(e.range) && c == GRID_UNKNOWN)
            .collect();
        Self {
            floor: like(map, floor),
            unseen: like(map, unseen),
        }
    }

    /// For a base whose one sensor sees the floor itself: its grid is the floor, and all that is
    /// unknown in it is to be looked at.
    pub fn of_floor(floor: Grid<i8>) -> Self {
        let unseen = floor.data.iter().map(|&c| c == GRID_UNKNOWN).collect();
        let unseen = like(&floor, unseen);
        Self { floor, unseen }
    }

    /// Without the floor that no disc of `r_m` on seen floor covers: it counts as occupied. A range
    /// sensor sees floor through gaps too narrow for the base, the slits between the pallets of a
    /// rack, and nobody can explore what lies in them. `r_m` is at most half the base's width.
    /// Floor seen so far only as a narrow strip goes too: call it on the whole of what is known,
    /// with every new map.
    pub fn without_gaps(mut self, r_m: f64) -> Self {
        let g = &self.floor;
        let (w, h) = (g.width as i64, g.height as i64);
        let n = ((r_m / g.res) as i64).clamp(0, w.max(h));
        let disc: Vec<(i64, i64)> = (-n..=n)
            .flat_map(|dy| (-n..=n).map(move |dx| (dx, dy)))
            .filter(|(dx, dy)| dx * dx + dy * dy <= n * n)
            .collect();
        // Past the map's window nothing is in the way.
        let near = |i: usize| {
            let (x, y) = (i as i64 % w, i as i64 / w);
            disc.iter()
                .map(move |(dx, dy)| (x + dx, y + dy))
                .filter(move |(x, y)| (0..w).contains(x) && (0..h).contains(y))
                .map(move |(x, y)| (y * w + x) as usize)
        };
        // An opening: where the disc's middle fits, then what it covers from there.
        let free: Vec<bool> = g.data.iter().map(|&c| is_free(c)).collect();
        let fits: Vec<bool> = (0..free.len())
            .map(|i| free[i] && near(i).all(|j| free[j]))
            .collect();
        let gaps: Vec<usize> = (0..free.len())
            .filter(|&i| free[i] && !fits[i] && !near(i).any(|j| fits[j]))
            .collect();
        for i in gaps {
            self.floor.data[i] = OCCUPIED_CELL;
        }
        self
    }

    /// From two grids of the caller's own, [`Self::floor`] and [`Self::unseen`]. Refuses two that
    /// do not lie cell on cell, or that lack cells.
    pub fn from_grids(floor: Grid<i8>, unseen: Grid<bool>) -> Result<Self, String> {
        let shape = like(&floor, Vec::<bool>::new());
        if shape != like(&unseen, Vec::new()) {
            return Err("floor and unseen must have one size, resolution and origin".into());
        }
        let cells = floor.width * floor.height;
        for (name, n) in [("floor", floor.data.len()), ("unseen", unseen.data.len())] {
            if n != cells {
                return Err(format!("{name} has {n} cells, its size says {cells}"));
            }
        }
        Ok(Self { floor, unseen })
    }

    /// Where the base may drive: free, occupied or [`GRID_UNKNOWN`]. That is its centre; for its
    /// outline see [`Explorer`](super::Explorer).
    pub fn floor(&self) -> &Grid<i8> {
        &self.floor
    }

    /// Open by the range sensor and not yet seen as floor: what there is to look at.
    pub fn unseen(&self) -> &Grid<bool> {
        &self.unseen
    }

    /// Known cells of the floor grid, square metres.
    pub(super) fn area_m2(&self) -> f64 {
        let known = self.floor.data.iter().filter(|&&c| c != GRID_UNKNOWN);
        known.count() as f64 * self.floor.res * self.floor.res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLOOR: FloorCell = FloorCell {
        range: FREE_CELL,
        sight: Sight::Floor,
        driven: false,
    };

    /// 1 x 1 m of seen floor at 0.05 m with `cells` of it as `e`.
    fn with(cells: &[(usize, usize)], e: FloorCell) -> Grid<FloorCell> {
        let mut g = Grid::new(0.0, 0.0, 0.05, 20, 20, FLOOR);
        for &(x, y) in cells {
            g.data[y * 20 + x] = e;
        }
        g
    }

    fn blank() -> FloorCell {
        FloorCell {
            range: FREE_CELL,
            ..FloorCell::default()
        }
    }

    fn square(n: usize) -> Vec<(usize, usize)> {
        (0..n * n).map(|i| (8 + i % n, 8 + i / n)).collect()
    }

    #[test]
    fn a_small_blank_between_floor_is_floor_and_a_wide_one_is_not() {
        for (cells, floor) in [(1, true), (2, true), (3, false)] {
            let k = Known::new(&with(&square(cells), blank()), 0.10);
            assert_eq!(is_free(k.floor.at(8, 8)), floor, "{cells} cells wide");
            assert_eq!(k.unseen.at(8, 8), !floor, "{cells} cells wide");
        }
        let k = Known::new(&with(&square(1), blank()), 0.0);
        assert_eq!(k.floor.at(8, 8), GRID_UNKNOWN, "no gap allowed");
    }

    #[test]
    fn a_blank_in_which_a_sensor_has_shown_a_thing_is_never_floor() {
        for sight in [Sight::Unsure, Sight::Obstacle] {
            let k = Known::new(&with(&[(8, 8)], FloorCell { sight, ..blank() }), 0.10);
            assert!(!is_free(k.floor.at(8, 8)), "{sight:?}");
        }
        let hit = FloorCell {
            range: OCCUPIED_CELL,
            ..FLOOR
        };
        let k = Known::new(&with(&[(8, 8)], hit), 0.10);
        assert!(is_occupied(k.floor.at(8, 8)), "a wall over seen floor");
        // Nor the blank beside it: there is no floor on that side.
        let mut g = with(&[(8, 8)], hit);
        g.data[8 * 20 + 9] = blank();
        g.data[7 * 20 + 9] = hit;
        assert_eq!(Known::new(&g, 0.10).floor.at(9, 8), GRID_UNKNOWN);
    }

    /// What the sensor is not sure of is no edge of what it has seen: only the cell itself is out.
    #[test]
    fn floor_beside_an_unsure_cell_stays_floor() {
        for (sight, beside) in [(Sight::Unsure, true), (Sight::Never, false)] {
            let k = Known::new(&with(&square(5), FloorCell { sight, ..blank() }), 0.10);
            assert_eq!(
                k.floor.at(7, 10),
                if beside { FREE_CELL } else { GRID_UNKNOWN }
            );
            assert_eq!(k.floor.at(10, 10), GRID_UNKNOWN, "{sight:?}");
        }
    }

    /// Through the slits between the pallets of a rack a range sensor sees floor. That is none to
    /// explore; what lies behind a door is.
    #[test]
    fn floor_in_a_gap_the_base_does_not_fit_is_none() {
        let mut g = Grid::new(0.0, 0.0, 0.05, 100, 100, GRID_UNKNOWN);
        let mut fill = |x: std::ops::Range<usize>, y: std::ops::Range<usize>, c: i8| {
            y.for_each(|iy| g.data[iy * 100..][x.clone()].fill(c));
        };
        fill(5..95, 5..50, FREE_CELL);
        fill(5..95, 50..52, OCCUPIED_CELL);
        fill(30..32, 50..80, FREE_CELL); // A slit, 0.1 m wide,
        fill(60..80, 50..80, FREE_CELL); // and a door, 1 m wide.
        let known = Known::of_floor(g.clone());
        let wide = known.clone().without_gaps(0.327);
        assert!(is_free(wide.floor.at(31, 30)), "the aisle");
        assert!((52..80).all(|y| (30..32).all(|x| is_occupied(wide.floor.at(x, y)))));
        assert!((52..78).all(|y| is_free(wide.floor.at(70, y))));
        assert_eq!(wide.unseen, known.unseen);
        // The edge in the slit is no frontier any more, that behind the door is.
        let from = crate::Pose2 {
            x_m: 2.5,
            y_m: 1.5,
            theta_rad: 0.0,
        };
        let edge = |k: &Known, x: std::ops::Range<f64>| {
            crate::explore::frontiers(&k.floor, from, 0.05, 8)
                .iter()
                .any(|f| f.y > 2.6 && x.contains(&f.x))
        };
        assert!(edge(&known, 1.4..1.7) && !edge(&wide, 1.4..1.7));
        assert!(edge(&known, 2.9..4.1) && edge(&wide, 2.9..4.1));
        for r_m in [0.0, -1.0, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(known.clone().without_gaps(r_m), known, "{r_m}");
        }
        assert!(
            !known
                .without_gaps(f64::INFINITY)
                .floor
                .data
                .contains(&FREE_CELL)
        );
    }

    #[test]
    fn two_grids_that_do_not_lie_cell_on_cell_are_refused() {
        let floor = Grid::new(0.0, 0.0, 0.05, 20, 20, FREE_CELL);
        let unseen = like(&floor, vec![true; 400]);
        let known = Known::from_grids(floor.clone(), unseen.clone()).unwrap();
        assert_eq!((known.floor(), known.unseen()), (&floor, &unseen));
        for bad in [
            Grid::new(0.0, 0.0, 0.05, 40, 10, true),
            Grid::new(0.0, 0.0, 0.1, 20, 20, true),
            Grid::new(1.0, 0.0, 0.05, 20, 20, true),
            like(&floor, vec![true; 399]),
        ] {
            assert!(Known::from_grids(floor.clone(), bad).is_err());
        }
    }

    #[test]
    fn driven_floor_is_floor_unless_a_sensor_disagrees() {
        let block = |e: FloorCell| Known::new(&with(&square(5), e), 0.10).floor.at(10, 10);
        let driven = FloorCell {
            driven: true,
            ..blank()
        };
        assert_eq!(block(blank()), GRID_UNKNOWN);
        assert!(is_free(block(driven)));
        for sight in [Sight::Unsure, Sight::Obstacle] {
            assert!(!is_free(block(FloorCell { sight, ..driven })), "{sight:?}");
        }
    }

    #[test]
    fn the_range_sensor_alone_makes_no_floor_and_the_edge_is_left_out() {
        let k = Known::new(&with(&square(5), blank()), 0.10);
        assert_eq!(k.floor.at(10, 10), GRID_UNKNOWN);
        assert!(k.unseen.at(10, 10));
        assert_eq!(k.floor.at(7, 10), GRID_UNKNOWN, "beside the unknown");
        assert!(!k.unseen.at(7, 10), "but seen");
        assert!(is_free(k.floor.at(6, 10)));
        assert_eq!(k.floor.at(0, 10), GRID_UNKNOWN, "beside the border");
    }
}
