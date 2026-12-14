//! [`Grid`]: a row-major grid of cells with its placement in the navigation frame.

#![deny(missing_docs)]

/// A row-major grid of `T` with its placement in nav's frame.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Grid<T> {
    /// X of cell `(0, 0)`'s lower-left corner, metres.
    pub origin_x: f64,
    /// Y of cell `(0, 0)`'s lower-left corner, metres.
    pub origin_y: f64,
    /// Metres per cell.
    pub res: f64,
    /// Cells per row.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// The cells, row-major: cell `(ix, iy)` is `data[iy * width + ix]`.
    pub data: Vec<T>,
}

impl<T: Copy> Grid<T> {
    /// A `width` x `height` grid of `fill`, cell `(0, 0)`'s lower-left corner at the origin.
    pub fn new(
        origin_x: f64,
        origin_y: f64,
        res: f64,
        width: usize,
        height: usize,
        fill: T,
    ) -> Self {
        Self {
            origin_x,
            origin_y,
            res,
            width,
            height,
            data: vec![fill; width * height],
        }
    }

    /// The cell containing `(x, y)`, or `None` off the grid.
    pub fn cell_of(&self, x: f64, y: f64) -> Option<(usize, usize)> {
        let fx = ((x - self.origin_x) / self.res).floor();
        let fy = ((y - self.origin_y) / self.res).floor();
        (fx >= 0.0 && fy >= 0.0 && (fx as usize) < self.width && (fy as usize) < self.height)
            .then_some((fx as usize, fy as usize))
    }

    /// The centre of cell `(ix, iy)`, metres.
    pub fn center(&self, ix: usize, iy: usize) -> (f64, f64) {
        (
            self.origin_x + (ix as f64 + 0.5) * self.res,
            self.origin_y + (iy as f64 + 0.5) * self.res,
        )
    }

    /// The value of cell `(ix, iy)`. Panics off the grid.
    pub fn at(&self, ix: usize, iy: usize) -> T {
        self.data[iy * self.width + ix]
    }

    /// The value under `(x, y)`, or `None` off the grid.
    pub fn at_xy(&self, x: f64, y: f64) -> Option<T> {
        self.cell_of(x, y).map(|(ix, iy)| self.at(ix, iy))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_on_a_cell_edge_belongs_to_the_cell_above_it() {
        let g = Grid::new(-1.0, -1.0, 0.5, 4, 4, 0u8);
        assert_eq!(g.cell_of(-1.0, -1.0), Some((0, 0)));
        assert_eq!(g.cell_of(-0.5, 0.0), Some((1, 2)));
        assert_eq!(g.cell_of(1.0, 0.0), None);
        assert_eq!(g.cell_of(-1.01, 0.0), None);
        assert_eq!(g.center(1, 2), (-0.25, 0.25));
    }
}
