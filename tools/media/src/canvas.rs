//! An indexed raster over a rectangle of the world: y up in metres, y down in pixels.

use nav_rs::Grid;

/// All the synthetic worlds are 0.05 m per cell.
pub const CELL_M: f64 = 0.05;

/// A rectangle of the world, metres: `(x0, y0)` lower left, `(x1, y1)` upper right.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl View {
    pub const fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        Self { x0, y0, x1, y1 }
    }

    /// Whether `(x, y)` is inside, `margin` metres in from every edge.
    pub fn holds(&self, x: f64, y: f64, margin: f64) -> bool {
        x >= self.x0 + margin
            && x <= self.x1 - margin
            && y >= self.y0 + margin
            && y <= self.y1 - margin
    }
}

/// Palette indices, row-major, top row first.
#[derive(Clone, Debug)]
pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub px: Vec<u8>,
    view: View,
    /// Pixels per metre.
    ppm: f64,
}

impl Canvas {
    /// `view` at `pixels_per_cell` pixels per 0.05 m cell, every pixel `fill`.
    pub fn new(view: View, pixels_per_cell: u32, fill: u8) -> Self {
        let ppm = f64::from(pixels_per_cell) / CELL_M;
        let width = ((view.x1 - view.x0) * ppm).round() as usize;
        let height = ((view.y1 - view.y0) * ppm).round() as usize;
        Self {
            width,
            height,
            px: vec![fill; width * height],
            view,
            ppm,
        }
    }

    /// A plain pixel raster with no world behind it: the frame panels are pasted into.
    pub fn blank(width: usize, height: usize, fill: u8) -> Self {
        Self {
            width,
            height,
            px: vec![fill; width * height],
            view: View::new(0.0, 0.0, 0.0, 0.0),
            ppm: 1.0,
        }
    }

    /// The pixel a world point falls in.
    pub fn to_px(&self, x: f64, y: f64) -> (i64, i64) {
        (
            ((x - self.view.x0) * self.ppm).floor() as i64,
            ((self.view.y1 - y) * self.ppm).floor() as i64,
        )
    }

    /// The world point at a pixel's centre.
    pub fn to_world(&self, px: usize, py: usize) -> (f64, f64) {
        (
            self.view.x0 + (px as f64 + 0.5) / self.ppm,
            self.view.y1 - (py as f64 + 0.5) / self.ppm,
        )
    }

    pub fn set(&mut self, x: i64, y: i64, c: u8) {
        if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
            self.px[y as usize * self.width + x as usize] = c;
        }
    }

    /// Every pixel whose centre falls in a cell of `g`: `paint` decides its colour from the cell's
    /// value, `None` leaves the pixel. Off the grid, `off`.
    pub fn cells<T: Copy>(
        &mut self,
        g: &Grid<T>,
        off: Option<u8>,
        paint: impl Fn(T) -> Option<u8>,
    ) {
        for py in 0..self.height {
            for px in 0..self.width {
                let (x, y) = self.to_world(px, py);
                let c = match g.at_xy(x, y) {
                    Some(v) => paint(v),
                    None => off,
                };
                if let Some(c) = c {
                    self.px[py * self.width + px] = c;
                }
            }
        }
    }

    /// A 1 px line between pixels (Bresenham), calling `plot` on each with its step number.
    fn walk(
        &mut self,
        a: (i64, i64),
        b: (i64, i64),
        mut plot: impl FnMut(&mut Self, i64, i64, usize),
    ) {
        let (mut x, mut y) = a;
        let (dx, dy) = ((b.0 - x).abs(), -(b.1 - y).abs());
        let (sx, sy) = (if x < b.0 { 1 } else { -1 }, if y < b.1 { 1 } else { -1 });
        let mut e = dx + dy;
        let mut k = 0;
        loop {
            plot(self, x, y, k);
            if (x, y) == b {
                break;
            }
            let e2 = 2 * e;
            if e2 >= dy {
                e += dy;
                x += sx;
            }
            if e2 <= dx {
                e += dx;
                y += sy;
            }
            k += 1;
        }
    }

    fn dot(&mut self, x: i64, y: i64, width: u32, c: u8) {
        if width >= 2 {
            for (ox, oy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                self.set(x + ox, y + oy, c);
            }
        } else {
            self.set(x, y, c);
        }
    }

    /// A line between world points, `width` 1 or 2 px.
    pub fn line(&mut self, a: (f64, f64), b: (f64, f64), width: u32, c: u8) {
        let (pa, pb) = (self.to_px(a.0, a.1), self.to_px(b.0, b.1));
        self.walk(pa, pb, |s, x, y, _| s.dot(x, y, width, c));
    }

    /// A line between pixels, `width` 1 or 2 px.
    pub fn line_px(&mut self, a: (i64, i64), b: (i64, i64), width: u32, c: u8) {
        self.walk(a, b, |s, x, y, _| s.dot(x, y, width, c));
    }

    /// A dashed line between world points: `on` pixels drawn, `off` skipped, from `phase`.
    /// Returns the phase the next segment continues from.
    pub fn dashed(
        &mut self,
        a: (f64, f64),
        b: (f64, f64),
        dash: (usize, usize),
        phase: usize,
        c: u8,
    ) -> usize {
        let (pa, pb) = (self.to_px(a.0, a.1), self.to_px(b.0, b.1));
        let period = dash.0 + dash.1;
        let mut last = 0;
        self.walk(pa, pb, |s, x, y, k| {
            if (phase + k) % period < dash.0 {
                s.dot(x, y, 2, c);
            }
            last = k;
        });
        phase + last
    }

    pub fn polyline(&mut self, points: &[(f64, f64)], width: u32, c: u8) {
        for s in points.windows(2) {
            self.line(s[0], s[1], width, c);
        }
    }

    /// A closed polygon's edges.
    pub fn polygon(&mut self, points: &[(f64, f64)], width: u32, c: u8) {
        for i in 0..points.len() {
            self.line(points[i], points[(i + 1) % points.len()], width, c);
        }
    }

    /// A closed polygon's edges, dashed, 2 px.
    pub fn dashed_polygon(&mut self, points: &[(f64, f64)], dash: (usize, usize), c: u8) {
        let mut phase = 0;
        for i in 0..points.len() {
            phase = self.dashed(points[i], points[(i + 1) % points.len()], dash, phase, c);
        }
    }

    /// A filled disc of `r` pixels round a world point.
    pub fn disc(&mut self, centre: (f64, f64), r: i64, c: u8) {
        let (cx, cy) = self.to_px(centre.0, centre.1);
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    self.set(cx + dx, cy + dy, c);
                }
            }
        }
    }

    /// A 1 px circle of `r` metres round a world point (midpoint algorithm).
    pub fn circle(&mut self, centre: (f64, f64), r: f64, c: u8) {
        let (cx, cy) = self.to_px(centre.0, centre.1);
        let r = (r * self.ppm).round() as i64;
        let (mut x, mut y, mut e) = (r, 0, 1 - r);
        while x >= y {
            for (ox, oy) in [
                (x, y),
                (y, x),
                (-y, x),
                (-x, y),
                (-x, -y),
                (-y, -x),
                (y, -x),
                (x, -y),
            ] {
                self.set(cx + ox, cy + oy, c);
            }
            y += 1;
            if e < 0 {
                e += 2 * y + 1;
            } else {
                x -= 1;
                e += 2 * (y - x) + 1;
            }
        }
    }

    /// A `size` x `size` pixel square centred on a world point.
    pub fn square(&mut self, centre: (f64, f64), size: i64, c: u8) {
        let (cx, cy) = self.to_px(centre.0, centre.1);
        let h = size / 2;
        for dy in -h..size - h {
            for dx in -h..size - h {
                self.set(cx + dx, cy + dy, c);
            }
        }
    }

    /// `s` in the 5 x 7 font at `scale`, its top-left at pixel `(x, y)`. Panics on a character the
    /// font does not have.
    pub fn text(&mut self, x: i64, y: i64, s: &str, scale: i64, c: u8) {
        for (i, ch) in s.chars().enumerate() {
            let rows = glyph(ch);
            let left = x + i as i64 * 6 * scale;
            for (r, bits) in rows.iter().enumerate() {
                for col in 0..5 {
                    if bits & (0x10 >> col) != 0 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                self.set(left + col * scale + sx, y + r as i64 * scale + sy, c);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Copy `other` in with its top-left at pixel `(left, top)`.
    pub fn paste(&mut self, other: &Canvas, left: usize, top: usize) {
        for row in 0..other.height {
            let from = &other.px[row * other.width..(row + 1) * other.width];
            let at = (top + row) * self.width + left;
            self.px[at..at + other.width].copy_from_slice(from);
        }
    }
}

/// The 5 x 7 glyphs the labels use, one byte per row, the high bit of five on the left.
fn glyph(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0; 7],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        _ => panic!("the label font has no glyph for {ch:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_maps_to_pixels_y_up() {
        let c = Canvas::new(View::new(-1.0, -0.5, 1.0, 0.5), 2, 1);
        assert_eq!((c.width, c.height), (80, 40));
        assert_eq!(c.to_px(-1.0, 0.5), (0, 0));
        assert_eq!(c.to_px(0.99, -0.49), (79, 39));
    }

    #[test]
    #[should_panic(expected = "no glyph")]
    fn unknown_glyph_panics() {
        Canvas::blank(4, 4, 1).text(0, 0, "a", 1, 2);
    }
}
