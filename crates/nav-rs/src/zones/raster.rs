//! Zones onto the grid: rasterising, painting and the footprint-against-mask tests.

use crate::Grid;
use crate::cells::GRID_LOGIT_CLAMP;
use crate::footprint::Footprint;

// Only the docs name it.
#[cfg(doc)]
use super::ZoneLayer;
use super::geometry::overlaps_square;

/// Write [`GRID_LOGIT_CLAMP`] into every cell of `logits` that `mask` marks: a layer's mask
/// ([`ZoneLayer::paint`], [`ZoneLayer::rasterise`]) painted again after a step that wrote free
/// cells over it, without rasterising again. A mask of another placement (origin, resolution or
/// size) fails closed: every cell is painted.
pub fn repaint(logits: &mut Grid<i8>, mask: &Grid<bool>) {
    let same = mask.width == logits.width
        && mask.height == logits.height
        && mask.res == logits.res
        && mask.origin_x == logits.origin_x
        && mask.origin_y == logits.origin_y
        && mask.data.len() == logits.data.len();
    if !same {
        logits.data.fill(GRID_LOGIT_CLAMP);
        return;
    }
    // Branch-free, so it vectorises.
    for (l, &z) in logits.data.iter_mut().zip(&mask.data) {
        *l = if z { GRID_LOGIT_CLAMP } else { *l };
    }
}

/// Whether the outline `fp` at `(x, y, theta)` overlaps a marked cell of `mask`, exactly: the
/// outline against each cell's square (separating axes for a box, nearest point for a circle),
/// boundaries touching included. So a padded box (whose padding makes the CENTRE rule cover every
/// cell the bare box overlaps) counts as touching wherever any part of it is over a zone cell,
/// whatever its padding. Off the mask counts as clear here ([`ZoneLayer::touches`] adds the
/// geometry past the border); a non-finite pose counts as touching.
pub fn footprint_touches(mask: &Grid<bool>, fp: &Footprint, x: f64, y: f64, theta: f64) -> bool {
    if !(x.is_finite() && y.is_finite() && theta.is_finite()) {
        return true;
    }
    let res = mask.res;
    if mask.width == 0 || mask.height == 0 || !(res > 0.0 && res.is_finite()) {
        return false;
    }
    // The cells within the circumscribed circle plus a cell, clipped to the grid in f64 before
    // any cast: a pose kilometres off the grid cannot overflow the cell arithmetic.
    let n = (fp.circumscribed_m() / res).ceil() + 1.0;
    let (fx, fy) = ((x - mask.origin_x) / res, (y - mask.origin_y) / res);
    let x0 = (fx - n).floor().max(0.0);
    let x1 = (fx + n).floor().min((mask.width - 1) as f64);
    let y0 = (fy - n).floor().max(0.0);
    let y1 = (fy + n).floor().min((mask.height - 1) as f64);
    if !(x0 <= x1 && y0 <= y1) {
        return false;
    }
    let (s, c) = theta.sin_cos();
    for iy in y0 as usize..=y1 as usize {
        for ix in x0 as usize..=x1 as usize {
            if !mask.at(ix, iy) {
                continue;
            }
            let lo = (
                mask.origin_x + ix as f64 * res,
                mask.origin_y + iy as f64 * res,
            );
            if overlaps_square(fp, (x, y), (s, c), lo, res) {
                return true;
            }
        }
    }
    false
}

/// Whether the outline `fp` at `(x, y, theta)` covers a marked cell's CENTRE: the planner's
/// [`Footprint::first_hit`] rule, so a pose the planner keeps off the mask never counts.
pub(crate) fn covers_marked_centre(
    mask: &Grid<bool>,
    fp: &Footprint,
    x: f64,
    y: f64,
    theta: f64,
) -> bool {
    if !(x.is_finite() && y.is_finite() && theta.is_finite()) {
        return true;
    }
    let res = mask.res;
    if mask.width == 0 || mask.height == 0 || !(res > 0.0 && res.is_finite()) {
        return false;
    }
    let n = (fp.circumscribed_m() / res).ceil() + 1.0;
    let (fx, fy) = ((x - mask.origin_x) / res, (y - mask.origin_y) / res);
    let x0 = (fx - n).floor().max(0.0);
    let x1 = (fx + n).floor().min((mask.width - 1) as f64);
    let y0 = (fy - n).floor().max(0.0);
    let y1 = (fy + n).floor().min((mask.height - 1) as f64);
    if !(x0 <= x1 && y0 <= y1) {
        return false;
    }
    let (s, c) = theta.sin_cos();
    for iy in y0 as usize..=y1 as usize {
        for ix in x0 as usize..=x1 as usize {
            if !mask.at(ix, iy) {
                continue;
            }
            let (px, py) = mask.center(ix, iy);
            let (dx, dy) = (px - x, py - y);
            if fp.contains_local(c * dx + s * dy, -s * dx + c * dy) {
                return true;
            }
        }
    }
    false
}

/// The cells, at most `n` either way, whose nearest point is closer than `reach` cells to some
/// point of cell `(0, 0)`: the cells within the margin of an edge cell. As rows: entry `d` is the
/// half-width of rows `dy = +-d` (offsets `-half..=half`: the gap grows with `|dx|`, so a row is
/// one run). Entry 0 is at least 0: the cell itself.
pub(super) fn disc(reach: f64, n: isize) -> Vec<isize> {
    let gap = |d: isize| (d.abs() - 1).max(0) as f64;
    let within = |dx: isize, dy: isize| {
        (dx, dy) == (0, 0) || gap(dx).powi(2) + gap(dy).powi(2) < reach * reach
    };
    (0..=n)
        .take_while(|&dy| within(0, dy))
        .map(|dy| (0..=n).take_while(|&dx| within(dx, dy)).last().unwrap_or(0))
        .collect()
}

/// Mark every cell of `m` whose centre is inside the ring `pts` (cells) by the non-zero winding
/// rule: a ring that crosses itself (refused by [`ZoneLayer::new`]) still has every region it
/// winds round filled, a pentagram's centre included. Rows only across the ring's box clipped to
/// the grid.
pub(super) fn fill(m: &mut Grid<bool>, pts: &[(f64, f64)], xs: &mut Vec<(f64, i32)>) {
    let (w, h) = (m.width, m.height);
    let (lo, hi) = pts.iter().fold((f64::MAX, f64::MIN), |(lo, hi), p| {
        (lo.min(p.1), hi.max(p.1))
    });
    let (r0, r1) = (
        (lo - 0.5).ceil().max(0.0),
        (hi - 0.5).floor().min((h - 1) as f64),
    );
    if r0 > r1 {
        return;
    }
    for iy in r0 as usize..=r1 as usize {
        let yc = iy as f64 + 0.5;
        xs.clear();
        for i in 0..pts.len() {
            let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
            // Half-open in y, so a vertex on the row counts once; upward edges wind +1.
            if (a.1 <= yc) != (b.1 <= yc) {
                let x = a.0 + (yc - a.1) * (b.0 - a.0) / (b.1 - a.1);
                xs.push((x, if b.1 > a.1 { 1 } else { -1 }));
            }
        }
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut wind = 0;
        for k in 0..xs.len().saturating_sub(1) {
            wind += xs[k].1;
            if wind == 0 {
                continue;
            }
            let c0 = (xs[k].0 - 0.5).ceil().max(0.0);
            let c1 = (xs[k + 1].0 - 0.5).floor().min((w - 1) as f64);
            if c0 <= c1 {
                m.data[iy * w + c0 as usize..=iy * w + c1 as usize].fill(true);
            }
        }
    }
}

/// Slack, in cells, by which an edge's cells are taken wider: a touch on a cell's border, or a
/// rounding there, marks both cells.
const TOUCH_EPS: f64 = 1e-9;

/// Mark every cell the segment `a -> b` (cells) crosses or touches, each dilated by `kernel`
/// (at most `n` cells either way). The segment is first clipped to the grid widened by `n + 1`
/// cells: a far or huge edge costs only what lies near the grid, and an edge just off the grid
/// still dilates into it.
pub(super) fn edge(m: &mut Grid<bool>, a: (f64, f64), b: (f64, f64), n: f64, kernel: &[isize]) {
    let pad = n + 1.0;
    let (w, h) = (m.width as f64, m.height as f64);
    let Some((a, b)) = clip(a, b, (-pad, -pad), (w + pad, h + pad)) else {
        return;
    };
    let (a, b) = if a.0 <= b.0 { (a, b) } else { (b, a) };
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    // The segment's y at x, clamped to the segment.
    let y_at = |x: f64| {
        if dx <= 0.0 {
            None
        } else {
            Some(a.1 + dy * ((x - a.0) / dx).clamp(0.0, 1.0))
        }
    };
    let (c0, c1) = (
        (a.0 - TOUCH_EPS).floor() as isize,
        (b.0 + TOUCH_EPS).floor() as isize,
    );
    for col in c0..=c1 {
        // The part of the segment over this column: its y span.
        let (x0, x1) = ((col as f64).max(a.0), ((col + 1) as f64).min(b.0));
        let (ya, yb) = match (y_at(x0), y_at(x1)) {
            (Some(ya), Some(yb)) => (ya, yb),
            _ => (a.1, b.1),
        };
        let (r0, r1) = (
            (ya.min(yb) - TOUCH_EPS).floor() as isize,
            (ya.max(yb) + TOUCH_EPS).floor() as isize,
        );
        stamp_run(m, col, r0, r1, kernel);
    }
}

/// Mark cells `(x, r0..=r1)`, which may be off the grid, dilated by `kernel` ([`disc`]'s rows):
/// the union of their discs, row by row, so a run costs its rows plus the kernel's, not their
/// product. A row's half-width is the kernel's at its distance from the run.
fn stamp_run(m: &mut Grid<bool>, x: isize, r0: isize, r1: isize, kernel: &[isize]) {
    let (w, h) = (m.width as isize, m.height as isize);
    let k = kernel.len() as isize - 1;
    for v in (r0 - k).max(0)..=(r1 + k).min(h - 1) {
        let half = kernel[(r0 - v).max(v - r1).max(0) as usize];
        let (u0, u1) = ((x - half).max(0), (x + half).min(w - 1));
        if u0 <= u1 {
            let row = (v * w) as usize;
            m.data[row + u0 as usize..=row + u1 as usize].fill(true);
        }
    }
}

/// Liang-Barsky: the part of `a -> b` inside the box `lo..hi`, or `None`.
fn clip(
    a: (f64, f64),
    b: (f64, f64),
    lo: (f64, f64),
    hi: (f64, f64),
) -> Option<((f64, f64), (f64, f64))> {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let (t0, t1) = clip_t(a, (dx, dy), lo, hi)?;
    Some((
        (a.0 + t0 * dx, a.1 + t0 * dy),
        (a.0 + t1 * dx, a.1 + t1 * dy),
    ))
}

/// Liang-Barsky: the span `t0..=t1` of `0..=1` over which `a + t * d` is inside the box
/// `lo..hi`, or `None`.
pub(crate) fn clip_t(
    a: (f64, f64),
    (dx, dy): (f64, f64),
    lo: (f64, f64),
    hi: (f64, f64),
) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [
        (-dx, a.0 - lo.0),
        (dx, hi.0 - a.0),
        (-dy, a.1 - lo.1),
        (dy, hi.1 - a.1),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
        }
    }
    (t0 <= t1).then_some((t0, t1))
}
