//! Exact plane geometry of zones: polygon tests and footprint distances.

use crate::footprint::Footprint;

/// Whether `fp` at `p` (heading `sc` = sin, cos) overlaps the square `lo .. lo + side`, touching
/// included.
pub(super) fn overlaps_square(
    fp: &Footprint,
    p: (f64, f64),
    sc: (f64, f64),
    lo: (f64, f64),
    side: f64,
) -> bool {
    let hi = (lo.0 + side, lo.1 + side);
    match *fp {
        Footprint::Circle { radius_m } => {
            let q = (p.0.clamp(lo.0, hi.0), p.1.clamp(lo.1, hi.1));
            (q.0 - p.0).hypot(q.1 - p.1) <= radius_m
        }
        Footprint::Rect { .. } => {
            let box_pts = rect_corners(fp, p.0, p.1, sc);
            let sq = [lo, (hi.0, lo.1), hi, (lo.0, hi.1)];
            let (s, c) = sc;
            // Separating axes: the square's two, the box's two.
            [(1.0, 0.0), (0.0, 1.0), (c, s), (-s, c)]
                .iter()
                .all(|&(ax, ay)| {
                    let proj = |q: &(f64, f64)| q.0 * ax + q.1 * ay;
                    let span = |pts: &[(f64, f64)]| {
                        pts.iter()
                            .map(proj)
                            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                                (a.min(v), b.max(v))
                            })
                    };
                    let (a0, a1) = span(&box_pts);
                    let (b0, b1) = span(&sq);
                    a0 <= b1 && b0 <= a1
                })
        }
    }
}

/// A box footprint's corners in the world at `(x, y)`, heading `sc` (sin, cos), in order round it.
fn rect_corners(fp: &Footprint, x: f64, y: f64, sc: (f64, f64)) -> [(f64, f64); 4] {
    let Footprint::Rect {
        x_min_m,
        x_max_m,
        y_min_m,
        y_max_m,
    } = *fp
    else {
        return [(x, y); 4];
    };
    let (s, c) = sc;
    [
        (x_min_m, y_min_m),
        (x_max_m, y_min_m),
        (x_max_m, y_max_m),
        (x_min_m, y_max_m),
    ]
    .map(|(u, v)| (x + c * u - s * v, y + s * u + c * v))
}

pub(super) fn bbox(poly: &[[f64; 2]]) -> ([f64; 2], [f64; 2]) {
    poly.iter().fold(
        ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
        |(lo, hi), p| {
            (
                [lo[0].min(p[0]), lo[1].min(p[1])],
                [hi[0].max(p[0]), hi[1].max(p[1])],
            )
        },
    )
}

/// Non-zero winding of `poly` round `p`: inside for a simple ring of either winding.
pub(super) fn inside(p: (f64, f64), poly: &[[f64; 2]]) -> bool {
    let mut w = 0i32;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        if (a[1] <= p.1) != (b[1] <= p.1) {
            let x = a[0] + (p.1 - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p.0 < x {
                w += if b[1] > a[1] { 1 } else { -1 };
            }
        }
    }
    w != 0
}

/// Exact distance from point `p` to segment `a -> b`.
pub(super) fn point_segment(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p.0 - a.0 - t * dx).hypot(p.1 - a.1 - t * dy)
}

/// Exact distance between segments `p1 -> p2` and `q1 -> q2`: 0 when they cross or touch.
fn segment_segment(p1: (f64, f64), p2: (f64, f64), q1: (f64, f64), q2: (f64, f64)) -> f64 {
    let orient = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
        (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
    };
    let (o1, o2) = (orient(p1, p2, q1), orient(p1, p2, q2));
    let (o3, o4) = (orient(q1, q2, p1), orient(q1, q2, p2));
    if o1 * o2 < 0.0 && o3 * o4 < 0.0 {
        return 0.0;
    }
    point_segment(p1, q1, q2)
        .min(point_segment(p2, q1, q2))
        .min(point_segment(q1, p1, p2))
        .min(point_segment(q2, p1, p2))
}

/// Exact distance from the outline `fp` at `(x, y, theta)` to the region of `poly`: 0 when they
/// overlap.
pub(super) fn footprint_poly_distance(
    fp: &Footprint,
    x: f64,
    y: f64,
    theta: f64,
    poly: &[[f64; 2]],
) -> f64 {
    let n = poly.len();
    let v = |i: usize| (poly[i % n][0], poly[i % n][1]);
    match *fp {
        Footprint::Circle { radius_m } => {
            if inside((x, y), poly) {
                return 0.0;
            }
            let d = (0..n)
                .map(|i| point_segment((x, y), v(i), v(i + 1)))
                .fold(f64::INFINITY, f64::min);
            (d - radius_m).max(0.0)
        }
        Footprint::Rect {
            x_min_m,
            x_max_m,
            y_min_m,
            y_max_m,
        } => {
            let (s, c) = theta.sin_cos();
            let corners = rect_corners(fp, x, y, (s, c));
            if corners.iter().any(|&q| inside(q, poly)) {
                return 0.0;
            }
            // A vertex inside the box: into its frame.
            let in_box = |q: (f64, f64)| {
                let (dx, dy) = (q.0 - x, q.1 - y);
                let (u, w) = (c * dx + s * dy, -s * dx + c * dy);
                u >= x_min_m && u <= x_max_m && w >= y_min_m && w <= y_max_m
            };
            if (0..n).any(|i| in_box(v(i))) {
                return 0.0;
            }
            let mut best = f64::INFINITY;
            for k in 0..4 {
                let (a, b) = (corners[k], corners[(k + 1) % 4]);
                for i in 0..n {
                    best = best.min(segment_segment(a, b, v(i), v(i + 1)));
                }
            }
            best
        }
    }
}

/// Orientations at or below this (m^2) are collinear. Fixed: a caller's own simplicity check must
/// use the same tolerance, or it accepts a ring this one refuses.
const COLLINEAR_EPS_M2: f64 = 1e-9;
/// A collinear point this far past a segment's box is still on it. Fixed, like
/// [`COLLINEAR_EPS_M2`].
const ON_SEGMENT_EPS_M: f64 = 1e-9;

fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
    let o = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if o.abs() <= COLLINEAR_EPS_M2 {
        0
    } else if o > 0.0 {
        1
    } else {
        -1
    }
}

fn on_segment(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let e = ON_SEGMENT_EPS_M;
    c[0] >= a[0].min(b[0]) - e
        && c[0] <= a[0].max(b[0]) + e
        && c[1] >= a[1].min(b[1]) - e
        && c[1] <= a[1].max(b[1]) + e
}

fn segments_meet(p1: [f64; 2], p2: [f64; 2], q1: [f64; 2], q2: [f64; 2]) -> bool {
    let (d1, d2) = (orient(q1, q2, p1), orient(q1, q2, p2));
    let (d3, d4) = (orient(p1, p2, q1), orient(p1, p2, q2));
    if d1 * d2 < 0 && d3 * d4 < 0 {
        return true;
    }
    (d1 == 0 && on_segment(q1, q2, p1))
        || (d2 == 0 && on_segment(q1, q2, p2))
        || (d3 == 0 && on_segment(p1, p2, q1))
        || (d4 == 0 && on_segment(p1, p2, q2))
}

/// Whether a ring is simple: no zero-length edge, no adjacent
/// edges doubling back, no two non-adjacent edges meeting. O(n^2).
pub(super) fn is_simple(poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    let sub = |a: [f64; 2], b: [f64; 2]| [a[0] - b[0], a[1] - b[1]];
    let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
    let edge = |i: usize| (poly[i], poly[(i + 1) % n]);
    for i in 0..n {
        let (a, b) = edge(i);
        if dot(sub(b, a), sub(b, a)) <= COLLINEAR_EPS_M2 {
            return false;
        }
        let c = poly[(i + 2) % n];
        if orient(a, b, c) == 0 && dot(sub(b, a), sub(c, b)) < 0.0 {
            return false;
        }
    }
    for i in 0..n {
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let (p1, p2) = edge(i);
            let (q1, q2) = edge(j);
            if segments_meet(p1, p2, q1, q2) {
                return false;
            }
        }
    }
    true
}
