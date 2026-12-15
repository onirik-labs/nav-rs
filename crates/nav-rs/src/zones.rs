//! Keep-out zones on nav's grid: polygons drawn on a saved map, rasterised FAIL-CLOSED into the
//! logits as obstacles, so the planner, the path check, both controllers and the guard keep the
//! base off them with no change of their own.
//!
//! "Inside" a zone means inside the zone inflated by the margin (0.10 m by default); every cell
//! that inflated zone touches is lethal:
//!
//! - a scanline fill marks every cell whose centre is inside the polygon (non-zero winding);
//! - a supercover walk of every edge marks every cell the edge crosses or touches, so a sliver
//!   thinner than a cell, or one that misses every centre, is still lethal;
//! - each of those edge cells is dilated by `ceil(margin / res)` whole cells with a disc kernel:
//!   every cell whose nearest point is closer than the margin to some point of the edge cell.
//!
//! A cell that meets the polygon either has its centre inside or an edge crossing it, and a point
//! within the margin of the polygon from outside is within the margin of an edge, so the three
//! together cover the inflated zone. The cost is bounded by the grid, never by the polygon:
//! O(rows of the zone's box on the grid x edges + edge cells on (or near) the grid x kernel).
//!
//! Zones are in the grid's frame (the saved map's); any origin and resolution.
//! Area and ids are the caller's to validate; [`ZoneLayer::new`] refuses what it
//! could not rasterise or what a well-formed set never holds: too few or too many
//! vertices or zones, a non-finite or absurd coordinate, a ring that is not simple, a bad margin.
//! A resolution the margin cannot be dilated on is known only at [`ZoneLayer::rasterise`], which
//! fails closed there: every cell lethal.
//!
//! Speed zones ([`SpeedZones`]) are polygons with a top speed. They are not painted: the guard
//! applies them to every command ([`crate::guard::guard_zoned`]).
//!
//! NOT a safety-rated function: a zone moves with the robot's localisation error.

use std::fmt;

use crate::cells::GRID_LOGIT_CLAMP;

use crate::Grid;
use crate::footprint::Footprint;

/// The margin a zone is inflated by when the robot declares none.
pub const DEFAULT_MARGIN_M: f64 = 0.10;
/// The largest margin a layer may carry. Fixed, so a caller can check zones against it up front.
pub const MAX_MARGIN_M: f64 = 1.0;
/// The fewest vertices a zone may have.
pub const MIN_VERTICES: usize = 3;
/// The most vertices a zone may have. Fixed, like [`MAX_MARGIN_M`].
pub const MAX_VERTICES: usize = 32;
/// The most zones a layer may have. Fixed, like [`MAX_VERTICES`].
pub const MAX_ZONES: usize = 32;
/// The largest `|x|` or `|y|` of a vertex, metres: far past any real map, only so cell arithmetic
/// stays finite at any resolution.
pub const MAX_COORD_M: f64 = 1.0e6;
/// The most cells a margin may span: past it (a margin of 1 m on cells under 15.6 mm) the disc
/// kernel's cost grows with the square of it, and [`ZoneLayer::rasterise`] fails closed.
pub const MAX_MARGIN_CELLS: f64 = 64.0;
/// The finest resolution [`ZoneLayer::rasterise`] works on, metres: finer, it fails closed.
pub const MIN_RES_M: f64 = 1.0e-3;

/// Why a zone layer cannot be built.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ZoneError {
    /// Zone `zone` (its index in the layer) has fewer than [`MIN_VERTICES`] vertices.
    TooFewVertices { zone: usize, vertices: usize },
    /// Zone `zone` has more than [`MAX_VERTICES`] vertices.
    TooManyVertices { zone: usize, vertices: usize },
    /// More than [`MAX_ZONES`] zones.
    TooManyZones(usize),
    /// Zone `zone` has a non-finite vertex, or one past [`MAX_COORD_M`].
    BadCoordinate { zone: usize },
    /// Zone `zone`'s ring is not simple: a zero-length edge, an edge doubling back, or two edges
    /// meeting.
    NotSimple { zone: usize },
    /// The margin is not in `0..=MAX_MARGIN_M`.
    BadMargin(f64),
    /// Speed zone `zone`'s limit is not finite or is under [`MIN_SPEED_LIMIT_MPS`].
    BadSpeed { zone: usize },
}

impl fmt::Display for ZoneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewVertices { zone, vertices } => write!(
                f,
                "zone {zone} has {vertices} vertices, fewer than {MIN_VERTICES}"
            ),
            Self::TooManyVertices { zone, vertices } => write!(
                f,
                "zone {zone} has {vertices} vertices, more than {MAX_VERTICES}"
            ),
            Self::TooManyZones(n) => {
                write!(f, "{n} zones, more than {MAX_ZONES}")
            }
            Self::BadCoordinate { zone } => write!(
                f,
                "zone {zone} has a vertex that is not finite or past {MAX_COORD_M} m"
            ),
            Self::NotSimple { zone } => {
                write!(f, "zone {zone} is not a simple ring")
            }
            Self::BadMargin(m) => {
                write!(f, "keep-out margin {m} m must be in 0..={MAX_MARGIN_M}")
            }
            Self::BadSpeed { zone } => write!(
                f,
                "speed zone {zone} has a limit that is not finite or under {MIN_SPEED_LIMIT_MPS} m/s"
            ),
        }
    }
}

impl std::error::Error for ZoneError {}

/// One keep-out set as the stack enforces it: polygons in the grid's frame, the margin they are
/// inflated by, and the set's revision (echoed, never used to rasterise). Built only through
/// [`ZoneLayer::new`], so every layer can be rasterised.
#[derive(Clone, Debug, PartialEq)]
pub struct ZoneLayer {
    polygons: Vec<Vec<[f64; 2]>>,
    margin_m: f64,
    revision: u64,
}

impl ZoneLayer {
    /// A layer of `polygons` (open rings `[x, y]` in metres, either winding, the first vertex not
    /// repeated), inflated by `margin_m`. No polygons is a
    /// layer that paints nothing. The simplicity check is O(vertices^2) per zone: 32 x 32 at most.
    pub fn new(
        polygons: Vec<Vec<[f64; 2]>>,
        margin_m: f64,
        revision: u64,
    ) -> Result<Self, ZoneError> {
        let layer = Self::unchecked(polygons, margin_m, revision)?;
        if layer.polygons.len() > MAX_ZONES {
            return Err(ZoneError::TooManyZones(layer.polygons.len()));
        }
        for (zone, p) in layer.polygons.iter().enumerate() {
            if p.len() > MAX_VERTICES {
                return Err(ZoneError::TooManyVertices {
                    zone,
                    vertices: p.len(),
                });
            }
            if !is_simple(p) {
                return Err(ZoneError::NotSimple { zone });
            }
        }
        Ok(layer)
    }

    /// [`ZoneLayer::new`] without the caps and the simplicity check: only what rasterising needs.
    fn unchecked(
        polygons: Vec<Vec<[f64; 2]>>,
        margin_m: f64,
        revision: u64,
    ) -> Result<Self, ZoneError> {
        if !(0.0..=MAX_MARGIN_M).contains(&margin_m) {
            return Err(ZoneError::BadMargin(margin_m));
        }
        for (zone, p) in polygons.iter().enumerate() {
            if p.len() < MIN_VERTICES {
                return Err(ZoneError::TooFewVertices {
                    zone,
                    vertices: p.len(),
                });
            }
            if !p.iter().flatten().all(|c| c.abs() <= MAX_COORD_M) {
                return Err(ZoneError::BadCoordinate { zone });
            }
        }
        Ok(Self {
            polygons,
            margin_m,
            revision,
        })
    }

    pub fn polygons(&self) -> &[Vec<[f64; 2]>] {
        &self.polygons
    }

    pub fn margin_m(&self) -> f64 {
        self.margin_m
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// No polygons: nothing is painted.
    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty()
    }

    /// The same polygons with no margin: the bare zones as drawn.
    pub fn bare(&self) -> Self {
        Self {
            margin_m: 0.0,
            ..self.clone()
        }
    }

    /// The cells of `g`'s placement the inflated zones touch: a mask with `g`'s origin,
    /// resolution and size. Parts of a zone off the grid are clipped; a grid of no cells gives an
    /// empty mask. FAIL-CLOSED, every cell marked, on a resolution that is not finite, is finer
    /// than [`MIN_RES_M`], or puts more than [`MAX_MARGIN_CELLS`] cells in the margin: a layer is
    /// built before any grid it is painted on, so those are refused here, not by
    /// [`ZoneLayer::new`].
    pub fn rasterise<T>(&self, g: &Grid<T>) -> Grid<bool> {
        let mut m = Grid::new(g.origin_x, g.origin_y, g.res, g.width, g.height, false);
        if g.width == 0 || g.height == 0 || self.is_empty() {
            return m;
        }
        // In cells. The margin's whole cells: `ceil`, less rounding (0.10 / 0.05 is 2, not 3).
        let reach = self.margin_m / g.res;
        let usable = g.res.is_finite()
            && g.res >= MIN_RES_M
            && reach <= MAX_MARGIN_CELLS
            && g.origin_x.is_finite()
            && g.origin_y.is_finite();
        if !usable {
            m.data.fill(true);
            return m;
        }
        let n = (reach - 1e-9).ceil().max(0.0);
        let kernel = disc(reach, n as isize);
        let mut pts = Vec::new();
        let mut xs = Vec::new();
        for poly in &self.polygons {
            pts.clear();
            pts.extend(
                poly.iter()
                    .map(|p| ((p[0] - g.origin_x) / g.res, (p[1] - g.origin_y) / g.res)),
            );
            fill(&mut m, &pts, &mut xs);
            for i in 0..pts.len() {
                edge(&mut m, pts[i], pts[(i + 1) % pts.len()], n, &kernel);
            }
        }
        m
    }

    /// Rasterise onto `logits` and write [`GRID_LOGIT_CLAMP`] into every touched cell: an
    /// obstacle the costmap inflates like any other. Paint AFTER the speck filter (`denoise`), or
    /// a one-cell sliver is filtered out, and AFTER any step that writes free cells (a recovery
    /// clear, `mask_box` lifting an object out): a caller that builds its own costmap repaints
    /// after every such step, with [`repaint`] and the mask this returns, which also tells zone
    /// cells from obstacles.
    pub fn paint(&self, logits: &mut Grid<i8>) -> Grid<bool> {
        let m = self.rasterise(logits);
        repaint(logits, &m);
        m
    }

    /// How far, in metres, the outline `fp` at `(x, y, theta)` is from the nearest polygon, from
    /// the geometry alone (no grid): 0 when they overlap or touch. Infinite with no polygons; 0
    /// for a non-finite pose.
    pub fn distance_m(&self, fp: &Footprint, x: f64, y: f64, theta: f64) -> f64 {
        if !(x.is_finite() && y.is_finite() && theta.is_finite()) {
            return 0.0;
        }
        self.polygons
            .iter()
            .map(|poly| footprint_poly_distance(fp, x, y, theta, poly))
            .fold(f64::INFINITY, f64::min)
    }

    /// Whether [`ZoneLayer::distance_m`] is at most `limit`, skipping a polygon whose box is
    /// farther than that from the footprint's circumscribed circle.
    fn within(&self, fp: &Footprint, x: f64, y: f64, theta: f64, limit: f64) -> bool {
        if !(x.is_finite() && y.is_finite() && theta.is_finite()) {
            return true;
        }
        let r = fp.circumscribed_m();
        self.polygons.iter().any(|poly| {
            let (lo, hi) = bbox(poly);
            let gap = (lo[0] - x)
                .max(x - hi[0])
                .max(0.0)
                .hypot((lo[1] - y).max(y - hi[1]).max(0.0));
            gap <= r + limit && footprint_poly_distance(fp, x, y, theta, poly) <= limit
        })
    }

    /// Whether the outline `fp` at `(x, y, theta)` touches this layer: any cell of `mask` (this
    /// layer rasterised on the grid, [`footprint_touches`]) or, from the geometry, any polygon
    /// inflated by the margin ([`ZoneLayer::distance_m`] at most the margin), which also judges
    /// what lies past the grid's border. Fail-closed: a non-finite pose touches.
    pub fn touches(&self, mask: &Grid<bool>, fp: &Footprint, x: f64, y: f64, theta: f64) -> bool {
        footprint_touches(mask, fp, x, y, theta) || self.within(fp, x, y, theta, self.margin_m)
    }
}

/// The lowest top speed a speed zone may set, m/s. A zone nothing may move in is a keep-out.
pub const MIN_SPEED_LIMIT_MPS: f64 = 0.02;

/// A polygon the base may cross no faster than `v_max` m/s.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct SpeedZone {
    /// An open ring `[x, y]` in metres, either winding, the first vertex not repeated.
    pub polygon: Vec<[f64; 2]>,
    /// The top speed inside, m/s.
    pub v_max: f64,
}

/// A set of speed zones as the guard applies them, and the set's revision (echoed, never read).
/// Built only through [`SpeedZones::new`]. No zones: nothing is limited.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeedZones {
    zones: Vec<SpeedZone>,
    revision: u64,
}

impl SpeedZones {
    /// The polygon rules of [`ZoneLayer::new`] (vertex counts, finite coordinates, a simple
    /// ring, at most [`MAX_ZONES`]), and each `v_max` finite and at least
    /// [`MIN_SPEED_LIMIT_MPS`].
    pub fn new(zones: Vec<SpeedZone>, revision: u64) -> Result<Self, ZoneError> {
        let polygons = zones.iter().map(|z| z.polygon.clone()).collect();
        ZoneLayer::new(polygons, 0.0, revision)?;
        if let Some(zone) = zones
            .iter()
            .position(|z| !(z.v_max.is_finite() && z.v_max >= MIN_SPEED_LIMIT_MPS))
        {
            return Err(ZoneError::BadSpeed { zone });
        }
        Ok(Self { zones, revision })
    }

    pub fn zones(&self) -> &[SpeedZone] {
        &self.zones
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// No zones: nothing is limited.
    pub fn is_empty(&self) -> bool {
        self.zones.is_empty()
    }

    /// The lowest `v_max` among the zones holding `(x, y)`, the edge counted inside; `None`
    /// outside all of them.
    pub fn limit_at(&self, x: f64, y: f64) -> Option<f64> {
        self.zones
            .iter()
            .filter(|z| on_or_inside((x, y), &z.polygon))
            .map(|z| z.v_max)
            .reduce(f64::min)
    }
}

/// Inside `poly` or on its ring.
fn on_or_inside(p: (f64, f64), poly: &[[f64; 2]]) -> bool {
    let (lo, hi) = bbox(poly);
    if p.0 < lo[0] || p.0 > hi[0] || p.1 < lo[1] || p.1 > hi[1] {
        return false;
    }
    inside(p, poly)
        || (0..poly.len()).any(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            point_segment(p, (a[0], a[1]), (b[0], b[1])) <= 1e-12
        })
}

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

/// Whether `fp` at `p` (heading `sc` = sin, cos) overlaps the square `lo .. lo + side`, touching
/// included.
fn overlaps_square(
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

fn bbox(poly: &[[f64; 2]]) -> ([f64; 2], [f64; 2]) {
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
fn inside(p: (f64, f64), poly: &[[f64; 2]]) -> bool {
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
fn point_segment(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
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
fn footprint_poly_distance(fp: &Footprint, x: f64, y: f64, theta: f64, poly: &[[f64; 2]]) -> f64 {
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
fn is_simple(poly: &[[f64; 2]]) -> bool {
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

/// The cells, at most `n` either way, whose nearest point is closer than `reach` cells to some
/// point of cell `(0, 0)`: the cells within the margin of an edge cell. As rows: entry `d` is the
/// half-width of rows `dy = +-d` (offsets `-half..=half`: the gap grows with `|dx|`, so a row is
/// one run). Entry 0 is at least 0: the cell itself.
fn disc(reach: f64, n: isize) -> Vec<isize> {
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
fn fill(m: &mut Grid<bool>, pts: &[(f64, f64)], xs: &mut Vec<(f64, i32)>) {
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
fn edge(m: &mut Grid<bool>, a: (f64, f64), b: (f64, f64), n: f64, kernel: &[isize]) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::footprint::REFERENCE_BOX;

    fn layer(polygons: Vec<Vec<[f64; 2]>>, margin_m: f64) -> ZoneLayer {
        ZoneLayer::new(polygons, margin_m, 1).expect("a valid layer")
    }

    fn marked(m: &Grid<bool>) -> Vec<(usize, usize)> {
        (0..m.data.len())
            .filter(|&i| m.data[i])
            .map(|i| (i % m.width, i / m.width))
            .collect()
    }

    /// Exact distance from `p` to segment `a -> b`.
    fn seg_dist(p: (f64, f64), a: [f64; 2], b: [f64; 2]) -> f64 {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dy * dy;
        let t = if l2 > 0.0 {
            (((p.0 - a[0]) * dx + (p.1 - a[1]) * dy) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (p.0 - a[0] - t * dx).hypot(p.1 - a[1] - t * dy)
    }

    fn inside(p: (f64, f64), poly: &[[f64; 2]]) -> bool {
        let mut c = false;
        for i in 0..poly.len() {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            if (a[1] <= p.1) != (b[1] <= p.1)
                && p.0 < a[0] + (p.1 - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            {
                c = !c;
            }
        }
        c
    }

    /// Distance from `p` to the polygon as a region: 0 inside.
    fn dist(p: (f64, f64), poly: &[[f64; 2]]) -> f64 {
        if inside(p, poly) {
            return 0.0;
        }
        (0..poly.len())
            .map(|i| seg_dist(p, poly[i], poly[(i + 1) % poly.len()]))
            .fold(f64::INFINITY, f64::min)
    }

    /// A triangle 0.01 m thick across one cell, missing its centre: the centre rule paints
    /// nothing, fail-closed paints that cell (and only the cells it touches).
    #[test]
    fn a_sliver_touching_one_cell_is_lethal() {
        let g = Grid::new(0.0, 0.0, 0.05, 20, 20, 0i8);
        // Inside cell (4, 4) (0.20..0.25), in its lower half: centre (0.225, 0.225) missed.
        let sliver = vec![[0.205, 0.205], [0.245, 0.205], [0.225, 0.215]];
        let m = layer(vec![sliver.clone()], 0.0).rasterise(&g);
        assert_eq!(marked(&m), vec![(4, 4)]);
        // Painted, it is an obstacle the costmap sees.
        let mut l = g.clone();
        layer(vec![sliver], 0.0).paint(&mut l);
        assert_eq!(l.at(4, 4), GRID_LOGIT_CLAMP);
        assert!(crate::cells::is_occupied(l.at(4, 4)));
        assert_eq!(l.data.iter().filter(|&&v| v != 0).count(), 1);
    }

    /// Every cell a dense sample of each edge lands in is marked (no gap in the walk), on an
    /// off-axis origin, at two resolutions, for edges at every slope including vertical and
    /// horizontal ones and one along a cell border.
    #[test]
    fn rasterisation_covers_every_cell_an_edge_crosses() {
        for res in [0.05, 0.13] {
            let g = Grid::new(-1.37, 0.41, res, 60, 50, 0i8);
            let polys = vec![
                vec![[-1.0, 0.9], [0.83, 1.07], [0.11, 3.9]],
                vec![[2.0, 1.0], [2.0, 2.0], [2.9, 2.0], [2.9, 1.0]],
                // A border of cells: y = origin + 10 cells.
                vec![
                    [-0.5, 0.41 + 10.0 * res],
                    [0.5, 0.41 + 10.0 * res],
                    [0.0, 0.41 + 14.3 * res],
                ],
                vec![[-1.2, 4.5], [-0.3, 0.6], [1.6, 4.2], [0.2, 2.7]],
            ];
            let m = layer(polys.clone(), 0.0).rasterise(&g);
            for p in &polys {
                for i in 0..p.len() {
                    let (a, b) = (p[i], p[(i + 1) % p.len()]);
                    for k in 0..=20_000 {
                        let t = k as f64 / 20_000.0;
                        let (x, y) = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]));
                        if let Some((ix, iy)) = g.cell_of(x, y) {
                            assert!(m.at(ix, iy), "res {res}: ({x}, {y}) cell {ix},{iy}");
                        }
                    }
                }
            }
        }
    }

    /// The margin takes in whole cells: at 0.10 m on 0.05 m cells, 2 either way of a one-cell
    /// zone along each axis, never 3; 0.07 m (1.4 cells) rounds up to 2 as well; 0 m none.
    #[test]
    fn the_margin_dilates_by_whole_cells() {
        let g = Grid::new(0.0, 0.0, 0.05, 21, 21, 0i8);
        // A sliver in cell (10, 10) only.
        let dot = vec![[0.51, 0.51], [0.54, 0.51], [0.52, 0.54]];
        let row = |m: &Grid<bool>| (0..21).filter(|&x| m.at(x, 10)).collect::<Vec<_>>();
        let col = |m: &Grid<bool>| (0..21).filter(|&y| m.at(10, y)).collect::<Vec<_>>();
        for margin in [DEFAULT_MARGIN_M, 0.07] {
            let m = layer(vec![dot.clone()], margin).rasterise(&g);
            assert_eq!(row(&m), (8..=12).collect::<Vec<_>>(), "margin {margin}");
            assert_eq!(col(&m), (8..=12).collect::<Vec<_>>(), "margin {margin}");
        }
        let m = layer(vec![dot.clone()], 0.0).rasterise(&g);
        assert_eq!(marked(&m), vec![(10, 10)]);
        // 0.10 m dilates past the 0.05 m one: a margin of 0 would not show here.
        let tight = layer(vec![dot.clone()], 0.05).rasterise(&g);
        assert_eq!(row(&tight), (9..=11).collect::<Vec<_>>());
    }

    /// The inflated zone, fail-closed and bounded: every point closer than the margin to a zone
    /// (or inside it) lies in a marked cell, and no marked cell's centre is farther than the
    /// margin plus one and a half cell diagonals from the zone. Random points, an off-axis origin, two
    /// resolutions, a margin that is not a whole number of cells.
    #[test]
    fn the_mask_covers_the_inflated_zone_and_little_more() {
        let poly = vec![
            [0.31, 0.42],
            [1.73, 0.6],
            [1.1, 1.17],
            [1.6, 2.1],
            [0.2, 1.4],
        ];
        let mut z = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            z = z
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (z >> 11) as f64 / (1u64 << 53) as f64
        };
        for (res, margin) in [(0.05, 0.10), (0.04, 0.13), (0.1, 0.07)] {
            let g = Grid::new(
                -0.33,
                -0.21,
                res,
                (2.8 / res) as usize,
                (3.0 / res) as usize,
                0i8,
            );
            let m = layer(vec![poly.clone()], margin).rasterise(&g);
            for _ in 0..200_000 {
                let p = (-0.3 + 2.4 * rnd(), -0.2 + 2.8 * rnd());
                if dist(p, &poly) < margin
                    && let Some((ix, iy)) = g.cell_of(p.0, p.1)
                {
                    assert!(m.at(ix, iy), "res {res} margin {margin}: {p:?} unmarked");
                }
            }
            // The far side of an edge cell, then half a cell to the marked one's centre.
            let diag = res * std::f64::consts::SQRT_2;
            for (ix, iy) in marked(&m) {
                let c = g.center(ix, iy);
                assert!(
                    dist(c, &poly) <= margin + 1.5 * diag + 1e-9,
                    "{ix},{iy} too far"
                );
            }
        }
    }

    /// A ring that crosses itself, or touches itself, or has a zero-length edge, is refused as
    /// a caller's own simplicity check would refuse it; its simple twin is not.
    #[test]
    fn a_self_intersecting_ring_is_refused() {
        let bow = vec![[0.2, 0.2], [1.8, 1.8], [1.8, 0.2], [0.2, 1.8]];
        assert_eq!(
            ZoneLayer::new(vec![tri(), bow], 0.1, 1),
            Err(ZoneError::NotSimple { zone: 1 })
        );
        let repeated = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let back = vec![[0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let pinched = vec![
            [0.0, 0.0],
            [2.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [0.0, 2.0],
            [1.0, 1.0],
        ];
        for p in [repeated, back, pinched] {
            assert_eq!(
                ZoneLayer::new(vec![p.clone()], 0.1, 1),
                Err(ZoneError::NotSimple { zone: 0 }),
                "{p:?}"
            );
        }
        let square = vec![[0.2, 0.2], [1.8, 0.2], [1.8, 1.8], [0.2, 1.8]];
        assert!(ZoneLayer::new(vec![square], 0.1, 1).is_ok());
    }

    fn tri() -> Vec<[f64; 2]> {
        vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    }

    /// Past the refusal (built unchecked), a bow-tie is still lethal along every edge, its
    /// centre point included, and nothing panics.
    #[test]
    fn a_self_intersecting_ring_is_still_fenced_fail_closed() {
        let g = Grid::new(0.0, 0.0, 0.05, 40, 40, 0i8);
        let bow = vec![[0.2, 0.2], [1.8, 1.8], [1.8, 0.2], [0.2, 1.8]];
        let m = ZoneLayer::unchecked(vec![bow], 0.0, 1)
            .unwrap()
            .rasterise(&g);
        let (ix, iy) = g.cell_of(1.0, 1.0).unwrap();
        assert!(m.at(ix, iy));
        for x in [0.3, 1.0, 1.7] {
            let (ix, iy) = g.cell_of(x, x).unwrap();
            assert!(m.at(ix, iy), "diagonal at {x}");
        }
    }

    /// A pentagram (built unchecked: it crosses itself) winds twice round its centre pentagon:
    /// the even-odd rule left that pentagon unpainted, the non-zero rule paints it. R 0.8 m
    /// round (1, 1), 0.05 m cells.
    #[test]
    fn a_pentagram_interior_is_painted() {
        let g = Grid::new(0.0, 0.0, 0.05, 40, 40, 0i8);
        let star: Vec<[f64; 2]> = (0..5)
            .map(|k| {
                let a = std::f64::consts::FRAC_PI_2 + 4.0 * std::f64::consts::PI * k as f64 / 5.0;
                [1.0 + 0.8 * a.cos(), 1.0 + 0.8 * a.sin()]
            })
            .collect();
        let m = ZoneLayer::unchecked(vec![star.clone()], 0.0, 1)
            .unwrap()
            .rasterise(&g);
        for iy in 0..40 {
            for ix in 0..40 {
                let (x, y) = g.center(ix, iy);
                if (x - 1.0).hypot(y - 1.0) < 0.2 {
                    assert!(m.at(ix, iy), "centre cell {ix},{iy} unpainted");
                }
            }
        }
        // And each point, outside the star, is not filled as if the hull were.
        let (ix, iy) = g.cell_of(1.0, 0.25).unwrap();
        assert!(!m.at(ix, iy));
        // Either winding paints the same.
        let mut rev = star;
        rev.reverse();
        let r = ZoneLayer::unchecked(vec![rev], 0.0, 1)
            .unwrap()
            .rasterise(&g);
        assert_eq!(r.data, m.data);
    }

    /// What the rasteriser cannot use is refused at construction, never painted as nothing.
    #[test]
    fn a_layer_it_cannot_rasterise_is_refused() {
        let tri = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        assert_eq!(
            ZoneLayer::new(vec![tri.clone(), vec![[0.0, 0.0], [1.0, 1.0]]], 0.1, 1),
            Err(ZoneError::TooFewVertices {
                zone: 1,
                vertices: 2
            })
        );
        for bad in [f64::NAN, f64::INFINITY, -2.0e6] {
            let mut p = tri.clone();
            p[2][0] = bad;
            assert_eq!(
                ZoneLayer::new(vec![p], 0.1, 1),
                Err(ZoneError::BadCoordinate { zone: 0 })
            );
        }
        for m in [-0.01, f64::NAN, 1.5] {
            assert!(matches!(
                ZoneLayer::new(vec![tri.clone()], m, 1),
                Err(ZoneError::BadMargin(_))
            ));
        }
        // The frozen caps (`MAX_ZONES`, `MAX_VERTICES`): 32.
        let ring = |n: usize| -> Vec<[f64; 2]> {
            (0..n)
                .map(|i| {
                    let a = i as f64 * std::f64::consts::TAU / n as f64;
                    [a.cos(), a.sin()]
                })
                .collect()
        };
        assert!(ZoneLayer::new(vec![ring(32); 32], 0.1, 1).is_ok());
        assert_eq!(
            ZoneLayer::new(vec![ring(32); 33], 0.1, 1),
            Err(ZoneError::TooManyZones(33))
        );
        assert_eq!(
            ZoneLayer::new(vec![tri.clone(), ring(33)], 0.1, 1),
            Err(ZoneError::TooManyVertices {
                zone: 1,
                vertices: 33
            })
        );
        let empty = ZoneLayer::new(vec![], DEFAULT_MARGIN_M, 7).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.revision(), 7);
    }

    /// A zone half off the grid paints only the cells on it, right up to the border, and its
    /// margin reaches in from an edge that is entirely off the grid.
    #[test]
    fn a_zone_partly_off_the_grid_is_clipped() {
        let g = Grid::new(0.0, 0.0, 0.05, 20, 20, 0i8);
        let half = vec![[-1.0, 0.3], [0.4, 0.3], [0.4, 0.6], [-1.0, 0.6]];
        let m = layer(vec![half], 0.0).rasterise(&g);
        assert!(m.at(0, 7) && m.at(7, 11) && m.at(8, 6));
        assert!(!m.at(9, 9) && !m.at(0, 13));
        // Entirely below the grid, 0.06 m under its bottom row: only the margin reaches in.
        let under = vec![[0.2, -0.5], [0.6, -0.5], [0.6, -0.06], [0.2, -0.06]];
        let m = layer(vec![under.clone()], DEFAULT_MARGIN_M).rasterise(&g);
        assert!(m.at(6, 0) && !m.at(6, 1), "the margin reaches row 0 only");
        assert!(marked(&layer(vec![under], 0.0).rasterise(&g)).is_empty());
    }

    /// A zone kilometres across, or kilometres away, costs only the grid: no allocation past the
    /// mask, and a mask of the grid's size, full or empty.
    #[test]
    fn a_huge_or_far_zone_is_bounded() {
        let g = Grid::new(-1.0, -1.0, 0.05, 40, 40, 0i8);
        let huge = vec![
            [-9.0e5, -9.0e5],
            [9.0e5, -9.0e5],
            [9.0e5, 9.0e5],
            [-9.0e5, 9.0e5],
        ];
        let m = layer(vec![huge.clone()], MAX_MARGIN_M).rasterise(&g);
        assert_eq!(m.data.len(), 1600);
        assert!(m.data.iter().all(|&z| z));
        let far = vec![
            [5.0e5, 5.0e5],
            [5.0e5 + 900.0, 5.0e5],
            [5.0e5, 5.0e5 + 900.0],
        ];
        let m = layer(vec![far], MAX_MARGIN_M).rasterise(&g);
        assert!(m.data.iter().all(|&z| !z));
        // A long thin edge that passes through: only the cells near it.
        let across = vec![[-9.0e5, 0.0], [9.0e5, 0.01], [9.0e5, 0.02]];
        let m = layer(vec![across], 0.0).rasterise(&g);
        assert!(marked(&m).len() <= 3 * 40);
        // A grid of no size, or no usable resolution, is all clear and does not panic.
        let none: Grid<i8> = Grid::new(0.0, 0.0, 0.05, 0, 0, 0);
        assert!(
            layer(vec![vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], 0.1)
                .rasterise(&none)
                .data
                .is_empty()
        );
    }

    /// The huge zone's cost: wall-clock, so ignored by default (`--release -- --ignored`).
    #[test]
    #[ignore]
    fn a_huge_zone_rasterises_in_under_200_ms() {
        let g = Grid::new(-1.0, -1.0, 0.05, 40, 40, 0i8);
        let huge = vec![
            [-9.0e5, -9.0e5],
            [9.0e5, -9.0e5],
            [9.0e5, 9.0e5],
            [-9.0e5, 9.0e5],
        ];
        let t = std::time::Instant::now();
        let m = layer(vec![huge], MAX_MARGIN_M).rasterise(&g);
        let e = t.elapsed();
        println!("huge zone on 40 x 40: {e:?}");
        assert!(m.data.iter().all(|&z| z));
        assert!(e < std::time::Duration::from_millis(200), "{e:?}");
    }

    /// A resolution the margin cannot be dilated on, or no usable resolution at all, fails
    /// closed: every cell marked, and painted.
    #[test]
    fn a_degenerate_resolution_fails_closed() {
        let z = layer(vec![tri()], MAX_MARGIN_M);
        // 1 m on 15 mm cells is 66.7 cells: past MAX_MARGIN_CELLS. 16 mm (62.5) is not.
        for res in [0.015, 1.0e-4, 0.0, -0.05, f64::NAN, f64::INFINITY] {
            let g = Grid::new(5.0, 5.0, res, 10, 10, 0i8);
            assert!(z.rasterise(&g).data.iter().all(|&v| v), "res {res}");
            let mut l = g.clone();
            z.paint(&mut l);
            assert!(l.data.iter().all(|&v| v == GRID_LOGIT_CLAMP), "res {res}");
        }
        let g = Grid::new(5.0, 5.0, 0.016, 10, 10, 0i8);
        assert!(z.rasterise(&g).data.iter().all(|&v| !v));
        // A small margin on fine cells is fine: 0.10 m on 2 mm cells is 50 cells.
        let g = Grid::new(5.0, 5.0, 0.002, 10, 10, 0i8);
        assert!(
            layer(vec![tri()], 0.1)
                .rasterise(&g)
                .data
                .iter()
                .all(|&v| !v)
        );
    }

    /// A mask repainted after a step that wrote free cells over it puts the zone back; a mask of
    /// another placement paints every cell.
    #[test]
    fn repaint_puts_a_cleared_zone_back_and_fails_closed_on_a_mismatch() {
        let g = Grid::new(0.0, 0.0, 0.05, 20, 20, -10i8);
        let z = layer(
            vec![vec![[0.3, 0.3], [0.6, 0.3], [0.6, 0.6], [0.3, 0.6]]],
            0.0,
        );
        let mut l = g.clone();
        let mask = z.paint(&mut l);
        let painted = l.clone();
        crate::costmap::mask_box(&mut l, [0.0, 0.0, 1.0, 1.0], crate::costmap::FREE_LOGIT);
        assert_ne!(l, painted);
        repaint(&mut l, &mask);
        let back: Vec<bool> = l.data.iter().map(|&v| v == GRID_LOGIT_CLAMP).collect();
        assert_eq!(back, mask.data);
        let other = Grid::new(0.05, 0.0, 0.05, 20, 20, false);
        let mut l = g.clone();
        repaint(&mut l, &other);
        assert!(l.data.iter().all(|&v| v == GRID_LOGIT_CLAMP));
    }

    /// Exact against each cell's square, for any padding: the padded nose (0.3507) on the margin
    /// cell spanning x 0.35..0.40 touches it though it covers no centre of it.
    #[test]
    fn a_box_touching_a_zone_cell_touches_the_zone() {
        let g = Grid::new(-2.0, -2.0, 0.05, 80, 80, 0i8);
        // A zone ahead of the base, its near edge at x 0.5, a cell border: the edge marks the
        // cells either side (x 0.45..0.55), the margin 2 more (from x 0.35).
        let ahead = vec![[0.5, -0.2], [0.9, -0.2], [0.9, 0.2], [0.5, 0.2]];
        let m = layer(vec![ahead.clone()], DEFAULT_MARGIN_M).rasterise(&g);
        assert!(!footprint_touches(&m, &REFERENCE_BOX, -0.0008, 0.0, 0.0));
        assert!(footprint_touches(&m, &REFERENCE_BOX, 0.0, 0.0, 0.0));
        assert!(!covers_marked_centre(&m, &REFERENCE_BOX, 0.0, 0.0, 0.0));
        assert!(footprint_touches(&m, &REFERENCE_BOX, 0.1, 0.0, 0.0));
        // Turned away, the same place is clear; a box off the mask is clear.
        assert!(!footprint_touches(
            &m,
            &REFERENCE_BOX,
            0.1,
            0.0,
            std::f64::consts::PI
        ));
        assert!(!footprint_touches(&m, &REFERENCE_BOX, 50.0, 0.0, 0.0));
        // Far off the grid the cell arithmetic does not overflow: clear, no panic.
        for far in [1.0e300, -1.0e300, f64::MAX] {
            assert!(!footprint_touches(&m, &REFERENCE_BOX, far, far, 0.0));
        }
        let _ = ahead;
    }

    /// A non-finite pose is fail-closed: touching, for the mask and for the layer.
    #[test]
    fn a_non_finite_pose_touches() {
        let g = Grid::new(-2.0, -2.0, 0.05, 80, 80, 0i8);
        let z = layer(vec![tri()], DEFAULT_MARGIN_M);
        let m = z.rasterise(&g);
        let empty = Grid::new(-2.0, -2.0, 0.05, 80, 80, false);
        for (x, y, t) in [
            (f64::NAN, 0.0, 0.0),
            (0.0, f64::INFINITY, 0.0),
            (-1.5, -1.5, f64::NAN),
        ] {
            assert!(footprint_touches(&empty, &REFERENCE_BOX, x, y, t));
            assert!(footprint_touches(&m, &REFERENCE_BOX, x, y, t));
            assert!(z.touches(&m, &REFERENCE_BOX, x, y, t));
        }
        assert!(!z.touches(&m, &REFERENCE_BOX, -1.5, -1.5, 0.0));
    }

    /// A zone past the grid's border: the mask cannot see it, the geometry can. A nose over it
    /// touches; the same pose turned away does not.
    #[test]
    fn a_nose_over_a_zone_past_the_grid_border_touches() {
        let g = Grid::new(-1.0, -1.0, 0.05, 40, 40, 0i8);
        // The grid ends at x 1.0; the zone starts at 1.05.
        let past = vec![[1.05, -0.3], [1.6, -0.3], [1.6, 0.3], [1.05, 0.3]];
        let z = layer(vec![past], DEFAULT_MARGIN_M);
        let m = z.rasterise(&g);
        assert!(marked(&m).is_empty() || marked(&m).iter().all(|c| c.0 >= 38));
        // The nose at 0.85 + 0.3507 = 1.2007: over the zone, off the grid.
        assert!(!footprint_touches(&m, &REFERENCE_BOX, 0.85, 0.0, 0.0) || m.at(39, 20));
        let off = Grid::new(-1.0, -1.0, 0.05, 40, 40, false);
        assert!(z.touches(&m, &REFERENCE_BOX, 0.85, 0.0, 0.0));
        assert!(z.bare().touches(&off, &REFERENCE_BOX, 0.85, 0.0, 0.0));
        // 0.10 m of margin from the geometry: the nose 0.09 m short of the zone touches the
        // inflated zone, 0.11 m short does not; the bare zone neither.
        let nose = |gap: f64| 1.05 - gap - 0.3507;
        assert!(z.touches(&off, &REFERENCE_BOX, nose(0.09), 0.0, 0.0));
        assert!(!z.touches(&off, &REFERENCE_BOX, nose(0.11), 0.0, 0.0));
        assert!(!z.bare().touches(&off, &REFERENCE_BOX, nose(0.09), 0.0, 0.0));
        // At x 0.8 facing it the nose is over it; turned away the rear edge (0.1107 m behind)
        // is at x 0.9107, 0.139 m short of it: clear of the margin.
        assert!(z.touches(&off, &REFERENCE_BOX, 0.8, 0.0, 0.0));
        assert!(!z.touches(&off, &REFERENCE_BOX, 0.8, 0.0, std::f64::consts::PI));
        assert!((z.distance_m(&REFERENCE_BOX, nose(0.2), 0.0, 0.0) - 0.2).abs() < 1e-9);
    }

    /// A circle footprint: exact against the cell's square (its nearest point), and against the
    /// polygon past the border.
    #[test]
    fn a_circle_touches_a_cell_its_rim_reaches() {
        let g = Grid::new(0.0, 0.0, 0.05, 20, 20, 0i8);
        // A sliver in cell (10, 10) only: the square 0.50..0.55.
        let dot = vec![[0.51, 0.51], [0.54, 0.51], [0.52, 0.54]];
        let z = layer(vec![dot], 0.0);
        let m = z.rasterise(&g);
        let c = Footprint::Circle { radius_m: 0.2 };
        // Centre 0.2 m left of the square's left side, level with it: the rim reaches it.
        assert!(footprint_touches(&m, &c, 0.30, 0.52, 0.0));
        assert!(!footprint_touches(&m, &c, 0.299, 0.52, 0.0));
        // Diagonal to the corner (0.5, 0.5): 0.2 m away touches, 0.201 m does not.
        let d = 0.2 / std::f64::consts::SQRT_2;
        assert!(footprint_touches(
            &m,
            &c,
            0.5 - d + 1e-12,
            0.5 - d + 1e-12,
            0.0
        ));
        assert!(!footprint_touches(
            &m,
            &c,
            0.5 - d - 0.001,
            0.5 - d - 0.001,
            0.0
        ));
        // The geometry: 0.01 m from the sliver's left vertex (0.51, 0.51) is the rim plus 0.01.
        assert!((z.distance_m(&c, 0.30, 0.51, 0.0) - 0.01).abs() < 1e-9);
    }

    /// 32 zones of 32 vertices on 400 x 400 cells in under a millisecond. Timing depends on the
    /// machine and its load: run it `--release -- --ignored`.
    #[test]
    #[ignore]
    fn rasterising_32_zones_of_32_vertices_on_400_by_400_takes_under_1_ms() {
        let g = Grid::new(-10.0, -10.0, 0.05, 400, 400, 0i8);
        let polys: Vec<Vec<[f64; 2]>> = (0..32)
            .map(|k| {
                let (cx, cy) = (-8.0 + 2.2 * (k % 8) as f64, -7.0 + 4.5 * (k / 8) as f64);
                (0..32)
                    .map(|i| {
                        let a = i as f64 * std::f64::consts::TAU / 32.0;
                        let r = if i % 2 == 0 { 1.0 } else { 0.6 };
                        [cx + r * a.cos(), cy + r * a.sin()]
                    })
                    .collect()
            })
            .collect();
        let l = layer(polys, DEFAULT_MARGIN_M);
        let mut best = std::time::Duration::MAX;
        let mut sum = std::time::Duration::ZERO;
        let runs = 200;
        let mut lethal = 0;
        for _ in 0..runs {
            let mut logits = g.clone();
            let t = std::time::Instant::now();
            let m = l.paint(&mut logits);
            let e = t.elapsed();
            lethal = m.data.iter().filter(|&&z| z).count();
            best = best.min(e);
            sum += e;
        }
        let mean = sum / runs;
        println!("32 x 32 zones, 400 x 400: best {best:?}, mean {mean:?}, {lethal} cells");
        assert!(mean < std::time::Duration::from_millis(1), "mean {mean:?}");
    }
}
