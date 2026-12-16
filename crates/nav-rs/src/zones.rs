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

mod geometry;
mod raster;
mod speed;
#[cfg(test)]
mod tests;

use std::fmt;

// Only the docs and the tests name it.
#[cfg(any(doc, test))]
use crate::cells::GRID_LOGIT_CLAMP;

use crate::Grid;
use crate::footprint::Footprint;

use geometry::{bbox, footprint_poly_distance, is_simple};
pub(crate) use raster::{clip_t, covers_marked_centre};
use raster::{disc, edge, fill};
pub use raster::{footprint_touches, repaint};
pub use speed::{MIN_SPEED_LIMIT_MPS, SpeedZone, SpeedZones};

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
