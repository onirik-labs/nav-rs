//! Speed zones: polygons with a top speed, applied by the guard.

use super::geometry::{bbox, inside, point_segment};
// Only the docs name it.
#[cfg(doc)]
use super::MAX_ZONES;
use super::{ZoneError, ZoneLayer};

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
