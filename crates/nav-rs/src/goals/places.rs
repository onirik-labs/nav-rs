//! Named poses: `dock`, `desk`, ... A goal an agent or an operator names instead of giving
//! coordinates. Pure data; reading and writing a file of them is the caller's.

use std::fmt;

use crate::Pose2;

/// A pose with a name. The heading is in degrees, as people write it.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Place {
    pub name: String,
    pub x_m: f64,
    pub y_m: f64,
    pub yaw_deg: f64,
}

impl Place {
    /// The pose, its heading wrapped to `(-pi, pi]`.
    pub fn pose(&self) -> Pose2 {
        Pose2 {
            x_m: self.x_m,
            y_m: self.y_m,
            theta_rad: crate::wrap(self.yaw_deg.to_radians()),
        }
    }

    /// `pose` under `name`.
    pub fn at(name: &str, pose: Pose2) -> Place {
        Place {
            name: name.to_string(),
            x_m: pose.x_m,
            y_m: pose.y_m,
            yaw_deg: pose.theta_rad.to_degrees(),
        }
    }
}

/// Why a set of places is refused.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum PlaceError {
    /// The place at `index` has a name that is empty or only spaces.
    BlankName { index: usize },
    /// Two places share a name, case and outer spaces ignored.
    Duplicate { name: String },
    /// A coordinate or the heading of the place is not finite.
    NotFinite { name: String },
}

impl fmt::Display for PlaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlankName { index } => write!(f, "place {index} has a blank name"),
            Self::Duplicate { name } => write!(f, "two places are named {name:?}"),
            Self::NotFinite { name } => write!(f, "place {name:?} has a value that is not finite"),
        }
    }
}

impl std::error::Error for PlaceError {}

/// Places with unique names, in the order given. Names are stored trimmed; looking one up
/// ignores case and outer spaces.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "Vec<Place>", into = "Vec<Place>"))]
pub struct Places {
    places: Vec<Place>,
}

/// The name as stored and as compared.
fn key(name: &str) -> String {
    name.trim().to_lowercase()
}

/// `place` with its name trimmed, or why it cannot be held.
fn checked(mut place: Place, index: usize) -> Result<Place, PlaceError> {
    place.name = place.name.trim().to_string();
    if place.name.is_empty() {
        return Err(PlaceError::BlankName { index });
    }
    if !(place.x_m.is_finite() && place.y_m.is_finite() && place.yaw_deg.is_finite()) {
        return Err(PlaceError::NotFinite { name: place.name });
    }
    Ok(place)
}

impl Places {
    /// Names trimmed; refused when one is blank, two share a name ignoring case, or a value is
    /// not finite.
    pub fn new(places: Vec<Place>) -> Result<Self, PlaceError> {
        let mut out: Vec<Place> = Vec::with_capacity(places.len());
        for (index, place) in places.into_iter().enumerate() {
            let place = checked(place, index)?;
            if out.iter().any(|p| key(&p.name) == key(&place.name)) {
                return Err(PlaceError::Duplicate { name: place.name });
            }
            out.push(place);
        }
        Ok(Self { places: out })
    }

    pub fn as_slice(&self) -> &[Place] {
        &self.places
    }

    pub fn names(&self) -> Vec<&str> {
        self.places.iter().map(|p| p.name.as_str()).collect()
    }

    /// The place named `name`, case and outer spaces ignored.
    pub fn find(&self, name: &str) -> Option<&Place> {
        let k = key(name);
        self.places.iter().find(|p| key(&p.name) == k)
    }

    /// Add `place`, or replace the one of its name (case ignored) where it stands.
    pub fn set(&mut self, place: Place) -> Result<(), PlaceError> {
        let place = checked(place, self.places.len())?;
        let k = key(&place.name);
        match self.places.iter_mut().find(|p| key(&p.name) == k) {
            Some(slot) => *slot = place,
            None => self.places.push(place),
        }
        Ok(())
    }

    /// Remove the place named `name`; whether there was one.
    pub fn remove(&mut self, name: &str) -> bool {
        let k = key(name);
        let before = self.places.len();
        self.places.retain(|p| key(&p.name) != k);
        self.places.len() != before
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    pub fn is_empty(&self) -> bool {
        self.places.is_empty()
    }
}

impl TryFrom<Vec<Place>> for Places {
    type Error = PlaceError;

    fn try_from(places: Vec<Place>) -> Result<Self, PlaceError> {
        Places::new(places)
    }
}

impl From<Places> for Vec<Place> {
    fn from(p: Places) -> Self {
        p.places
    }
}
