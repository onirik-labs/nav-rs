//! The maps a session can load: four synthetic rooms by name, a PGM image, or a JSON grid.
//!
//! Every loader ends in [`crate::explore::decode`], so a loaded map has the three cell classes
//! the costmap reads: unknown, occupied, observed free.

use std::path::Path;

use crate::explore::decode;
use crate::sim::room;
use crate::{Grid, Pose2};
use serde::Deserialize;

/// The names [`synthetic`] knows.
pub const SYNTHETIC: [&str; 4] = ["empty", "wall", "doorway", "rooms"];

/// A synthetic room and where the base starts in it: an 8 m square at 5 cm cells, the base at
/// `(-2, 0)` facing +x, except in `rooms`.
///
/// - `empty`: open floor.
/// - `wall`: a wall across the room at `x = 0`, no way round it.
/// - `doorway`: the same wall with a 1.4 m gap on the axis.
/// - `rooms`: two rooms joined by a 1.6 m doorway, a shelf along the right one, and four outer
///   walls; the base at `(-2.5, -2)` facing +y. The one whose walls run both ways, so a scan
///   can be matched against it.
pub fn synthetic(name: &str) -> Option<(Grid<i8>, Pose2)> {
    let at = |x_m, y_m, theta_rad| Pose2 {
        x_m,
        y_m,
        theta_rad,
    };
    let (walls, start): (&[_], _) = match name {
        "empty" => (&[], at(-2.0, 0.0, 0.0)),
        "wall" => (&[(-0.05, -4.0, 0.05, 4.0)], at(-2.0, 0.0, 0.0)),
        "doorway" => (
            &[(-0.05, -4.0, 0.05, -0.7), (-0.05, 0.7, 0.05, 4.0)],
            at(-2.0, 0.0, 0.0),
        ),
        "rooms" => (
            &[
                (-0.1, -4.0, 0.1, -1.2),
                (-0.1, 0.4, 0.1, 4.0),
                (0.1, 1.0, 2.2, 1.1),
                (-4.0, -4.0, 4.0, -3.9),
                (-4.0, 3.9, 4.0, 4.0),
                (-4.0, -4.0, -3.9, 4.0),
                (3.9, -4.0, 4.0, 4.0),
            ],
            at(-2.5, -2.0, std::f64::consts::FRAC_PI_2),
        ),
        _ => return None,
    };
    Some((room(8.0, 0.05, walls), start))
}

/// Where a loaded grid sits, for the formats that do not say.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub resolution_m: f64,
    /// The lower-left corner of cell `(0, 0)`.
    pub origin: (f64, f64),
}

/// A grid from `path`: a `.json` occupancy grid (`width`, `height`, `resolution`, `origin`, `data`) or a `.pgm` image placed by `placement`.
pub fn from_file(path: &Path, placement: Placement) -> Result<Grid<i8>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    match path.extension().and_then(|e| e.to_str()) {
        Some("json") => from_json(&bytes),
        Some("pgm") => from_pgm(&bytes, placement),
        _ => Err(format!("{}: expected a .pgm or .json file", path.display())),
    }
}

/// The JSON grid: an occupancy grid as ROS publishes it. `data` is row-major from the
/// lower-left cell: `-1` unknown, above 50 occupied, anything else free.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Json {
    width: u32,
    height: u32,
    resolution: f64,
    origin: [f64; 2],
    data: Vec<i8>,
}

fn from_json(bytes: &[u8]) -> Result<Grid<i8>, String> {
    let j: Json = serde_json::from_slice(bytes).map_err(|e| format!("bad grid JSON: {e}"))?;
    decode_at(
        j.width,
        j.height,
        j.resolution,
        (j.origin[0], j.origin[1]),
        &j.data,
    )
}

/// [`decode`] with the resolution kept as given: the decoder takes ROS's `f32`, and 0.005 m
/// narrowed to `f32` is under the finest cell a session takes.
fn decode_at(
    w: u32,
    h: u32,
    res: f64,
    origin: (f64, f64),
    data: &[i8],
) -> Result<Grid<i8>, String> {
    let mut grid = decode(w, h, res as f32, origin, data)?;
    grid.res = res;
    Ok(grid)
}

/// A P2 or P5 image read as `map_server` reads one: dark is occupied (darker than 0.35 of white),
/// light is free (lighter than 0.75), the grey between is unknown. The first row is the top.
fn from_pgm(bytes: &[u8], placement: Placement) -> Result<Grid<i8>, String> {
    let mut at = 0;
    let mut token = || -> Result<String, String> {
        loop {
            while bytes.get(at).is_some_and(u8::is_ascii_whitespace) {
                at += 1;
            }
            if bytes.get(at) != Some(&b'#') {
                break;
            }
            while bytes.get(at).is_some_and(|&b| b != b'\n') {
                at += 1;
            }
        }
        let start = at;
        while bytes.get(at).is_some_and(|b| !b.is_ascii_whitespace()) {
            at += 1;
        }
        (at > start)
            .then(|| String::from_utf8_lossy(&bytes[start..at]).into_owned())
            .ok_or_else(|| "truncated PGM header".to_string())
    };
    let magic = token()?;
    let mut number = |what: &str| -> Result<usize, String> {
        token()?.parse().map_err(|_| format!("bad PGM {what}"))
    };
    let (w, h, maxval) = (number("width")?, number("height")?, number("maxval")?);
    // Checked before anything is allocated: the header is the file's word, not the raster's.
    if w.checked_mul(h)
        .is_none_or(|n| n > crate::mcp::backend::MAX_CELLS)
    {
        return Err(format!(
            "PGM {w}x{h}: a map has at most {} cells",
            crate::mcp::backend::MAX_CELLS
        ));
    }
    if !(1..=255).contains(&maxval) {
        return Err(format!("PGM maxval {maxval} is not 1..=255"));
    }
    let pixels: Vec<usize> = match magic.as_str() {
        // One whitespace byte follows the maxval, then the raster.
        "P5" => bytes
            .get(at + 1..)
            .ok_or("truncated PGM raster")?
            .iter()
            .map(|&b| usize::from(b))
            .collect(),
        "P2" => {
            let mut v = Vec::with_capacity(w * h);
            while let Ok(t) = token() {
                v.push(t.parse().map_err(|_| "bad PGM pixel".to_string())?);
            }
            v
        }
        m => return Err(format!("PGM magic {m:?} is not P2 or P5")),
    };
    if w == 0 || h == 0 || pixels.len() < w * h {
        return Err(format!("PGM {w}x{h} with {} pixels", pixels.len()));
    }
    let data: Vec<i8> = (0..w * h)
        .map(|i| {
            // Flip: the image's first row is the grid's last.
            let v = pixels[(h - 1 - i / w) * w + i % w] as f64 / maxval as f64;
            match v {
                v if v < 0.35 => 100,
                v if v > 0.75 => 0,
                _ => -1,
            }
        })
        .collect();
    decode_at(
        w as u32,
        h as u32,
        placement.resolution_m,
        placement.origin,
        &data,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cells::GRID_UNKNOWN;
    use crate::explore::{FREE_CELL as FREE, OCCUPIED_CELL as OCCUPIED};

    const PLACE: Placement = Placement {
        resolution_m: 0.5,
        origin: (1.0, 2.0),
    };

    #[test]
    fn the_synthetic_rooms_load_by_name_and_only_those() {
        for name in SYNTHETIC {
            assert!(synthetic(name).is_some(), "{name}");
        }
        assert!(synthetic("nowhere").is_none());
        let (wall, start) = synthetic("wall").unwrap();
        assert_eq!(wall.at_xy(0.0, 0.0), Some(crate::sim::WALL_LOGIT));
        assert_eq!(
            wall.at_xy(start.x_m, start.y_m),
            Some(crate::sim::FLOOR_LOGIT)
        );
        let (door, _) = synthetic("doorway").unwrap();
        assert_eq!(door.at_xy(0.0, 0.0), Some(crate::sim::FLOOR_LOGIT));
    }

    #[test]
    fn a_pgm_is_flipped_thresholded_and_placed() {
        // Top row: black, grey. Bottom row: white, white.
        let g = from_pgm(b"P2\n# a comment\n2 2\n255\n0 128\n255 255\n", PLACE).unwrap();
        assert_eq!((g.width, g.height, g.res), (2, 2, 0.5));
        assert_eq!((g.origin_x, g.origin_y), (1.0, 2.0));
        assert_eq!(g.data, [FREE, FREE, OCCUPIED, GRID_UNKNOWN]);
        let mut p5 = b"P5\n2 2\n255\n".to_vec();
        p5.extend([0, 128, 255, 255]);
        assert_eq!(from_pgm(&p5, PLACE).unwrap(), g);
    }

    /// Narrowed to `f32` on the way through the decoder, 0.005 m would come out under the finest
    /// cell a session takes.
    #[test]
    fn a_resolution_is_kept_as_given() {
        let fine = Placement {
            resolution_m: 0.005,
            origin: (0.0, 0.0),
        };
        let pgm = from_pgm(b"P2\n1 1\n255\n255\n", fine).unwrap();
        let json = br#"{"width":1,"height":1,"resolution":0.005,"origin":[0,0],"data":[0]}"#;
        for g in [pgm, from_json(json).unwrap()] {
            assert_eq!(g.res, 0.005);
            assert!(g.res >= crate::mcp::backend::MIN_RES_M);
        }
    }

    #[test]
    fn a_json_grid_is_decoded_and_a_malformed_one_refused() {
        let ok = br#"{"width":2,"height":1,"resolution":0.1,"origin":[0,0],"data":[-1,100]}"#;
        assert_eq!(from_json(ok).unwrap().data, [GRID_UNKNOWN, OCCUPIED]);
        let short = br#"{"width":2,"height":2,"resolution":0.1,"origin":[0,0],"data":[0]}"#;
        assert!(from_json(short).unwrap_err().contains("malformed grid"));
        assert!(from_json(b"{}").is_err());
        assert!(from_pgm(b"P6\n1 1\n255\n\0\0\0", PLACE).is_err());
        assert!(from_pgm(b"P5\n4 4\n255\n\0", PLACE).is_err());
    }

    /// A header's size is refused before anything is allocated for it: one whose product
    /// overflows, and one past the cell cap.
    #[test]
    fn a_pgm_header_past_the_cell_cap_is_refused_before_allocating() {
        let huge = format!("P2\n{} 2\n255\n0 0\n", usize::MAX / 2 + 1);
        assert!(
            from_pgm(huge.as_bytes(), PLACE)
                .unwrap_err()
                .contains("at most")
        );
        assert!(
            from_pgm(b"P2\n100000 100000\n255\n0\n", PLACE)
                .unwrap_err()
                .contains("at most")
        );
    }
}
