//! The one palette every asset is drawn in: 32 entries, indexed by the constants below.

/// Transparent in delta frames; never drawn.
pub const CLEAR: u8 = 0;
/// Cost 0.
pub const FLOOR: u8 = 1;
/// Costs 1 to 252 in six bands, lightest first.
pub const COST_1: u8 = 2;
pub const INSCRIBED: u8 = 8;
/// Cost 254; an occupied logit cell.
pub const WALL: u8 = 9;
/// Cost 255; an unknown logit cell; off the grid.
pub const UNKNOWN: u8 = 10;
pub const PLAN: u8 = 11;
pub const ROLLOUT: u8 = 12;
pub const ROLLOUT_HIT: u8 = 13;
pub const BEST: u8 = 14;
pub const TRAIL: u8 = 15;
pub const ADMIT: u8 = 16;
pub const SLOWED: u8 = 17;
pub const STOPPED: u8 = 18;
pub const GOAL: u8 = 19;
pub const GHOST: u8 = 20;
pub const ZONE: u8 = 21;
pub const ZONE_EDGE: u8 = 22;
pub const FRONTIER: u8 = 23;
pub const RING: u8 = 24;
pub const INK: u8 = 25;
pub const GUTTER: u8 = 26;

/// The colours, `[r, g, b]`, in index order; 27 to 31 pad the table to a power of two.
pub const PALETTE: [[u8; 3]; 32] = [
    [0x00, 0x00, 0x00], // CLEAR
    [0xF7, 0xF5, 0xF0], // FLOOR
    [0xF0, 0xEC, 0xE3], // COST_1
    [0xE8, 0xE0, 0xD2], // COST_2
    [0xDF, 0xD3, 0xBF], // COST_3
    [0xD6, 0xC6, 0xAC], // COST_4
    [0xCD, 0xB9, 0x99], // COST_5
    [0xC4, 0xAC, 0x86], // COST_6
    [0xB9, 0x8F, 0x5E], // INSCRIBED
    [0x2B, 0x2B, 0x2B], // WALL
    [0x9A, 0xA3, 0xAD], // UNKNOWN
    [0x1F, 0x6F, 0xEB], // PLAN
    [0x9C, 0xC4, 0xF5], // ROLLOUT
    [0xF2, 0xB8, 0xB5], // ROLLOUT_HIT
    [0x0B, 0x8A, 0x5B], // BEST
    [0x6B, 0x72, 0x80], // TRAIL
    [0x1A, 0x7F, 0x37], // ADMIT
    [0xD4, 0xA0, 0x17], // SLOWED
    [0xD1, 0x24, 0x2F], // STOPPED
    [0x82, 0x50, 0xDF], // GOAL
    [0xE8, 0xA0, 0xA6], // GHOST
    [0xF5, 0xC2, 0xC7], // ZONE
    [0xB4, 0x23, 0x2C], // ZONE_EDGE
    [0xE3, 0x62, 0x09], // FRONTIER
    [0xB8, 0xC0, 0xCC], // RING
    [0x24, 0x29, 0x2F], // INK
    [0xFF, 0xFF, 0xFF], // GUTTER
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
];

/// The palette band of a cost cell.
pub fn shade(cost: u8) -> u8 {
    match cost {
        0 => FLOOR,
        1..=41 => COST_1,
        42..=83 => COST_1 + 1,
        84..=125 => COST_1 + 2,
        126..=167 => COST_1 + 3,
        168..=209 => COST_1 + 4,
        210..=252 => COST_1 + 5,
        253 => INSCRIBED,
        254 => WALL,
        255 => UNKNOWN,
    }
}
