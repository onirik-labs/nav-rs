//! The text map an agent reads: one character per block of floor round the base.

use nav_core::cells::{GRID_UNKNOWN, is_occupied};
use nav_core::{Grid, Pose2};

/// Metres of floor per character.
pub const BLOCK_M: f64 = 0.25;

/// What is drawn over the map.
pub struct Overlay<'a> {
    pub robot: Pose2,
    pub goal: Option<Pose2>,
    pub path: &'a [(f64, f64)],
}

/// The square of side `2 * radius` metres centred on the robot, north up, as text: `#` occupied
/// (any cell of the block), `?` mostly unknown, `.` free, space off the map; `*` the path,
/// `G` the goal, `R` the robot.
pub fn summary(g: &Grid<i8>, ov: &Overlay, radius: f64) -> String {
    let n = (2.0 * radius / BLOCK_M).round() as usize;
    let (x0, y0) = (ov.robot.x_m - radius, ov.robot.y_m - radius);
    let mut rows = vec![vec![' '; n]; n];
    let mut count = [0usize; 3];
    let step = g.res.min(BLOCK_M);
    let samples = (BLOCK_M / step).ceil() as usize;
    for (r, row) in rows.iter_mut().enumerate() {
        for (c, ch) in row.iter_mut().enumerate() {
            // Rows run from the top: the first is the northmost block.
            let (bx, by) = (x0 + c as f64 * BLOCK_M, y0 + (n - 1 - r) as f64 * BLOCK_M);
            let (mut occupied, mut unknown, mut free) = (0, 0, 0);
            for sy in 0..samples {
                for sx in 0..samples {
                    match g.at_xy(bx + (sx as f64 + 0.5) * step, by + (sy as f64 + 0.5) * step) {
                        Some(v) if v == GRID_UNKNOWN => unknown += 1,
                        Some(v) if is_occupied(v) => occupied += 1,
                        Some(_) => free += 1,
                        None => {}
                    }
                }
            }
            let (block, bucket) = match (occupied, unknown, free) {
                (0, 0, 0) => (' ', None),
                (1.., ..) => ('#', Some(0)),
                (_, u, f) if u > f => ('?', Some(1)),
                _ => ('.', Some(2)),
            };
            *ch = block;
            if let Some(b) = bucket {
                count[b] += 1;
            }
        }
    }
    let mut put = |(x, y): (f64, f64), ch: char| {
        let (c, r) = ((x - x0) / BLOCK_M, (y - y0) / BLOCK_M);
        if (0.0..n as f64).contains(&c) && (0.0..n as f64).contains(&r) {
            rows[n - 1 - r as usize][c as usize] = ch;
        }
    };
    for seg in ov.path.windows(2) {
        let len = (seg[1].0 - seg[0].0).hypot(seg[1].1 - seg[0].1);
        let pieces = (len / (BLOCK_M / 2.0)).ceil().max(1.0) as usize;
        for i in 0..=pieces {
            let t = i as f64 / pieces as f64;
            put(
                (
                    seg[0].0 + t * (seg[1].0 - seg[0].0),
                    seg[0].1 + t * (seg[1].1 - seg[0].1),
                ),
                '*',
            );
        }
    }
    if let Some(goal) = ov.goal {
        put((goal.x_m, goal.y_m), 'G');
    }
    put((ov.robot.x_m, ov.robot.y_m), 'R');
    let picture: Vec<String> = rows.iter().map(|r| r.iter().collect()).collect();
    format!(
        "map x {:.2}..{:.2}, y {:.2}..{:.2} m, one character = {BLOCK_M} m, +x right, +y up; \
         robot ({:.2}, {:.2}) yaw {:.0} deg; blocks: {} occupied, {} unknown, {} free\n{}",
        x0,
        x0 + 2.0 * radius,
        y0,
        y0 + 2.0 * radius,
        ov.robot.x_m,
        ov.robot.y_m,
        ov.robot.theta_rad.to_degrees(),
        count[0],
        count[1],
        count[2],
        picture.join("\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nav_rs::sim::room;

    #[test]
    fn a_wall_goal_path_and_robot_are_drawn_north_up() {
        let g = room(4.0, 0.05, &[(0.5, -2.0, 0.6, 2.0)]);
        let robot = Pose2 {
            x_m: -1.0,
            y_m: 0.0,
            theta_rad: 0.0,
        };
        let goal = Pose2 {
            x_m: -1.0,
            y_m: 1.0,
            theta_rad: 0.0,
        };
        let text = summary(
            &g,
            &Overlay {
                robot,
                goal: Some(goal),
                path: &[(-1.0, 0.0), (-1.0, 1.0)],
            },
            2.0,
        );
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1 + 16);
        // The map is 4 m square: the crop's westmost metre (x -3..-2) is off it.
        assert!(lines[1].starts_with("    ."), "{}", lines[1]);
        let col = |l: &str, ch| l.find(ch).unwrap();
        let (g_row, r_row) = (
            lines.iter().position(|l| l.contains('G')).unwrap(),
            lines.iter().position(|l| l.contains('R')).unwrap(),
        );
        assert!(
            g_row < r_row,
            "the goal (y = 1) is above the robot:\n{text}"
        );
        assert_eq!(col(lines[g_row], 'G'), col(lines[r_row], 'R'));
        assert!(lines[r_row - 1].contains('*'));
        assert!(lines.iter().skip(1).all(|l| l.contains('#')), "{text}");
    }
}
