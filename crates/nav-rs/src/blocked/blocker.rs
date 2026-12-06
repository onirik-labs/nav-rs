//! What blocks the path: the first stretch of the remaining path the footprint cannot pass, the
//! lethal cells there as one cluster, and the labelled object that cluster is, if any. Plus what
//! an object of that class and size affords (pushed, picked up, a person).

use crate::Grid;
use crate::costmap::LETHAL;
use crate::footprint::Footprint;
use crate::planner::first_blocked;

/// The biggest object an arm carries clear of the base, m. A placeholder: set it for the arm in
/// use.
pub const GRASP_MAX_M: f32 = 0.30;
/// An unlabelled object up to this size is taken as movable (a box a base can nudge), m.
pub const MOVABLE_MAX_M: f32 = 0.6;
/// Cells a blocker's cluster may grow to: a wall the path runs into is not one object.
const MAX_CLUSTER_CELLS: usize = 4000;
/// How far from the blocked path sample the lethal cell behind it is looked for, m.
const FIND_REACH_M: f64 = 1.0;

/// A labelled object as a perception layer reports it, in `odom`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Obj {
    pub id: u32,
    /// COCO-91 (person 1); 0 an object with no class.
    pub class_id: u8,
    pub center_m: [f64; 3],
    pub size_m: [f64; 3],
}

impl Obj {
    /// The floor footprint `[x0, y0, x1, y1]`.
    pub fn aabb(&self) -> [f64; 4] {
        let (hx, hy) = (self.size_m[0] / 2.0, self.size_m[1] / 2.0);
        [
            self.center_m[0] - hx,
            self.center_m[1] - hy,
            self.center_m[0] + hx,
            self.center_m[1] + hy,
        ]
    }
}

/// The blocked stretch of path: its lethal cluster and what it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blocker {
    /// The cluster's cell-centre bounds `[x0, y0, x1, y1]`, m.
    pub cluster_bbox: [f64; 4],
    pub centroid: (f64, f64),
    /// From the robot's centre to the cluster's nearest cell centre, m.
    pub dist_m: f64,
    pub object: Option<Obj>,
}

/// What an object can be done with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affordance {
    pub person: bool,
    pub movable: bool,
    pub graspable: bool,
    pub label: &'static str,
}

impl Affordance {
    /// `person`, `movable`, `immovable`, or `unknown` for an object with no class.
    pub fn kind(&self, class_id: u8) -> &'static str {
        if self.person {
            "person"
        } else if class_id == 0 {
            "unknown"
        } else if self.movable {
            "movable"
        } else {
            "immovable"
        }
    }
}

/// The classes `affordance` knows, as (COCO class id, COCO name) pairs: a detector feeding it must
/// use the same ids. Plain data, so this crate depends on no detector.
pub const LABELS: [(u8, &str); 12] = [
    (1, "person"),
    (27, "backpack"),
    (31, "handbag"),
    (33, "suitcase"),
    (37, "sports ball"),
    (44, "bottle"),
    (47, "cup"),
    (51, "bowl"),
    (62, "chair"),
    (63, "couch"),
    (67, "dining table"),
    (82, "refrigerator"),
];

/// What a COCO-91 `class_id` of extent `size_m` affords. A class not in [`LABELS`] is judged by
/// size, as an unlabelled one: a label nobody tabled is not a licence to push.
pub fn affordance(class_id: u8, size_m: [f32; 3]) -> Affordance {
    let biggest = size_m.iter().copied().fold(0.0f32, f32::max);
    let label = LABELS
        .iter()
        .find(|(c, _)| *c == class_id)
        .map_or("unknown object", |(_, n)| *n);
    match class_id {
        1 => Affordance {
            person: true,
            movable: false,
            graspable: false,
            label,
        },
        62 | 63 | 67 | 82 => Affordance {
            person: false,
            movable: false,
            graspable: false,
            label,
        },
        27 | 31 | 33 | 37 | 44 | 47 | 51 => Affordance {
            person: false,
            movable: true,
            graspable: biggest <= GRASP_MAX_M,
            label,
        },
        _ => Affordance {
            person: false,
            movable: biggest <= MOVABLE_MAX_M,
            graspable: biggest <= GRASP_MAX_M,
            label,
        },
    }
}

/// The lethal cell nearest `q` within [`FIND_REACH_M`].
fn nearest_lethal_cell(cost: &Grid<u8>, q: (f64, f64)) -> Option<(usize, usize)> {
    let r = (FIND_REACH_M / cost.res).ceil() as isize;
    let (cx, cy) = (
        ((q.0 - cost.origin_x) / cost.res).floor() as isize,
        ((q.1 - cost.origin_y) / cost.res).floor() as isize,
    );
    let mut best: Option<(f64, usize, usize)> = None;
    for iy in (cy - r).max(0)..(cy + r + 1).min(cost.height as isize) {
        for ix in (cx - r).max(0)..(cx + r + 1).min(cost.width as isize) {
            let (ix, iy) = (ix as usize, iy as usize);
            if cost.at(ix, iy) != LETHAL {
                continue;
            }
            let (px, py) = cost.center(ix, iy);
            let d = (px - q.0).hypot(py - q.1);
            if d <= FIND_REACH_M && best.is_none_or(|(bd, ..)| d < bd) {
                best = Some((d, ix, iy));
            }
        }
    }
    best.map(|(_, x, y)| (x, y))
}

/// Overlap area of two `[x0, y0, x1, y1]` boxes, 0 when apart.
fn overlap(a: [f64; 4], b: [f64; 4]) -> f64 {
    let w = a[2].min(b[2]) - a[0].max(b[0]);
    let h = a[3].min(b[3]) - a[1].max(b[1]);
    if w > 0.0 && h > 0.0 { w * h } else { 0.0 }
}

/// What blocks `remaining` (the followed path from the robot on) on `cost`, if anything: the
/// lethal cells around the first blocked sample flooded into one cluster (8-connected, capped),
/// and the object in `objects` whose footprint overlaps the cluster most. With no lethal cell in
/// reach (inflated from just past the crop's edge: a door jamb mapped late) the blocked point
/// itself stands in, unlabelled.
pub fn find_blocker(
    remaining: &[(f64, f64)],
    cost: &Grid<u8>,
    footprint: &Footprint,
    objects: &[Obj],
    pose: (f64, f64),
) -> Option<Blocker> {
    // The path check's own walk, so the blocker named is the one the path check stopped for.
    let q = first_blocked(remaining, cost, footprint)?;
    Some(blocker_at(q, cost, objects, pose))
}

/// The blocker around `q`, as [`find_blocker`] builds it from its first blocked sample: the
/// lethal cluster nearest `q` and the object it overlaps most, else `q` itself, unlabelled.
pub fn blocker_at(q: (f64, f64), cost: &Grid<u8>, objects: &[Obj], pose: (f64, f64)) -> Blocker {
    let Some(seed) = nearest_lethal_cell(cost, q) else {
        return Blocker {
            cluster_bbox: [q.0, q.1, q.0, q.1],
            centroid: q,
            dist_m: (q.0 - pose.0).hypot(q.1 - pose.1),
            object: None,
        };
    };
    let w = cost.width;
    let mut seen = vec![false; w * cost.height];
    let mut stack = vec![seed];
    seen[seed.1 * w + seed.0] = true;
    let mut cells = Vec::new();
    while let Some((x, y)) = stack.pop() {
        cells.push((x, y));
        if cells.len() >= MAX_CLUSTER_CELLS {
            break;
        }
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= cost.height as isize {
                    continue;
                }
                let (nx, ny) = (nx as usize, ny as usize);
                if !seen[ny * w + nx] && cost.at(nx, ny) == LETHAL {
                    seen[ny * w + nx] = true;
                    stack.push((nx, ny));
                }
            }
        }
    }
    let mut bbox = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    let (mut sx, mut sy, mut dist) = (0.0, 0.0, f64::MAX);
    for &(x, y) in &cells {
        let (px, py) = cost.center(x, y);
        bbox = [
            bbox[0].min(px),
            bbox[1].min(py),
            bbox[2].max(px),
            bbox[3].max(py),
        ];
        (sx, sy) = (sx + px, sy + py);
        dist = dist.min((px - pose.0).hypot(py - pose.1));
    }
    let n = cells.len() as f64;
    // Cell centres to cell edges, so a one-cell cluster still has an area to overlap.
    let h = cost.res / 2.0;
    let edges = [bbox[0] - h, bbox[1] - h, bbox[2] + h, bbox[3] + h];
    let object = objects
        .iter()
        .map(|o| (overlap(o.aabb(), edges), o))
        .filter(|(a, _)| *a > 0.0)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, o)| *o);
    Blocker {
        cluster_bbox: bbox,
        centroid: (sx / n, sy / n),
        dist_m: dist,
        object,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::costmap::{CostParams, costmap};
    use crate::test_support::{OCC, SEEN_FREE};

    /// 6 x 3 m of seen-free floor at 0.05 m, origin (0, 0).
    fn floor() -> Grid<i8> {
        Grid::new(0.0, 0.0, 0.05, 120, 60, SEEN_FREE)
    }

    fn params() -> CostParams {
        CostParams {
            footprint: Footprint::Circle { radius_m: 0.2 },
            inflation_radius_m: 0.4,
            ..Default::default()
        }
    }

    fn block(g: &mut Grid<i8>, x0: f64, y0: f64, x1: f64, y1: f64) {
        crate::costmap::mask_box(g, [x0, y0, x1, y1], OCC);
    }

    #[test]
    fn the_cluster_on_the_path_is_found_and_matched_to_its_object() {
        let mut g = floor();
        // A 0.4 m box across the path at x 2.0..2.4, and a second one off the path.
        block(&mut g, 2.0, 1.3, 2.4, 1.7);
        block(&mut g, 4.0, 0.2, 4.4, 0.6);
        let c = costmap(&g, &params());
        let objects = [
            Obj {
                id: 9,
                class_id: 0,
                center_m: [4.2, 0.4, 0.25],
                size_m: [0.4, 0.4, 0.5],
            },
            Obj {
                id: 3,
                class_id: 0,
                center_m: [2.2, 1.5, 0.25],
                size_m: [0.4, 0.4, 0.5],
            },
        ];
        let path = [(0.5, 1.5), (5.5, 1.5)];
        let b =
            find_blocker(&path, &c, &Footprint::default(), &objects, (0.5, 1.5)).expect("blocked");
        assert_eq!(b.object.map(|o| o.id), Some(3));
        // Cell centres of the box: 2.025..2.375 by 1.325..1.675.
        assert!((b.cluster_bbox[0] - 2.025).abs() < 1e-9, "{b:?}");
        assert!((b.cluster_bbox[2] - 2.375).abs() < 1e-9, "{b:?}");
        assert!((b.centroid.0 - 2.2).abs() < 1e-9 && (b.centroid.1 - 1.5).abs() < 1e-9);
        assert!((b.dist_m - (2.025 - 0.5)).abs() < 0.03, "{}", b.dist_m);
        // A clear path has no blocker; an unlabelled cluster has no object.
        assert!(
            find_blocker(
                &[(0.5, 0.2), (1.5, 0.2)],
                &c,
                &Footprint::default(),
                &objects,
                (0.5, 0.2)
            )
            .is_none()
        );
        let b = find_blocker(&path, &c, &Footprint::default(), &objects[..1], (0.5, 1.5)).unwrap();
        assert_eq!(b.object, None);
    }

    /// A wall just past the grid's edge inflates into it with no lethal cell inside: the blocked
    /// point stands in, so the report still says where and how far.
    #[test]
    fn a_block_inflated_from_past_the_edge_is_the_blocked_point() {
        let c = costmap(&floor(), &params());
        let mut c = c.clone();
        // Inscribed cells along the top edge, as an obstacle just above the grid would leave.
        for x in 0..c.width {
            for y in 55..60 {
                c.data[y * c.width + x] = crate::costmap::INSCRIBED;
            }
        }
        let b = find_blocker(
            &[(0.5, 1.5), (0.5, 3.5)],
            &c,
            &Footprint::default(),
            &[],
            (0.5, 1.5),
        )
        .expect("blocked");
        assert_eq!(b.object, None);
        assert!((b.centroid.1 - 2.75).abs() < 0.02, "{b:?}");
        assert!((b.dist_m - 1.25).abs() < 0.02, "{b:?}");
    }

    #[test]
    fn the_affordance_table_reads_class_then_size() {
        let p = affordance(1, [0.4, 0.4, 1.7]);
        assert!(p.person && !p.movable && !p.graspable);
        assert_eq!((p.label, p.kind(1)), ("person", "person"));
        let chair = affordance(62, [0.45, 0.45, 0.9]);
        assert!(!chair.movable && !chair.graspable);
        assert_eq!(chair.kind(62), "immovable");
        let bag = affordance(27, [0.25, 0.25, 0.25]);
        assert!(bag.movable && bag.graspable);
        assert!(!affordance(33, [0.7, 0.4, 0.5]).graspable, "a big suitcase");
        // Unlabelled: by size alone.
        let light = affordance(0, [0.35, 0.35, 0.35]);
        assert!(light.movable && !light.graspable);
        assert_eq!((light.label, light.kind(0)), ("unknown object", "unknown"));
        assert!(!affordance(0, [0.7, 0.5, 0.5]).movable);
        assert!(affordance(0, [0.2, 0.2, 0.2]).graspable);
        // A class nobody tabled is judged by size, not trusted by name.
        assert!(!affordance(5, [2.0, 1.0, 1.0]).movable);
    }
}
