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

/// A hull keeps out of a zone with the box round it, cut corners and all.
#[test]
fn a_hull_touches_a_zone_where_its_box_does() {
    use crate::footprint::TEST_HULL;
    let g = Grid::new(-2.0, -2.0, 0.05, 80, 80, 0i8);
    let z = layer(vec![tri()], DEFAULT_MARGIN_M);
    let m = z.rasterise(&g);
    let (hull, boxed) = (TEST_HULL, TEST_HULL.boxed());
    let mut touched = 0;
    for k in 0..600 {
        let k = f64::from(k);
        let (x, y, th) = (
            -1.5 + 0.12 * (k % 25.0),
            -1.5 + 0.12 * (k / 25.0).floor(),
            0.7 * k,
        );
        let touches = footprint_touches(&m, &hull, x, y, th);
        assert_eq!(touches, footprint_touches(&m, &boxed, x, y, th));
        assert_eq!(
            z.touches(&m, &hull, x, y, th),
            z.touches(&m, &boxed, x, y, th)
        );
        assert_eq!(
            z.distance_m(&hull, x, y, th),
            z.distance_m(&boxed, x, y, th)
        );
        touched += usize::from(touches);
    }
    assert!((50..550).contains(&touched), "{touched}");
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
