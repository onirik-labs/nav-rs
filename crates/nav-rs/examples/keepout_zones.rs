//! Keep-out zones on a plan: a room split by a wall with two doors, planned five times with
//! `plan_with_zones`. No zone takes the near door; a zone on it sends the plan through the far
//! door; zones on both doors, on the goal or on the start are refusals, each with its own
//! `PlanError`. A zone is a polygon inflated by a margin, and is never snapped out of: a goal in
//! one is refused, not moved. A polygon with too few vertices is refused when the layer is built.
//!
//! ```sh
//! cargo run --release -p nav-rs --example keepout_zones
//! ```

use nav_rs::costmap::CostParams;
use nav_rs::follow::FollowParams;
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::planner::{PlanError, PlanOpts, Turns, path_length, plan_with_zones};
use nav_rs::sim::room;
use nav_rs::zones::{ZoneError, ZoneLayer};

type Polygon = Vec<[f64; 2]>;

const MARGIN_M: f64 = 0.10;

fn near_door() -> Polygon {
    vec![[-0.8, -0.5], [0.8, -0.5], [0.8, 0.5], [-0.8, 0.5]]
}

fn far_door() -> Polygon {
    vec![[-0.8, 2.3], [0.8, 2.3], [0.8, 3.3], [-0.8, 3.3]]
}

fn on_goal() -> Polygon {
    vec![[2.0, -0.5], [3.0, -0.5], [3.0, 0.5], [2.0, 0.5]]
}

fn on_start() -> Polygon {
    vec![[-3.0, -0.5], [-2.0, -0.5], [-2.0, 0.5], [-3.0, 0.5]]
}

/// Each case's name and what the planner made of it: the path's length, or the refusal.
struct Report {
    cases: Vec<(&'static str, Result<f64, PlanError>)>,
    too_few: Result<ZoneLayer, ZoneError>,
}

fn run() -> Report {
    // An 8 m room, a wall across it at x = 0 with a door at y = 0 and one at y = 2.8.
    let world = room(
        8.0,
        0.05,
        &[
            (-0.1, -4.0, 0.1, -0.6),
            (-0.1, 0.6, 0.1, 2.2),
            (-0.1, 3.4, 0.1, 4.0),
        ],
    );
    let cost = CostParams {
        footprint: REFERENCE_BOX,
        ..CostParams::default()
    };
    let opts = PlanOpts {
        footprint: REFERENCE_BOX,
        ..PlanOpts::default()
    };
    let turns = Turns::rpp(&FollowParams::default(), 0.3, 0.0, 0.0);
    let (start, goal) = ((-2.5, 0.0), (2.5, 0.0));

    let cases: [(&'static str, Vec<Polygon>); 5] = [
        ("no zone", vec![]),
        ("zone on the near door", vec![near_door()]),
        ("zones on both doors", vec![near_door(), far_door()]),
        ("zone on the goal", vec![on_goal()]),
        ("zone on the start", vec![on_start()]),
    ];
    let cases = cases
        .into_iter()
        .map(|(name, polygons)| {
            let zones = ZoneLayer::new(polygons, MARGIN_M, 1).expect("a valid layer");
            let plan = plan_with_zones(&world, &cost, start, goal, &opts, &turns, Some(&zones));
            (name, plan.map(|p| path_length(&p)))
        })
        .collect();
    let too_few = ZoneLayer::new(vec![vec![[0.0, 0.0], [1.0, 0.0]]], MARGIN_M, 1);
    Report { cases, too_few }
}

fn main() {
    let r = run();
    for (name, result) in &r.cases {
        match result {
            Ok(len) => println!("{name}: Ok, {len:.2} m"),
            Err(e) => println!(
                "{name}: Err({e:?}), is_keepout {}, is_recoverable {}",
                e.is_keepout(),
                e.is_recoverable()
            ),
        }
    }
    match &r.too_few {
        Ok(_) => println!("a 2-vertex polygon: accepted"),
        Err(e) => println!("a 2-vertex polygon: Err({e:?}): {e}"),
    }
    check(&r);
}

/// The five outcomes, and the refused polygon.
fn check(r: &Report) {
    let got: Vec<_> = r.cases.iter().map(|(_, res)| *res).collect();
    let (plain, around) = match (got[0], got[1]) {
        (Ok(a), Ok(b)) => (a, b),
        other => panic!("no zone and the near door zoned both plan: {other:?}"),
    };
    assert!(around > plain + 2.0, "{plain} m, then {around} m");
    assert_eq!(got[2], Err(PlanError::RouteBlockedByKeepout));
    assert_eq!(got[3], Err(PlanError::GoalInKeepout));
    assert_eq!(got[4], Err(PlanError::StartInKeepout));
    assert!(
        got[2..]
            .iter()
            .all(|e| e.is_err_and(|e| e.is_keepout() && !e.is_recoverable()))
    );
    assert!(matches!(
        r.too_few,
        Err(ZoneError::TooFewVertices {
            zone: 0,
            vertices: 2
        })
    ));
}

#[cfg(test)]
mod tests {
    #[test]
    fn smoke() {
        super::check(&super::run());
    }
}
