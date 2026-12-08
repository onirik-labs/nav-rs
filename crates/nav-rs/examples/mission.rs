//! Named places, a goal check, a mission and a speed zone, in a two-room world.
//!
//! Three places are kept: `dock`, `desk` and `shelf`. The desk was first marked on the desk
//! itself, an obstacle: [`check_goal`] refuses it, says why and points at the nearest free spot,
//! which becomes the place instead. A [`Mission`] then visits the three in turn with a 1 s dwell
//! at each, the host doing what each [`MissionCmd`] says. The doorway is a speed zone: the guard
//! holds the base under its limit inside, and the example prints the top speed inside and out.
//!
//! ```sh
//! cargo run --release -p nav-rs --example mission
//! ```

use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::goals::{
    Evidence, GoalCheck, Leg, Mission, MissionCmd, MissionParams, MissionPhase, Place, Places,
    check_goal,
};
use nav_rs::sim::{Rect, Sim, SimParams, room};
use nav_rs::zones::{SpeedZone, SpeedZones};
use nav_rs::{Grid, Pose2};

/// Two rooms joined by a door at x = 0, y in (-1.2, 0.4), with a desk in the west one.
const WALLS: [Rect; 8] = [
    (-0.1, -4.0, 0.1, -1.2),
    (-0.1, 0.4, 0.1, 4.0),
    (-4.0, -4.0, 4.0, -3.9),
    (-4.0, 3.9, 4.0, 4.0),
    (-4.0, -4.0, -3.9, 4.0),
    (3.9, -4.0, 4.0, 4.0),
    // The desk.
    (-2.6, 1.8, -1.4, 2.4),
    // A shelf unit in the east room.
    (2.6, -3.0, 3.0, -1.0),
];
/// The doorway's top speed, m/s.
const DOOR_V_MAX: f64 = 0.12;
const DOOR: [[f64; 2]; 4] = [[-0.7, -1.4], [0.7, -1.4], [0.7, 0.6], [-0.7, 0.6]];

fn inside_door(x: f64, y: f64) -> bool {
    (-0.7..=0.7).contains(&x) && (-1.4..=0.6).contains(&y)
}

struct Report {
    refusal: String,
    desk: Place,
    phase: MissionPhase,
    reached: Vec<String>,
    top_inside: f64,
    top_outside: f64,
    contacts: usize,
    ticks: u64,
}

fn run() -> Report {
    let world: Grid<i8> = room(8.0, 0.05, &WALLS);
    let at = |x: f64, y: f64, deg: f64| Pose2 {
        x_m: x,
        y_m: y,
        theta_rad: deg.to_radians(),
    };
    let start = at(-2.8, -2.5, 0.0);
    let mut places = Places::new(vec![
        Place::at("dock", start),
        Place::at("desk", at(-2.0, 2.1, 90.0)),
        Place::at("shelf", at(2.0, -2.0, 0.0)),
    ])
    .expect("three distinct names");

    let params = SimParams {
        footprint: REFERENCE_BOX,
        ..SimParams::default()
    };
    let mut sim = Sim::new(world.clone(), start, params).expect("params");
    sim.set_speed_zones(
        SpeedZones::new(
            vec![SpeedZone {
                polygon: DOOR.to_vec(),
                v_max: DOOR_V_MAX,
            }],
            1,
        )
        .expect("a valid zone"),
    );

    // The desk as marked is on the desk: refused, with a spot to use instead.
    let footprint = REFERENCE_BOX;
    let evidence = Evidence {
        pose: Some(sim.pose()),
        pose_age_s: 0.0,
        map: Some(&world),
        map_age_s: 0.0,
        keepouts: &[],
        zones: None,
        footprint: &footprint,
    };
    let check = GoalCheck::default();
    let marked = places.find("desk").expect("kept").pose();
    let refusal = check_goal(marked, &evidence, &check).expect_err("on the desk");
    let (x, y) = refusal.nearest_free.expect("a free spot near the desk");
    let desk = Place::at(
        "desk",
        Pose2 {
            x_m: x,
            y_m: y,
            ..marked
        },
    );
    places.set(desk.clone()).expect("a valid place");
    check_goal(desk.pose(), &evidence, &check).expect("the spot passes");

    let legs = ["desk", "shelf", "dock"]
        .iter()
        .map(|name| Leg {
            label: (*name).into(),
            goal: places.find(name).expect("kept").pose(),
            dwell_s: 1.0,
        })
        .collect();
    let mut mission = Mission::new(legs, MissionParams::default()).expect("legs");

    let now = |sim: &Sim| (sim.time_s() * 1e9) as u64;
    let (mut top_inside, mut top_outside, mut contacts, mut ticks) = (0.0f64, 0.0f64, 0, 0u64);
    let mut cmd = mission.start(now(&sim));
    while ticks < 12_000 {
        match cmd {
            MissionCmd::Goto(goal) => {
                // A refused plan shows as the state the next tick reads.
                let _ = sim.set_goal(goal);
            }
            MissionCmd::Cancel => sim.cancel(),
            _ => {}
        }
        if matches!(
            mission.phase(),
            MissionPhase::Done | MissionPhase::Failed { .. } | MissionPhase::Canceled
        ) {
            break;
        }
        let t = sim.step();
        ticks += 1;
        contacts += usize::from(t.contact);
        let v = t.cmd.v.abs();
        if inside_door(t.pose.x_m, t.pose.y_m) {
            top_inside = top_inside.max(v);
        } else {
            top_outside = top_outside.max(v);
        }
        cmd = mission.tick(sim.state(), now(&sim));
    }
    let reached = mission
        .records()
        .iter()
        .map(|r| format!("{} {:?}", mission.legs()[r.leg].label, r.end))
        .collect();
    Report {
        refusal: refusal.to_string(),
        desk,
        phase: mission.phase(),
        reached,
        top_inside,
        top_outside,
        contacts,
        ticks,
    }
}

fn main() {
    let r = run();
    println!("desk as marked: refused: {}", r.refusal);
    println!("desk kept at ({:.2}, {:.2})", r.desk.x_m, r.desk.y_m);
    println!(
        "mission: {:?} in {} ticks: {}",
        r.phase,
        r.ticks,
        r.reached.join(", ")
    );
    println!(
        "top speed in the doorway {:.3} m/s (limit {DOOR_V_MAX}), elsewhere {:.3} m/s",
        r.top_inside, r.top_outside
    );
    println!("contacts: {}", r.contacts);
    check(&r);
}

fn check(r: &Report) {
    assert_eq!(r.phase, MissionPhase::Done);
    assert_eq!(r.reached.len(), 3);
    assert!(r.top_inside <= DOOR_V_MAX + 1e-9, "{}", r.top_inside);
    assert!(r.top_outside > DOOR_V_MAX);
    assert_eq!(r.contacts, 0);
}

#[cfg(test)]
mod tests {
    #[test]
    fn smoke() {
        super::check(&super::run());
    }
}
