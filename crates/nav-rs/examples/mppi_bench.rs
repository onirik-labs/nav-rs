//! MPPI's control tick as a control loop runs it, single thread unless `MPPI_BENCH_THREADS`, on
//! the sim's crop (80 x 80 at 0.05 m) round the reference box (`footprint::REFERENCE_BOX`):
//!
//!   cargo run --release -p nav-rs --example mppi_bench [-- 250 500 1000]
//!
//! A new crop every second control tick (a 10 Hz crop against a 20 Hz control loop), prepared off
//! the control tick ([`Controller::prepare`]): `tick` is `step` alone, `prep` the preparation of
//! each new crop (the recompute tick), `builds` what a step had to build itself. Four scenes:
//! `open` floor, a `box` on the path, `clutter` (the box between two walls) and the 0.7 m
//! `corridor`. No budget, so every solve scores all K. Three runs of each, pooled; `hash` is over
//! every command's bits and `evaluated`/`free`/`fell_back` sum every solve's counts, for an
//! identical-decision check.

use std::time::{Duration, Instant};

use nav_rs::controller::{ControlInput, Controller};
use nav_rs::costmap::{CostParams, crop_costmap};
use nav_rs::follow::{Base, DiffDriveBase, FollowParams, Limits};
use nav_rs::footprint::REFERENCE_BOX;
use nav_rs::mppi::{MppiFollower, MppiParams};
use nav_rs::sim::room_where;
use nav_rs::{Grid, Pose2};

const RUNS: usize = 3;

fn scene(name: &str) -> Grid<i8> {
    room_where(10.0, 0.05, |x, y| {
        let in_box = (1.2..=1.6).contains(&x) && (-0.3..=0.3).contains(&y);
        let wall = (0.6..=0.65).contains(&y) || (-1.25..=-1.2).contains(&y);
        // The 0.7 m corridor: wall cells' centres 0.375 m either side of the path.
        let corridor = (0.6..=2.6).contains(&x) && y.abs() >= 0.35;
        match name {
            "open" => false,
            "box" => in_box,
            "corridor" => corridor,
            _ => in_box || wall,
        }
    })
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((q * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1]
}

fn main() {
    let ks: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("a sample count"))
        .collect();
    let ks = if ks.is_empty() {
        vec![250, 500, 1000]
    } else {
        ks
    };
    let threads = std::env::var("MPPI_BENCH_THREADS")
        .ok()
        .map_or(1, |t| t.parse().expect("a thread count"));
    let base = DiffDriveBase {
        limits: Limits::default(),
    };
    let path = [(0.0, 0.0), (4.0, 0.0)];
    let params = CostParams {
        footprint: REFERENCE_BOX,
        ..CostParams::default()
    };
    for name in ["open", "box", "clutter", "corridor"] {
        let g = scene(name);
        for &k in &ks {
            let p = MppiParams {
                samples: k,
                threads,
                budget: Duration::MAX,
                ..MppiParams::default()
            };
            let (mut tick, mut prep) = (Vec::new(), Vec::new());
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let mut end = Pose2::default();
            let (mut helper_s, mut builds) = (0.0, 0);
            let (mut evaluated, mut free, mut fell) = (0u64, 0u64, 0u64);
            for _ in 0..RUNS {
                let mut f = MppiFollower::new(p, FollowParams::default());
                let mut pose = Pose2::default();
                let mut crop = crop_costmap(&g, 0.0, 0.0, 80, &params);
                for n in 0..400 {
                    let input = |crop| ControlInput {
                        pose,
                        path: &path,
                        legs: &[],
                        goal_yaw: 0.0,
                        crop: Some(crop),
                        movers: &[],
                        dt: 0.05,
                        footprint: REFERENCE_BOX,
                    };
                    // The loop prepares on every tick between control ticks; a new crop's is the
                    // recompute, the rest find it ready.
                    let new = n % 2 == 0;
                    if new {
                        crop = crop_costmap(&g, pose.x_m, pose.y_m, 80, &params);
                    }
                    let t = Instant::now();
                    f.prepare(&base, &input(&crop));
                    if new {
                        prep.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                    let t = Instant::now();
                    let s = f.step(&base, &input(&crop));
                    tick.push(t.elapsed().as_secs_f64() * 1e3);
                    evaluated += u64::from(s.evaluated);
                    free += u64::from(s.free);
                    fell += u64::from(s.fell_back);
                    for b in [s.cmd.v.to_bits(), s.cmd.w.to_bits()] {
                        hash = (hash ^ b).wrapping_mul(0x0100_0000_01b3);
                    }
                    pose = base.step(pose, s.cmd, 0.05);
                    if f.done() {
                        break;
                    }
                }
                end = pose;
                builds += f.step_builds();
                // Read before `f` drops: its helpers exit with it.
                helper_s += helper_cpu_s();
            }
            // The caller's share is its wall time in `step`; the helpers' is their own run time.
            let wall: f64 = tick.iter().sum();
            let cpu_ms = (wall + helper_s * 1e3) / tick.len() as f64;
            let over1 = tick.iter().filter(|&&ms| ms > 1.0).count();
            let n = tick.len();
            println!(
                "{name:8} K={k:5} T={threads} n={n} tick p50={:.3} p99={:.3} max={:.3} ms over1ms={over1} builds={builds} | prep p50={:.3} p99={:.3} ms | cpu/tick={cpu_ms:.3} ms | end ({:.2},{:.2}) evaluated {evaluated} free {free} fell_back {fell} hash {hash:016x}",
                pct(&mut tick, 0.5),
                pct(&mut tick, 0.99),
                pct(&mut tick, 1.0),
                pct(&mut prep, 0.5),
                pct(&mut prep, 0.99),
                end.x_m,
                end.y_m,
            );
        }
    }
}

/// CPU seconds the MPPI helper threads have run so far (`schedstat`'s first field, ns).
fn helper_cpu_s() -> f64 {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
        return 0.0;
    };
    tasks
        .flatten()
        .filter(|t| {
            std::fs::read_to_string(t.path().join("comm")).is_ok_and(|c| c.trim() == "mppi-helper")
        })
        .filter_map(|t| std::fs::read_to_string(t.path().join("schedstat")).ok())
        .filter_map(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .sum::<f64>()
        * 1e-9
}
