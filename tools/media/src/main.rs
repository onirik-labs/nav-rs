//! `render [--out DIR] [--check] [NAME ...]`: the README's animations and figures, from seeded
//! runs of the nav-rs simulator. Names: hero, rpp-vs-mppi, guard, keepout, frontiers; none is all
//! of them. `--check` writes nothing and fails when a file in DIR is not what it would write.

mod canvas;
mod encode;
mod layers;
mod palette;
mod scenes;

use std::path::PathBuf;
use std::process::ExitCode;

use scenes::SCENES;

/// The most one file may weigh, and all five together.
const FILE_BUDGET: usize = 2 << 20;
const TOTAL_BUDGET: usize = 6 << 20;

fn usage() -> ExitCode {
    let names: Vec<&str> = SCENES.iter().map(|(n, _)| *n).collect();
    eprintln!(
        "usage: render [--out DIR] [--check] [NAME ...]\nnames: {}",
        names.join(", ")
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut out = PathBuf::from("docs/media");
    let mut check = false;
    let mut names = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => match args.next() {
                Some(dir) => out = PathBuf::from(dir),
                None => return usage(),
            },
            "--check" => check = true,
            "-h" | "--help" => return usage(),
            name if SCENES.iter().any(|(n, _)| *n == name) => names.push(name.to_string()),
            _ => return usage(),
        }
    }
    if !check && let Err(e) = std::fs::create_dir_all(&out) {
        eprintln!("render: cannot create {}: {e}", out.display());
        return ExitCode::FAILURE;
    }

    let mut failed = false;
    let mut total = 0;
    for (name, scene) in SCENES {
        if !names.is_empty() && !names.iter().any(|n| n == name) {
            continue;
        }
        let asset = scene();
        let path = out.join(asset.file);
        total += asset.bytes.len();
        println!(
            "{:12} {}x{}  {:3} frames  {:8} bytes  {}",
            name,
            asset.width,
            asset.height,
            asset.frames,
            asset.bytes.len(),
            asset.note
        );
        if asset.bytes.len() > FILE_BUDGET {
            eprintln!("render: {name} is over the {FILE_BUDGET} byte budget");
            failed = true;
        }
        if check {
            match std::fs::read(&path) {
                Ok(on_disk) if on_disk == asset.bytes => {}
                Ok(_) => {
                    eprintln!(
                        "render: {} differs from what {name} renders",
                        path.display()
                    );
                    failed = true;
                }
                Err(e) => {
                    eprintln!("render: cannot read {}: {e}", path.display());
                    failed = true;
                }
            }
        } else if let Err(e) = std::fs::write(&path, &asset.bytes) {
            eprintln!("render: cannot write {}: {e}", path.display());
            failed = true;
        }
    }
    if total > TOTAL_BUDGET {
        eprintln!("render: {total} bytes together, over the {TOTAL_BUDGET} byte budget");
        failed = true;
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use crate::scenes;

    fn twice(scene: scenes::Scene) {
        let (a, b) = (scene(), scene());
        assert!(!a.bytes.is_empty());
        assert!(a.bytes == b.bytes, "{} renders differently twice", a.file);
    }

    #[test]
    fn guard_renders_the_same_bytes_twice() {
        twice(scenes::guard::render);
    }

    #[test]
    fn keepout_renders_the_same_bytes_twice() {
        twice(scenes::keepout::render);
    }

    #[test]
    #[ignore = "MPPI scenes run hundreds of solves: cargo test --release -- --ignored"]
    fn hero_renders_the_same_bytes_twice() {
        twice(scenes::hero::render);
    }

    #[test]
    #[ignore = "MPPI scenes run hundreds of solves: cargo test --release -- --ignored"]
    fn versus_renders_the_same_bytes_twice() {
        twice(scenes::versus::render);
    }

    #[test]
    #[ignore = "thousands of ticks: cargo test --release -- --ignored"]
    fn frontiers_renders_the_same_bytes_twice() {
        twice(scenes::frontiers::render);
    }
}
