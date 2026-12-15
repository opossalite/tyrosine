// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Evolve a network that computes XOR, with Tyrosine used as a Rust library.
//!
//! ```text
//! cargo run --release -- new            start a run (configuration from tyrosine.toml)
//! cargo run --release -- resume <id>    continue a saved run where it stopped
//! cargo run --release -- list           list the saved runs and their progress
//! ```
//!
//! Runs are saved in the project folder `./xor-project`, each in `runs/<run id>/`. You
//! can stop the program at any moment (Ctrl-C) and resume later: every generation is
//! saved as soon as it has been evaluated.

use std::process::ExitCode;

use tyrosine::{Network, Project, Run, RunConfig, TyrosineError};

/// The project: a folder holding this program's runs, here next to the program.
///
/// To keep it in Tyrosine's default location instead, where `tyrosine-server` sees it
/// too, use `Project::named("xor")` in place of `Project::open_or_create(PROJECT)`.
const PROJECT: &str = "xor-project";
/// How many generations one invocation evolves at most.
const GENERATIONS_PER_SESSION: u64 = 200;

const XOR: [([f64; 2], f64); 4] = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let project: Project = match Project::open_or_create(PROJECT) {
        Ok(project) => project,
        Err(e) => {
            eprintln!("error ({}): {e}", e.code());
            return ExitCode::FAILURE;
        }
    };
    let result = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["new"] => RunConfig::from_toml_file("tyrosine.toml")
            .and_then(|config| project.create_run(config))
            .and_then(evolve),
        ["resume", id] => project.open_run(id).and_then(evolve),
        ["list"] => list(&project),
        _ => {
            eprintln!("usage: tyrosine-example-library new | resume <run id> | list");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // Every error has a stable code, convenient for logs and scripts.
            eprintln!("error ({}): {e}", e.code());
            ExitCode::FAILURE
        }
    }
}

/// Evolve until a network solves XOR, or for a limited number of generations.
fn evolve(mut run: Run) -> Result<(), TyrosineError> {
    println!("run {} (saved in {PROJECT}/runs/{})", run.id(), run.id());
    for _ in 0..GENERATIONS_PER_SESSION {
        // Score each network on the four XOR cases (higher is better). Tyrosine saves
        // the generation with its scores, then breeds the next one.
        let report = run.evolve_with(|network: &Network| {
            let error: f64 = XOR
                .iter()
                .map(|(inputs, target)| (network.activate(inputs)[0] - target).abs())
                .sum();
            (4.0 - error) * (4.0 - error)
        })?;

        if solves_xor(&report.best) {
            std::fs::write("winner.dot", report.best.to_dot()).expect("can write winner.dot");
            println!(
                "solved in generation {}; the network is in winner.dot \
                 (render with `dot -Tpng winner.dot -o winner.png`)",
                report.generation
            );
            return Ok(());
        }
        if report.generation.is_multiple_of(10) {
            println!(
                "generation {:4}: best fitness {:6.3}, {} species",
                report.generation, report.best_fitness, report.num_species
            );
        }
    }
    println!(
        "not solved yet; continue with `cargo run --release -- resume {}`",
        run.id()
    );
    Ok(())
}

/// Read the saved runs. Reading never writes, so it is safe while a run is going.
fn list(project: &Project) -> Result<(), TyrosineError> {
    let runs = project.runs()?;
    if runs.is_empty() {
        println!("no runs in {PROJECT} yet; start one with `cargo run --release -- new`");
    }
    for run in runs {
        match run.latest_generation {
            None => println!(
                "{}: seed {}, nothing evaluated yet",
                run.id, run.config.seed
            ),
            Some(latest) => {
                let record = project.generation(&run.id, latest)?;
                println!(
                    "{}: seed {}, {} generations saved, latest best fitness {:.3}",
                    run.id,
                    run.config.seed,
                    latest + 1,
                    record.summary.best_fitness
                );
            }
        }
    }
    Ok(())
}

/// Whether the network gets all four cases right.
fn solves_xor(network: &Network) -> bool {
    XOR.iter()
        .all(|(inputs, target)| (network.activate(inputs)[0] > 0.5) == (*target > 0.5))
}
