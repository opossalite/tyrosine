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

use tyrosine::{Project, Run, RunConfig, TyrosineError};

/// The project: a folder holding this program's runs, here next to the program.
///
/// To keep it in Tyrosine's default location instead, where `tyrosine-server` sees it
/// too, use `Project::default_path("xor")?` as the folder.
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

/// Evaluate and evolve until a network solves XOR, or for a limited number of
/// generations.
fn evolve(mut run: Run) -> Result<(), TyrosineError> {
    println!("run {} (saved in {PROJECT}/runs/{})", run.id(), run.id());
    let size = run.info().config.population_size;
    for _ in 0..GENERATIONS_PER_SESSION {
        // Evaluate the whole population: one row of inputs per individual, per case.
        let mut error = vec![0.0; size];
        let mut correct = vec![true; size];
        for (inputs, target) in XOR {
            let outputs = run.activate(&vec![inputs.to_vec(); size])?;
            for (i, out) in outputs.iter().enumerate() {
                error[i] += (out[0] - target).abs();
                correct[i] &= (out[0] > 0.5) == (target > 0.5);
            }
        }
        let fitness: Vec<f64> = error.iter().map(|e| (4.0 - e) * (4.0 - e)).collect();
        let generation = run.generation();

        if let Some(winner) = correct.iter().position(|&c| c) {
            // Save the fitness of this last generation without evolving a new one. The run
            // stays resumable.
            run.finalize_generation(&fitness)?;
            let genome = run.genome(winner)?;
            std::fs::write("winner.dot", genome.to_dot()).expect("can write winner.dot");
            println!(
                "solved in generation {generation} by individual {} ({} connections); \
                 its network is in winner.dot (render with `dot -Tpng winner.dot -o winner.png`)",
                run.individual(winner)?.id,
                genome.connections.iter().filter(|c| c.enabled).count(),
            );
            return Ok(());
        }
        if generation.is_multiple_of(10) {
            let best = fitness.iter().copied().fold(f64::MIN, f64::max);
            println!(
                "generation {generation:4}: best fitness {best:6.3}, {} species",
                run.info().num_species
            );
        }
        // Saves this generation (with its fitness), then breeds the next one.
        run.evolve(&fitness)?;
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
