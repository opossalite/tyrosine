// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Evolve a network that computes XOR, with Tyrosine used as a Rust library.
//!
//! ```text
//! cargo run --release -- new                   start a lineage (settings in `config` below)
//! cargo run --release -- resume <id>           continue a saved lineage where it stopped
//! cargo run --release -- fork <id> <gen>       start a new lineage from generation <gen> of <id>
//! cargo run --release -- list                  list the saved lineages and their progress
//! ```
//!
//! Lineages are saved in the project folder `./xor-project`, each in
//! `lineages/<lineage id>/`. You can stop the program at any moment (Ctrl-C) and resume
//! later: every generation is saved as soon as it has been evaluated.

use std::process::ExitCode;

use tyrosine::{Lineage, LineageConfig, NeatConfig, Network, Project, TyrosineError};

/// The project: a folder holding this program's lineages, here next to the program. It
/// is created the first time.
///
/// To keep it in Tyrosine's default location instead, where `tyrosine-server` sees it
/// too, use `Project::named("xor")` in place of `Project::open(PROJECT)`.
const PROJECT: &str = "xor-project";
/// How many generations one invocation evolves at most.
const GENERATIONS_PER_SESSION: u64 = 200;

const XOR: [([f64; 2], f64); 4] = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
];

/// The configuration of a new lineage. Every lineage stores its own copy, so changing this
/// never changes a lineage that already exists.
fn config() -> LineageConfig {
    // Two inputs (the bias is added by Tyrosine itself) and one output. The same seed,
    // configuration and fitness always give the same results.
    LineageConfig::new(2, 1)
        .population(150)
        .seed(1)
        .neat(NeatConfig {
            compatibility_threshold: 3.0,
            // target_species: Some(10), // steer the number of species automatically
            ..NeatConfig::default()
        })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let project: Project = match Project::open(PROJECT) {
        Ok(project) => project,
        Err(e) => {
            eprintln!("error ({}): {e}", e.code());
            return ExitCode::FAILURE;
        }
    };
    let result = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["new"] => project.create_lineage(config()).and_then(evolve),
        ["resume", id] => project.lineage(id).and_then(evolve),
        ["fork", id, generation] => match generation.parse() {
            // Reading a lineage never locks it, so this works even while it is evolving.
            Ok(generation) => project
                .inspect_lineage(id)
                .and_then(|source| source.fork_from(generation))
                .and_then(evolve),
            Err(_) => usage(),
        },
        ["list"] => list(&project),
        _ => usage(),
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

fn usage() -> Result<(), TyrosineError> {
    eprintln!("usage: tyrosine-example-library new | resume <id> | fork <id> <generation> | list");
    std::process::exit(2);
}

/// Evolve until a network solves XOR, or for a limited number of generations.
fn evolve(mut lineage: Lineage) -> Result<(), TyrosineError> {
    println!(
        "lineage {} (saved in {PROJECT}/lineages/{}), at generation {}",
        lineage.id(),
        lineage.id(),
        lineage.current().number()
    );
    for _ in 0..GENERATIONS_PER_SESSION {
        // Score each network on the four XOR cases (higher is better). Tyrosine saves
        // the generation with its scores, then breeds the next one.
        let summary = lineage.evolve_with(|network: &Network| {
            let error: f64 = XOR
                .iter()
                .map(|(inputs, target)| (network.activate(inputs)[0] - target).abs())
                .sum();
            let closeness = (4.0 - error).max(0.0);
            closeness * closeness
        })?;

        if solves_xor(&summary.best) {
            println!(
                "solved in generation {} by individual {}",
                summary.generation, summary.best_id
            );
            for (inputs, _) in &XOR {
                println!("  {inputs:?} -> {:.3}", summary.best.activate(inputs)[0]);
            }
            let ancestry = lineage.ancestry(summary.best_id)?;
            println!(
                "its ancestry: {} ancestors over {} generations",
                ancestry.ancestors.len(),
                ancestry.by_generation().len()
            );
            return Ok(());
        }
        if summary.generation.is_multiple_of(10) {
            println!(
                "generation {:4}: best fitness {:6.3}, {} species, best species {}",
                summary.generation, summary.best_fitness, summary.num_species, summary.best_species
            );
        }
    }
    println!(
        "not solved yet; continue with `cargo run --release -- resume {}`",
        lineage.id()
    );
    Ok(())
}

/// Read the saved lineages. Reading never writes, so it is safe while one is evolving.
fn list(project: &Project) -> Result<(), TyrosineError> {
    let lineages = project.lineages()?;
    if lineages.is_empty() {
        println!("no lineages in {PROJECT} yet; start one with `cargo run --release -- new`");
    }
    for lineage in lineages {
        let origin = match &lineage.forked_from {
            Some(f) => format!(", forked from {} at generation {}", f.lineage, f.generation),
            None => String::new(),
        };
        match lineage.best_fitness {
            None => println!(
                "{}: seed {}, nothing evaluated yet{origin}",
                lineage.id, lineage.config.seed
            ),
            Some(best) => println!(
                "{}: seed {}, {} generations evaluated, latest best fitness {best:.3}{origin}",
                lineage.id, lineage.config.seed, lineage.num_evaluated
            ),
        }
    }
    Ok(())
}

/// Whether the network gets all four cases right.
fn solves_xor(network: &Network) -> bool {
    XOR.iter()
        .all(|(inputs, target)| (network.activate(inputs)[0] > 0.5) == (*target > 0.5))
}
