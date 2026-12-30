// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Measure how reliably XOR is solved over many seeds.
//!
//! Run with `cargo run --release --example xor_sweep [first_seed] [count] [limit]`
//! (defaults: 200, 200, 100). Use seeds that the regression test (0..20) does not use.
//! Reference at the time of writing (seeds 200..400, limit 100): all solved, median
//! generation about 22.

use tyrosine::{Lineage, LineageConfig, Project};

const CASES: [([f64; 2], f64); 4] = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
];
const POPULATION: usize = 150;

/// Fitness `max(0, 4 - Σ|error|)²` for every individual, and whether any individual is correct.
fn evaluate(lineage: &Lineage) -> (Vec<f64>, bool) {
    let mut error = [0.0; POPULATION];
    let mut correct = [true; POPULATION];
    for (input, target) in CASES {
        let outputs = lineage
            .activate_all(&vec![input.to_vec(); POPULATION])
            .unwrap();
        for (i, output) in outputs.iter().enumerate() {
            error[i] += (output[0] - target).abs();
            correct[i] &= (output[0] > 0.5) == (target > 0.5);
        }
    }
    let fitness = error.iter().map(|e| (4.0 - e).max(0.0).powi(2)).collect();
    (fitness, correct.contains(&true))
}

fn solve(project: &Project, seed: u64, limit: u64) -> Option<u64> {
    let config = LineageConfig::new(2, 1)
        .population_size(POPULATION)
        .seed(seed);
    let mut lineage = project.create_lineage(config).unwrap();
    while lineage.num_evaluated().unwrap() <= limit {
        let (fitness, solved) = evaluate(&lineage);
        if solved {
            return lineage.num_evaluated().ok();
        }
        lineage.evolve(&fitness).unwrap();
    }
    None
}

fn main() {
    let arg = |i: usize, default: u64| {
        std::env::args()
            .nth(i)
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    };
    let (first, count, limit) = (arg(1, 200), arg(2, 200), arg(3, 100));

    let project = Project::temporary().unwrap();
    let mut solved: Vec<u64> = (first..first + count)
        .filter_map(|seed| solve(&project, seed, limit))
        .collect();
    solved.sort_unstable();
    let rate = 100.0 * solved.len() as f64 / count as f64;
    let median = solved.get(solved.len() / 2).copied();
    println!(
        "seeds {first}..{}: solved {}/{count} ({rate:.1}%) within {limit} generations, median generation {median:?}",
        first + count,
        solved.len()
    );
}
