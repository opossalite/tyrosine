// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The main regression test: NEAT must reliably solve XOR (plan §4).

use tyrosine::{Lineage, LineageConfig, Project};

const CASES: [([f64; 2], f64); 4] = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
];
const POPULATION: usize = 150;

/// Fitness `max(0, 4 - Σ|error|)²` for every individual, and whether any individual is correct
/// (every output on the correct side of 0.5).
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

/// The generation in which XOR was first solved, if within `limit`.
fn solve(seed: u64, limit: u64) -> Option<u64> {
    let config = LineageConfig::new(2, 1)
        .population_size(POPULATION)
        .seed(seed);
    let project = Project::temporary().unwrap();
    let mut lineage = project.create_lineage("000001", config).unwrap();
    while lineage.num_evaluated() <= limit {
        let (fitness, solved) = evaluate(&lineage);
        if solved {
            return Some(lineage.num_evaluated());
        }
        lineage.evolve(&fitness).unwrap();
    }
    None
}

#[test]
fn solves_xor_reliably() {
    let results: Vec<Option<u64>> = (0..20).map(|seed| solve(seed, 100)).collect();
    let solved: Vec<u64> = results.iter().flatten().copied().collect();
    let mean = solved.iter().sum::<u64>() as f64 / solved.len().max(1) as f64;
    println!(
        "solved {}/20, mean generation {mean:.1}: {results:?}",
        solved.len()
    );
    assert!(
        solved.len() >= 18,
        "XOR solved in only {}/20 lineages: {results:?}",
        solved.len()
    );
}
