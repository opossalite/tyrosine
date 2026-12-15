// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The main regression test: NEAT must reliably solve XOR (plan §4).

use tyrosine::{NeatConfig, Persistence, Run, RunConfig};

const CASES: [([f64; 2], f64); 4] = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
];
const POPULATION: usize = 150;

/// Fitness `(4 - Σ|error|)²` for every individual, and whether any individual is correct
/// (every output on the correct side of 0.5).
fn evaluate(run: &Run) -> (Vec<f64>, bool) {
    let mut error = [0.0; POPULATION];
    let mut correct = [true; POPULATION];
    for (input, target) in CASES {
        let outputs = run.activate(&vec![input.to_vec(); POPULATION]).unwrap();
        for (i, output) in outputs.iter().enumerate() {
            error[i] += (output[0] - target).abs();
            correct[i] &= (output[0] > 0.5) == (target > 0.5);
        }
    }
    let fitness = error.iter().map(|e| (4.0 - e).powi(2)).collect();
    (fitness, correct.contains(&true))
}

/// The generation in which XOR was first solved, if within `limit`.
fn solve(seed: u64, limit: u64) -> Option<u64> {
    let config = RunConfig {
        num_inputs: 2,
        num_outputs: 1,
        population_size: POPULATION,
        seed,
        neat: NeatConfig::default(),
    };
    let mut run = Run::create(config, Persistence::InMemory).unwrap();
    while run.generation() <= limit {
        let (fitness, solved) = evaluate(&run);
        if solved {
            return Some(run.generation());
        }
        run.evolve(&fitness).unwrap();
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
        "XOR solved in only {}/20 runs: {results:?}",
        solved.len()
    );
}
