// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Evolve a network that computes XOR, the sanity benchmark from the NEAT papers.
//!
//! Run with `cargo run --release --example xor [seed]`.

use tyrosine::{NeatConfig, Persistence, Run, RunConfig};

const CASES: [([f64; 2], f64); 4] = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
];
const POPULATION: usize = 150;

/// For every individual: its fitness `(4 - Σ|error|)²` as in the papers (maximum 16), and
/// whether it is correct, meaning every output is on the correct side of 0.5.
fn evaluate(run: &Run) -> (Vec<f64>, Vec<bool>) {
    let mut error = [0.0; POPULATION];
    let mut correct = [true; POPULATION];
    for (input, target) in CASES {
        // One input row per individual: here they all get the same input.
        let outputs = run.activate(&vec![input.to_vec(); POPULATION]).unwrap();
        for (i, output) in outputs.iter().enumerate() {
            error[i] += (output[0] - target).abs();
            correct[i] &= (output[0] > 0.5) == (target > 0.5);
        }
    }
    (
        error.iter().map(|e| (4.0 - e).powi(2)).collect(),
        correct.to_vec(),
    )
}

fn main() {
    let seed = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let config = RunConfig {
        num_inputs: 2,
        num_outputs: 1,
        population_size: POPULATION,
        seed,
        neat: NeatConfig::default(),
    };
    let mut run = Run::create(config, Persistence::InMemory).expect("valid configuration");

    for _ in 0..300 {
        let (fitness, correct) = evaluate(&run);
        let best = fitness.iter().copied().fold(f64::MIN, f64::max);
        let info = run.info();
        println!(
            "generation {:3}: best fitness {best:6.3}, {:2} species",
            info.generation, info.num_species
        );

        if let Some(winner) = correct.iter().position(|&c| c) {
            println!(
                "solved in generation {} by the individual at position {winner}",
                info.generation
            );
            return;
        }
        run.evolve(&fitness).unwrap();
    }
    println!("not solved within 300 generations");
}
