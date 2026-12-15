// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Evolve a network that computes XOR, the sanity benchmark from the NEAT papers.
//!
//! Run with `cargo run --release --example xor [seed]`.

use tyrosine::{NeatConfig, Network, Population};

const CASES: [([f64; 2], f64); 4] = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
];

/// `(4 - Σ|error|)²`, as in the papers. The maximum is 16.
fn fitness(net: &Network) -> f64 {
    let error: f64 = CASES
        .iter()
        .map(|(input, target)| (net.activate(input).unwrap()[0] - target).abs())
        .sum();
    (4.0 - error).powi(2)
}

/// Solved when every output is on the correct side of 0.5.
fn solves(net: &Network) -> bool {
    CASES
        .iter()
        .all(|(input, target)| (net.activate(input).unwrap()[0] > 0.5) == (*target > 0.5))
}

fn main() {
    let seed = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut pop =
        Population::new(2, 1, 150, seed, NeatConfig::default()).expect("valid configuration");

    for _ in 0..300 {
        let fitness: Vec<f64> = (0..pop.size())
            .map(|i| fitness(pop.network(i).unwrap()))
            .collect();
        let best = (0..pop.size())
            .max_by(|&a, &b| fitness[a].total_cmp(&fitness[b]))
            .unwrap();
        println!(
            "generation {:3}: best fitness {:6.3}, {:2} species",
            pop.generation(),
            fitness[best],
            pop.num_species()
        );

        if let Some(winner) = (0..pop.size()).find(|&i| solves(pop.network(i).unwrap())) {
            println!(
                "solved in generation {} by individual at position {winner}",
                pop.generation()
            );
            return;
        }
        pop.evolve(&fitness).unwrap();
    }
    println!("not solved within 300 generations");
}
