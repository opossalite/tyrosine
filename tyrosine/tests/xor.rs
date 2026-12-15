// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The main regression test: NEAT must reliably solve XOR (plan §4).

use tyrosine::{NeatConfig, Network, Population};

const CASES: [([f64; 2], f64); 4] = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
];

fn fitness(net: &Network) -> f64 {
    let error: f64 = CASES
        .iter()
        .map(|(input, target)| (net.activate(input).unwrap()[0] - target).abs())
        .sum();
    (4.0 - error).powi(2)
}

fn solves(net: &Network) -> bool {
    CASES
        .iter()
        .all(|(input, target)| (net.activate(input).unwrap()[0] > 0.5) == (*target > 0.5))
}

/// The generation in which XOR was first solved, if within `limit`.
fn solve(seed: u64, limit: u64) -> Option<u64> {
    let mut pop = Population::new(2, 1, 150, seed, NeatConfig::default()).unwrap();
    while pop.generation() <= limit {
        if (0..pop.size()).any(|i| solves(pop.network(i).unwrap())) {
            return Some(pop.generation());
        }
        let f: Vec<f64> = (0..pop.size())
            .map(|i| fitness(pop.network(i).unwrap()))
            .collect();
        pop.evolve(&f).unwrap();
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
