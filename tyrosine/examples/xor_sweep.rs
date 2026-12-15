// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Measure how reliably XOR is solved over many seeds.
//!
//! Run with `cargo run --release --example xor_sweep [first_seed] [count] [limit]`
//! (defaults: 200, 200, 100). Use seeds that the regression test (0..20) does not use.
//! Reference at the time of writing (seeds 200..400, limit 100): 97% solved, median
//! generation about 44; all solved within 300 generations.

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

fn main() {
    let arg = |i: usize, default: u64| {
        std::env::args()
            .nth(i)
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    };
    let (first, count, limit) = (arg(1, 200), arg(2, 200), arg(3, 100));

    let mut solved: Vec<u64> = (first..first + count)
        .filter_map(|seed| solve(seed, limit))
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
