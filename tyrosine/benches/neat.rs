// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Benchmarks: `cargo bench` (add `--features parallel` to compare parallel activation).
//!
//! Populations are first grown for a while, so the networks have realistic structure.

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Instant;
use tyrosine::{NeatConfig, Persistence, Run, RunConfig};

const INPUTS: usize = 6;
const OUTPUTS: usize = 2;

/// Fitness that depends on the position only, so every generation costs the same to
/// produce and the benchmark does not include any evaluation.
fn fitness(size: usize, salt: usize) -> Vec<f64> {
    (0..size)
        .map(|i| ((i * 37 + salt * 11) % size) as f64)
        .collect()
}

/// A run that has been evolved for `generations` generations.
fn grown_run(size: usize, generations: usize, neat: NeatConfig) -> Run {
    let config = RunConfig {
        num_inputs: INPUTS,
        num_outputs: OUTPUTS,
        population_size: size,
        seed: 1,
        neat,
    };
    let mut run = Run::create(config, Persistence::InMemory).unwrap();
    for g in 0..generations {
        run.evolve(&fitness(size, g)).unwrap();
    }
    run
}

/// Settings that make genomes grow quickly, to measure large networks.
fn growing() -> NeatConfig {
    NeatConfig {
        add_node_rate: 0.3,
        add_connection_rate: 0.5,
        ..NeatConfig::default()
    }
}

fn mean_connections(run: &Run) -> f64 {
    let total: usize = (0..run.info().config.population_size)
        .map(|p| run.genome(p).unwrap().connections.len())
        .sum();
    total as f64 / run.info().config.population_size as f64
}

fn evolve(c: &mut Criterion) {
    // Evolving makes genomes grow, so timing a long loop would measure growth. Instead,
    // every sample starts from a freshly grown population and times a few generations.
    const STEPS: usize = 5;
    let mut group = c.benchmark_group("evolve one generation");
    group.sample_size(10);
    for size in [150, 1000] {
        for (name, neat, generations) in [
            ("default", NeatConfig::default(), 30),
            ("large genomes", growing(), 60),
        ] {
            let probe = grown_run(size, generations, neat.clone());
            println!(
                "{name}/{size}: {:.0} connections per genome on average",
                mean_connections(&probe)
            );
            group.bench_function(BenchmarkId::new(name, size), |b| {
                b.iter_custom(|iters| {
                    let mut run = grown_run(size, generations, neat.clone());
                    let start = Instant::now();
                    for step in 0..STEPS {
                        run.evolve(black_box(&fitness(size, generations + step)))
                            .unwrap();
                    }
                    start.elapsed().mul_f64(iters as f64 / STEPS as f64)
                });
            });
        }
    }
    group.finish();
}

fn activate(c: &mut Criterion) {
    let mut group = c.benchmark_group("activate whole population");
    for size in [150, 1000] {
        for (name, neat, generations) in [
            ("default", NeatConfig::default(), 30),
            ("large genomes", growing(), 60),
        ] {
            let run = grown_run(size, generations, neat);
            let inputs: Vec<f64> = (0..size * INPUTS).map(|i| (i as f64 * 0.1).sin()).collect();
            let mut outputs = vec![0.0; size * OUTPUTS];
            group.bench_function(BenchmarkId::new(name, size), |b| {
                b.iter(|| {
                    run.activate_flat(black_box(&inputs), &mut outputs).unwrap();
                    black_box(&outputs);
                });
            });
        }
    }
    group.finish();
}

fn create(c: &mut Criterion) {
    c.bench_function("create run of 1000", |b| {
        b.iter_batched(
            || RunConfig {
                num_inputs: INPUTS,
                num_outputs: OUTPUTS,
                population_size: 1000,
                seed: 1,
                neat: NeatConfig::default(),
            },
            |config| Run::create(config, Persistence::InMemory).unwrap(),
            BatchSize::SmallInput,
        );
    });
}

criterion_group!(benches, evolve, activate, create);
criterion_main!(benches);
