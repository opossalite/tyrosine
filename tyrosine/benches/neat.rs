// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Benchmarks: `cargo bench` (add `--features parallel` to compare parallel activation).
//!
//! Populations are first grown for a while, so the networks have realistic structure.

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Instant;
use tyrosine::{Lineage, LineageConfig, NeatConfig, Project};

const INPUTS: usize = 6;
const OUTPUTS: usize = 2;

/// Fitness that depends on the position only, so every generation costs the same to
/// produce and the benchmark does not include any evaluation.
fn fitness(size: usize, salt: usize) -> Vec<f64> {
    (0..size)
        .map(|i| ((i * 37 + salt * 11) % size) as f64)
        .collect()
}

/// A lineage, in a temporary project, that has been evolved for `generations`
/// generations. Every `evolve` saves its generation, so the evolve benchmark includes
/// encoding and writing the generation file (without flushing it to disk, as temporary
/// projects do).
fn grown_lineage(size: usize, generations: usize, neat: NeatConfig) -> Lineage {
    let config = LineageConfig::new(INPUTS, OUTPUTS)
        .population(size)
        .seed(1)
        .neat(neat);
    let mut lineage = Project::temporary()
        .unwrap()
        .create_lineage(config)
        .unwrap();
    for g in 0..generations {
        lineage.evolve(&fitness(size, g)).unwrap();
    }
    lineage
}

/// Settings that make genomes grow quickly, to measure large networks.
fn growing() -> NeatConfig {
    NeatConfig {
        add_node_rate: 0.3,
        add_connection_rate: 0.5,
        ..NeatConfig::default()
    }
}

fn mean_connections(lineage: &Lineage) -> f64 {
    let total: usize = lineage
        .current()
        .individuals()
        .map(|i| i.genome().connections.len())
        .sum();
    total as f64 / lineage.population_size() as f64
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
            let probe = grown_lineage(size, generations, neat.clone());
            println!(
                "{name}/{size}: {:.0} connections per genome on average",
                mean_connections(&probe)
            );
            group.bench_function(BenchmarkId::new(name, size), |b| {
                b.iter_custom(|iters| {
                    let mut run = grown_lineage(size, generations, neat.clone());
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
            let run = grown_lineage(size, generations, neat);
            let inputs: Vec<f64> = (0..size * INPUTS).map(|i| (i as f64 * 0.1).sin()).collect();
            let mut outputs = vec![0.0; size * OUTPUTS];
            group.bench_function(BenchmarkId::new(name, size), |b| {
                b.iter(|| {
                    run.activate_all_flat(black_box(&inputs), &mut outputs)
                        .unwrap();
                    black_box(&outputs);
                });
            });
        }
    }
    group.finish();
}

fn create(c: &mut Criterion) {
    let project = Project::temporary().unwrap();
    c.bench_function("create lineage of 1000", |b| {
        b.iter_batched(
            || LineageConfig::new(INPUTS, OUTPUTS).population(1000).seed(1),
            |config| project.create_lineage(config).unwrap(),
            BatchSize::SmallInput,
        );
    });
}

criterion_group!(benches, evolve, activate, create);
criterion_main!(benches);
