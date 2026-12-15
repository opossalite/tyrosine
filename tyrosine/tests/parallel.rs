// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Determinism test (c) of the plan: activation gives identical results with one thread
//! and with many. Only built with `--features parallel`.

#![cfg(feature = "parallel")]

use tyrosine::{NeatConfig, Persistence, Run, RunConfig, TyrosineError};

const SIZE: usize = 300;
const INPUTS: usize = 4;
const OUTPUTS: usize = 3;

/// A run that has evolved for a while, so the networks differ in size and shape.
fn grown_run() -> Run {
    let config = RunConfig {
        num_inputs: INPUTS,
        num_outputs: OUTPUTS,
        population_size: SIZE,
        seed: 17,
        neat: NeatConfig::default(),
    };
    let mut run = Run::create(config, Persistence::InMemory).unwrap();
    for g in 0..25 {
        let fitness: Vec<f64> = (0..SIZE).map(|i| ((i * 31 + g * 7) % 53) as f64).collect();
        run.evolve(&fitness).unwrap();
    }
    run
}

fn rows() -> Vec<Vec<f64>> {
    (0..SIZE)
        .map(|i| {
            (0..INPUTS)
                .map(|k| ((i * INPUTS + k) as f64 * 0.731).sin() * 3.0)
                .collect()
        })
        .collect()
}

fn with_threads<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

#[test]
fn activation_is_identical_for_every_thread_count() {
    let run = grown_run();
    let rows = rows();
    // The reference: each network on its own, on this thread.
    let reference: Vec<Vec<f64>> = (0..SIZE)
        .map(|i| run.network(i).unwrap().activate(&rows[i]).unwrap())
        .collect();
    assert!(
        reference
            .iter()
            .any(|r| r.iter().any(|v| *v != reference[0][0])),
        "the outputs differ between individuals, so the test can tell positions apart"
    );

    let flat_inputs: Vec<f64> = rows.iter().flatten().copied().collect();
    let positions = [250, 3, 3, 299, 0, 128, 77];
    let subset_rows: Vec<Vec<f64>> = positions.iter().map(|&p| rows[p].clone()).collect();

    for threads in [1, 2, 3, 8, 32] {
        let (batch, flat, subset) = with_threads(threads, || {
            let batch = run.activate(&rows).unwrap();
            let mut flat = vec![0.0; SIZE * OUTPUTS];
            run.activate_flat(&flat_inputs, &mut flat).unwrap();
            let subset = run.activate_subset(&positions, &subset_rows).unwrap();
            (batch, flat, subset)
        });
        // Bit-identical, not just close.
        assert_eq!(batch, reference, "activate, {threads} threads");
        assert_eq!(
            flat,
            reference.iter().flatten().copied().collect::<Vec<_>>(),
            "activate_flat, {threads} threads"
        );
        let expected: Vec<Vec<f64>> = positions.iter().map(|&p| reference[p].clone()).collect();
        assert_eq!(subset, expected, "activate_subset, {threads} threads");
    }
}

#[test]
fn errors_do_not_depend_on_the_thread_count() {
    let run = grown_run();
    let mut bad = rows();
    // Several bad rows: the error must always be about the first one.
    bad[200] = vec![0.0];
    bad[40] = vec![0.0; INPUTS + 1];
    bad[250] = vec![];
    let expected = Err(TyrosineError::InputLength {
        expected: INPUTS,
        actual: INPUTS + 1,
        row: Some(40),
    });
    for threads in [1, 2, 8, 32] {
        let result = with_threads(threads, || run.activate(&bad));
        assert_eq!(result, expected, "{threads} threads");
    }

    // The same for positions.
    let positions = [1, 2, SIZE, SIZE + 5, 3];
    let rows: Vec<Vec<f64>> = vec![vec![0.0; INPUTS]; positions.len()];
    for threads in [1, 8] {
        let result = with_threads(threads, || run.activate_subset(&positions, &rows));
        assert_eq!(
            result,
            Err(TyrosineError::PositionOutOfRange {
                position: SIZE,
                size: SIZE
            }),
            "{threads} threads"
        );
    }
}

#[test]
fn evolution_is_unaffected_by_parallel_activation() {
    // Two identical runs: one activated on 8 threads, one on 1. Fitness comes from the
    // activations, so any difference would show up in the populations.
    let evolve = |threads: usize| {
        with_threads(threads, || {
            let mut run = grown_run();
            let rows = rows();
            for _ in 0..5 {
                let fitness: Vec<f64> = run
                    .activate(&rows)
                    .unwrap()
                    .iter()
                    .map(|o| o[0] - o[1] + 0.5 * o[2])
                    .collect();
                run.evolve(&fitness).unwrap();
            }
            (
                run.individuals(),
                (0..SIZE)
                    .map(|p| run.genome(p).unwrap())
                    .collect::<Vec<_>>(),
            )
        })
    };
    assert_eq!(evolve(1), evolve(8));
}
