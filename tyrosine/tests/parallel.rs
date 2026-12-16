// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Determinism test (c) of the plan: activation gives identical results with one thread
//! and with many. Only built with `--features parallel`.

#![cfg(feature = "parallel")]

use tyrosine::{Lineage, LineageConfig, Project, TyrosineError};

const SIZE: usize = 300;
const INPUTS: usize = 4;
const OUTPUTS: usize = 3;

/// A lineage that has evolved for a while, so the networks differ in size and shape.
fn grown_lineage() -> Lineage {
    let config = LineageConfig::new(INPUTS, OUTPUTS)
        .population(SIZE)
        .seed(17);
    let mut lineage = Project::temporary()
        .unwrap()
        .create_lineage(config)
        .unwrap();
    for g in 0..25 {
        let fitness: Vec<f64> = (0..SIZE).map(|i| ((i * 31 + g * 7) % 53) as f64).collect();
        lineage.evolve(&fitness).unwrap();
    }
    lineage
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
    let run = grown_lineage();
    let rows = rows();
    // The reference: each network on its own, on this thread.
    let reference: Vec<Vec<f64>> = (0..SIZE)
        .map(|i| run.current()[i].activate(&rows[i]))
        .collect();
    assert!(
        reference
            .iter()
            .any(|r| r.iter().any(|v| *v != reference[0][0])),
        "the outputs differ between individuals, so the test can tell positions apart"
    );

    let flat_inputs: Vec<f64> = rows.iter().flatten().copied().collect();

    for threads in [1, 2, 3, 8, 32] {
        let (batch, flat) = with_threads(threads, || {
            let batch = run.activate_all(&rows).unwrap();
            let mut flat = vec![0.0; SIZE * OUTPUTS];
            run.activate_all_flat(&flat_inputs, &mut flat).unwrap();
            (batch, flat)
        });
        // Bit-identical, not just close.
        assert_eq!(batch, reference, "activate_all, {threads} threads");
        assert_eq!(
            flat,
            reference.iter().flatten().copied().collect::<Vec<_>>(),
            "activate_all_flat, {threads} threads"
        );
    }
}

#[test]
fn errors_do_not_depend_on_the_thread_count() {
    let run = grown_lineage();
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
        let result = with_threads(threads, || run.activate_all(&bad));
        assert_eq!(result, expected, "{threads} threads");
    }
}

#[test]
fn evolution_is_unaffected_by_parallel_activation() {
    // Two identical lineages: one activated on 8 threads, one on 1. Fitness comes from the
    // activations, so any difference would show up in the populations.
    let evolve = |threads: usize| {
        with_threads(threads, || {
            let mut run = grown_lineage();
            let rows = rows();
            for _ in 0..5 {
                let fitness: Vec<f64> = run
                    .activate_all(&rows)
                    .unwrap()
                    .iter()
                    .map(|o| o[0] - o[1] + 0.5 * o[2])
                    .collect();
                run.evolve(&fitness).unwrap();
            }
            (
                run.current().info(),
                run.current()
                    .individuals()
                    .map(|i| i.genome())
                    .collect::<Vec<_>>(),
            )
        })
    };
    assert_eq!(evolve(1), evolve(8));
}
