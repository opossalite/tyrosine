// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Determinism test (c) of the plan: activation gives identical results with one thread
//! and with many.

use std::sync::{Condvar, Mutex};
use std::time::Duration;

use tyrosine::{Lineage, LineageConfig, Network, Project, TyrosineError};

const SIZE: usize = 300;
const INPUTS: usize = 4;
const OUTPUTS: usize = 3;

/// A lineage that has evolved for a while, so the networks differ in size and shape.
fn grown_lineage() -> Lineage {
    let config = LineageConfig::new(INPUTS, OUTPUTS)
        .population_size(SIZE)
        .seed(17);
    let mut lineage = Project::temporary()
        .unwrap()
        .create_lineage("000001", config)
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

#[test]
fn evolve_with_parallel_scores_on_several_threads_with_identical_results() {
    let score = |network: &Network| {
        let out = network.activate(&[0.3, -1.2, 0.8, 2.0]);
        out[0] - out[1] + 0.5 * out[2]
    };
    // The reference: scored on this thread.
    let mut sequential = grown_lineage();
    let mut expected = Vec::new();
    for _ in 0..5 {
        expected.push(sequential.evolve_with(score).unwrap());
    }
    for threads in [1, 2, 3, 8, 32] {
        let mut run = grown_lineage();
        let summaries: Vec<_> = with_threads(threads, || {
            (0..5)
                .map(|_| run.evolve_with_parallel(score).unwrap())
                .collect()
        });
        assert_eq!(summaries, expected, "{threads} threads");
        assert_eq!(
            run.current().info(),
            sequential.current().info(),
            "{threads} threads"
        );
    }

    // It really runs in parallel: the first two calls wait until both have started, which
    // can only happen on two threads. The timeout makes a failure an error, not a hang.
    let started = (Mutex::new(0), Condvar::new());
    let mut run = grown_lineage();
    with_threads(2, || {
        run.evolve_with_parallel(|_| {
            let mut count = started.0.lock().unwrap();
            *count += 1;
            started.1.notify_all();
            let (_count, wait) = started
                .1
                .wait_timeout_while(count, Duration::from_secs(30), |count| *count < 2)
                .unwrap();
            assert!(!wait.timed_out(), "the networks are scored one at a time");
            1.0
        })
        .unwrap();
    });
}
