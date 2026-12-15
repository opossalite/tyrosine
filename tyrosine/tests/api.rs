// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tests of the public `Run` API, written against public items only.

use tyrosine::{GenomeView, NeatConfig, NodeKind, Parents, Project, Run, RunConfig, TyrosineError};

const SIZE: usize = 40;

fn run_with_seed(seed: u64) -> Run {
    let config = RunConfig {
        num_inputs: 3,
        num_outputs: 2,
        population_size: SIZE,
        seed,
        neat: NeatConfig::default(),
    };
    Run::new(config).unwrap()
}

fn inputs(rows: usize) -> Vec<Vec<f64>> {
    (0..rows)
        .map(|i| vec![i as f64 * 0.1, 1.0 - i as f64 * 0.05, -0.5])
        .collect()
}

/// Fitness from the networks' outputs, so it depends on the population.
fn fitness(run: &Run) -> Vec<f64> {
    run.activate_all(&inputs(SIZE))
        .unwrap()
        .iter()
        .map(|o| o[0] * 5.0 - o[1] * 3.0)
        .collect()
}

#[test]
fn batch_activation_equals_one_by_one() {
    let mut run = run_with_seed(1);
    for _ in 0..8 {
        let f = fitness(&run);
        run.evolve(&f).unwrap(); // grow some structure first
    }
    let batch = run.activate_all(&inputs(SIZE)).unwrap();
    assert_eq!(batch.len(), SIZE);
    for (position, row) in inputs(SIZE).iter().enumerate() {
        let single = run.network(position).unwrap().activate(row);
        assert_eq!(batch[position], single, "position {position}");
        assert_eq!(batch[position].len(), 2);
    }
}

#[test]
fn flat_and_single_activation_agree_with_batch() {
    let mut run = run_with_seed(2);
    for _ in 0..5 {
        let f = fitness(&run);
        run.evolve(&f).unwrap();
    }
    let rows = inputs(SIZE);
    let batch = run.activate_all(&rows).unwrap();

    let flat_in: Vec<f64> = rows.iter().flatten().copied().collect();
    let mut flat_out = vec![0.0; SIZE * 2];
    run.activate_all_flat(&flat_in, &mut flat_out).unwrap();
    let expected: Vec<f64> = batch.iter().flatten().copied().collect();
    assert_eq!(flat_out, expected);

    // One network at a time gives the same as the whole population.
    for p in [0, 7, 39] {
        assert_eq!(run.activate(p, &rows[p]).unwrap(), batch[p]);
    }
}

#[test]
fn activation_errors_are_structured() {
    let run = run_with_seed(3);
    assert_eq!(
        run.activate_all(&inputs(SIZE - 1)),
        Err(TyrosineError::BatchLength {
            expected: SIZE,
            actual: SIZE - 1
        })
    );
    let mut rows = inputs(SIZE);
    rows[5] = vec![1.0, 2.0]; // one value short
    assert_eq!(
        run.activate_all(&rows),
        Err(TyrosineError::InputLength {
            expected: 3,
            actual: 2,
            row: Some(5)
        })
    );

    let mut out = vec![0.0; SIZE * 2];
    assert_eq!(
        run.activate_all_flat(&[0.0; 10], &mut out),
        Err(TyrosineError::BatchLength {
            expected: SIZE * 3,
            actual: 10
        })
    );
    assert_eq!(
        run.activate_all_flat(&vec![0.0; SIZE * 3], &mut [0.0; 4]),
        Err(TyrosineError::BatchLength {
            expected: SIZE * 2,
            actual: 4
        })
    );

    assert_eq!(
        run.activate(SIZE, &[0.0; 3]),
        Err(TyrosineError::PositionOutOfRange {
            position: SIZE,
            size: SIZE
        })
    );
    assert_eq!(
        run.activate(0, &[0.0; 2]),
        Err(TyrosineError::InputLength {
            expected: 3,
            actual: 2,
            row: None
        })
    );
    assert!(matches!(
        run.individual(SIZE),
        Err(TyrosineError::PositionOutOfRange { .. })
    ));
    assert!(matches!(
        run.genome(SIZE),
        Err(TyrosineError::PositionOutOfRange { .. })
    ));
    assert!(matches!(
        run.network(SIZE),
        Err(TyrosineError::PositionOutOfRange { .. })
    ));
    // The messages say what is wrong.
    let message = run.activate_all(&rows).unwrap_err().to_string();
    assert!(message.contains("row 5"), "{message}");
}

#[test]
fn activation_does_not_affect_evolution() {
    let mut plain = run_with_seed(4);
    let mut busy = run_with_seed(4);
    for _ in 0..10 {
        // `busy` activates a lot in between; `plain` only activates to get fitness.
        for _ in 0..3 {
            busy.activate_all(&inputs(SIZE)).unwrap();
        }
        let f = fitness(&plain);
        assert_eq!(f, fitness(&busy));
        plain.evolve(&f).unwrap();
        busy.evolve(&f).unwrap();
    }
    for p in 0..SIZE {
        assert_eq!(plain.genome(p), busy.genome(p));
    }
    assert_eq!(plain.individuals(), busy.individuals());
}

#[test]
fn views_describe_the_current_generation() {
    let mut run = run_with_seed(5);
    for _ in 0..6 {
        let f = fitness(&run);
        run.evolve(&f).unwrap();
    }

    let info = run.info();
    assert_eq!(info.id, "memory");
    assert_eq!(info.generation, 6);
    assert_eq!(info.config.population_size, SIZE);
    assert!(!info.persistent && !info.finalized && info.forked_from.is_none());

    let individuals = run.individuals();
    assert_eq!(individuals.len(), SIZE);
    for (position, view) in individuals.iter().enumerate() {
        assert_eq!(view.position, position);
        assert_eq!(
            view.fitness, None,
            "the current generation is not evaluated"
        );
        assert_eq!(&run.individual(position).unwrap(), view);
    }
    let mut ids: Vec<_> = individuals.iter().map(|i| i.id).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), SIZE, "IDs are unique");

    // Species partition the population, and agree with the individuals.
    let species = run.species();
    assert_eq!(species.len(), info.num_species);
    let mut seen = [false; SIZE];
    for s in &species {
        assert!(!s.members.is_empty());
        for &m in &s.members {
            assert!(!seen[m]);
            seen[m] = true;
            assert_eq!(individuals[m].species_id, s.id);
        }
    }
    assert!(seen.iter().all(|&x| x));
    assert!(
        species
            .windows(2)
            .all(|w| w[0].created_generation <= w[1].created_generation)
    );

    // After evolving, parents are individuals of the previous generation, unless the
    // individual is a carried-over elite.
    let before: Vec<_> = run.individuals().iter().map(|i| i.id).collect();
    let f = fitness(&run);
    run.evolve(&f).unwrap();
    for view in run.individuals() {
        if before.contains(&view.id) {
            continue; // an elite: unchanged, with its original parents
        }
        match view.parents {
            Parents::One(a) => assert!(before.contains(&a)),
            Parents::Two(a, b) => assert!(before.contains(&a) && before.contains(&b) && a != b),
            Parents::None => {}
        }
    }
}

fn check_genome(view: &GenomeView, num_inputs: usize, num_outputs: usize) {
    assert!(view.nodes.windows(2).all(|w| w[0].id < w[1].id));
    assert!(
        view.connections
            .windows(2)
            .all(|w| w[0].innovation < w[1].innovation)
    );
    let count = |kind| view.nodes.iter().filter(|n| n.kind == kind).count();
    assert_eq!(count(NodeKind::Bias), 1);
    assert_eq!(count(NodeKind::Input), num_inputs);
    assert_eq!(count(NodeKind::Output), num_outputs);
    assert_eq!(view.nodes[0].kind, NodeKind::Bias);
    for c in &view.connections {
        let kind = |id| view.nodes.iter().find(|n| n.id == id).unwrap().kind;
        assert!(!matches!(kind(c.target), NodeKind::Bias | NodeKind::Input));
        let _ = kind(c.source); // both endpoints exist
        assert!(c.weight.is_finite());
    }
}

#[test]
fn genome_views_and_standalone_networks() {
    let mut run = run_with_seed(6);
    for _ in 0..20 {
        let f = fitness(&run);
        run.evolve(&f).unwrap();
    }
    for position in 0..SIZE {
        check_genome(&run.genome(position).unwrap(), 3, 2);
    }
    // Structure has grown beyond the initial fully connected networks (3 + 1 inputs × 2).
    assert!((0..SIZE).any(|p| run.genome(p).unwrap().connections.len() > 8));

    // A copied network keeps working, unchanged, after the run moves on.
    let net = run.network(0).unwrap();
    let before = net.activate(&[0.1, 0.2, 0.3]);
    let f = fitness(&run);
    run.evolve(&f).unwrap();
    assert_eq!(net.activate(&[0.1, 0.2, 0.3]), before);
    assert_eq!((net.num_inputs(), net.num_outputs()), (3, 2));
}

#[test]
fn views_can_be_serialized() {
    // Views are sent to other processes by the server, so they must round-trip.
    let run = run_with_seed(7);
    let genome = run.genome(0).unwrap();
    let bytes = rmp_serde_roundtrip(&genome);
    assert_eq!(bytes, genome);
    let info = run.info();
    assert_eq!(rmp_serde_roundtrip(&info), info);
    assert_eq!(rmp_serde_roundtrip(&run.individuals()), run.individuals());
    assert_eq!(rmp_serde_roundtrip(&run.species()), run.species());
}

/// A round trip through MessagePack, the format the server uses.
fn rmp_serde_roundtrip<T>(value: &T) -> T
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    let bytes = rmp_serde::to_vec_named(value).unwrap();
    rmp_serde::from_slice(&bytes).unwrap()
}

/// A run with a species target, saved to disk and reopened partway, continues exactly as
/// the same run kept in memory: the moving threshold is saved with each generation.
#[test]
fn a_species_target_survives_reopening() {
    let root = std::env::temp_dir().join(format!("tyrosine-target-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let config = RunConfig {
        num_inputs: 3,
        num_outputs: 2,
        population_size: SIZE,
        seed: 11,
        neat: NeatConfig {
            compatibility_threshold: 0.5,
            target_species: Some(4),
            ..NeatConfig::default()
        },
    };
    let mut reference = Run::new(config.clone()).unwrap();
    let mut saved = Project::open_or_create(root.clone())
        .unwrap()
        .create_run(config)
        .unwrap();
    let id = saved.id().to_owned();
    let mut species_counts = Vec::new();
    for generation in 0..20 {
        if generation == 10 {
            drop(saved);
            saved = Project::open(&root).unwrap().open_run(&id).unwrap();
        }
        let f = fitness(&reference);
        assert_eq!(fitness(&saved), f, "generation {generation}");
        species_counts.push(reference.info().num_species);
        reference.evolve(&f).unwrap();
        saved.evolve(&f).unwrap();
    }
    assert_eq!(saved.info().num_species, reference.info().num_species);
    assert_eq!(saved.individuals(), reference.individuals());
    assert_eq!(saved.species(), reference.species());
    assert_ne!(
        species_counts.first(),
        species_counts.last(),
        "the species count moved: {species_counts:?}"
    );
    drop(saved);
    let _ = std::fs::remove_dir_all(&root);
}

/// The score `fitness` gives, for one network.
fn score(network: &tyrosine::Network) -> f64 {
    let i = SIZE as f64; // any fixed input works; this one is not in `inputs`
    let o = network.activate(&[i * 0.01, 0.3, -0.5]);
    o[0] * 5.0 - o[1] * 3.0
}

#[test]
fn evolve_with_is_the_same_as_scoring_by_hand() {
    let root = std::env::temp_dir().join(format!("tyrosine-evolve-with-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let project = Project::open_or_create(root.clone()).unwrap();
    let mut with = project
        .create_run(RunConfig::new(3, 2).population(SIZE).seed(9))
        .unwrap();
    let mut by_hand = run_with_seed(9);

    for generation in 0..12 {
        let fitness: Vec<f64> = (0..SIZE)
            .map(|p| score(&by_hand.network(p).unwrap()))
            .collect();
        let best = (0..SIZE)
            .find(|&p| fitness[p] == fitness.iter().copied().fold(f64::MIN, f64::max))
            .unwrap();
        let best_network = by_hand.network(best).unwrap();
        let num_species = by_hand.num_species();
        by_hand.evolve(&fitness).unwrap();

        let report = with.evolve_with(score).unwrap();
        assert_eq!(report.generation, generation);
        assert_eq!(report.num_species, num_species);
        assert_eq!(report.best, best_network);

        // The report agrees with what was saved.
        let saved = project.generation(with.id(), generation).unwrap().summary;
        assert_eq!(report.best_fitness, saved.best_fitness);
        assert_eq!(report.mean_fitness, saved.mean_fitness);
    }
    assert_eq!(with.individuals(), by_hand.individuals());
    drop(with);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn evolve_with_refuses_bad_scores_and_finished_runs() {
    let mut run = run_with_seed(4);
    let before = run.individuals();
    let mut calls = 0;
    let result = run.evolve_with(|_| {
        calls += 1;
        if calls == 7 { f64::NAN } else { 1.0 }
    });
    assert!(matches!(
        result,
        Err(TyrosineError::NonFiniteFitness { .. })
    ));
    assert_eq!(
        calls, SIZE,
        "every network is scored before anything is checked"
    );
    assert_eq!(run.individuals(), before, "nothing changed");
    assert_eq!(run.generation(), 0);

    run.finish(&vec![1.0; SIZE]).unwrap();
    assert_eq!(run.evolve_with(|_| 1.0), Err(TyrosineError::RunFinalized));
}
