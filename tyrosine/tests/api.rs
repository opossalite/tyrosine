// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tests of the public `Lineage` API, written against public items only.

use tyrosine::{
    GenomeView, Lineage, LineageConfig, NeatConfig, Network, NodeKind, Parents, Project,
    TyrosineError,
};

const SIZE: usize = 40;

fn config(seed: u64) -> LineageConfig {
    LineageConfig::new(3, 2).population(SIZE).seed(seed)
}

/// A new lineage in its own temporary project (kept alive by the lineage).
fn lineage_with_seed(seed: u64) -> Lineage {
    Project::temporary()
        .unwrap()
        .create_lineage(config(seed))
        .unwrap()
}

fn inputs(rows: usize) -> Vec<Vec<f64>> {
    (0..rows)
        .map(|i| vec![i as f64 * 0.1, 1.0 - i as f64 * 0.05, -0.5])
        .collect()
}

/// Fitness from the networks' outputs, so it depends on the population.
fn fitness(lineage: &Lineage) -> Vec<f64> {
    lineage
        .activate_all(&inputs(SIZE))
        .unwrap()
        .iter()
        .map(|o| o[0] * 5.0 - o[1] * 3.0)
        .collect()
}

fn evolve(lineage: &mut Lineage, generations: usize) {
    for _ in 0..generations {
        let f = fitness(lineage);
        lineage.evolve(&f).unwrap();
    }
}

#[test]
fn batch_activation_equals_one_by_one() {
    let mut lineage = lineage_with_seed(1);
    evolve(&mut lineage, 8); // grow some structure first
    let batch = lineage.activate_all(&inputs(SIZE)).unwrap();
    assert_eq!(batch.len(), SIZE);
    for (position, row) in inputs(SIZE).iter().enumerate() {
        let single = lineage.current()[position].activate(row);
        assert_eq!(batch[position], single, "position {position}");
        assert_eq!(batch[position].len(), 2);
    }
}

#[test]
fn flat_and_buffer_activation_agree_with_batch() {
    let mut lineage = lineage_with_seed(2);
    evolve(&mut lineage, 5);
    let rows = inputs(SIZE);
    let batch = lineage.activate_all(&rows).unwrap();

    let flat_in: Vec<f64> = rows.iter().flatten().copied().collect();
    let mut flat_out = vec![0.0; SIZE * 2];
    lineage.activate_all_flat(&flat_in, &mut flat_out).unwrap();
    let expected: Vec<f64> = batch.iter().flatten().copied().collect();
    assert_eq!(flat_out, expected);

    // Iterating the generation and activating into a buffer gives the same.
    let mut out = [0.0; 2];
    for (p, network) in lineage.current().into_iter().enumerate() {
        network.activate_into(&rows[p], &mut out);
        assert_eq!(out[..], batch[p][..]);
    }
}

#[test]
fn activation_errors_are_structured() {
    let lineage = lineage_with_seed(3);
    assert_eq!(
        lineage.activate_all(&inputs(SIZE - 1)),
        Err(TyrosineError::BatchLength {
            expected: SIZE,
            actual: SIZE - 1
        })
    );
    let mut rows = inputs(SIZE);
    rows[5] = vec![1.0, 2.0]; // one value short
    assert_eq!(
        lineage.activate_all(&rows),
        Err(TyrosineError::InputLength {
            expected: 3,
            actual: 2,
            row: Some(5)
        })
    );

    let mut out = vec![0.0; SIZE * 2];
    assert_eq!(
        lineage.activate_all_flat(&[0.0; 10], &mut out),
        Err(TyrosineError::BatchLength {
            expected: SIZE * 3,
            actual: 10
        })
    );
    assert_eq!(
        lineage.activate_all_flat(&vec![0.0; SIZE * 3], &mut [0.0; 4]),
        Err(TyrosineError::BatchLength {
            expected: SIZE * 2,
            actual: 4
        })
    );

    let current = lineage.current();
    assert!(current.network(SIZE).is_none());
    assert!(current.individual(SIZE).is_none());
    assert_eq!(
        current[0].try_activate(&[0.0; 2]),
        Err(TyrosineError::InputLength {
            expected: 3,
            actual: 2,
            row: None
        })
    );
    assert_eq!(
        current[0].try_activate_into(&[0.0; 3], &mut [0.0; 3]),
        Err(TyrosineError::BatchLength {
            expected: 2,
            actual: 3
        })
    );
    // The messages say what is wrong.
    let message = lineage.activate_all(&rows).unwrap_err().to_string();
    assert!(message.contains("row 5"), "{message}");
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn indexing_past_the_population_panics() {
    let lineage = lineage_with_seed(3);
    let _ = &lineage.current()[SIZE];
}

#[test]
fn activation_does_not_affect_evolution() {
    let mut plain = lineage_with_seed(4);
    let mut busy = lineage_with_seed(4);
    for _ in 0..10 {
        // `busy` activates a lot in between; `plain` only activates to get fitness.
        for _ in 0..3 {
            busy.activate_all(&inputs(SIZE)).unwrap();
            for network in busy.current() {
                network.activate(&[0.5, 0.5, 0.5]);
            }
        }
        let f = fitness(&plain);
        assert_eq!(f, fitness(&busy));
        plain.evolve(&f).unwrap();
        busy.evolve(&f).unwrap();
    }
    assert_eq!(plain.current().info(), busy.current().info());
    for (a, b) in plain
        .current()
        .individuals()
        .zip(busy.current().individuals())
    {
        assert_eq!(a.genome(), b.genome());
    }
}

#[test]
fn the_current_generation_describes_itself() {
    let mut lineage = lineage_with_seed(5);
    evolve(&mut lineage, 6);

    assert_eq!(lineage.num_evaluated().unwrap(), 6);
    assert_eq!(lineage.population_size(), SIZE);
    assert_eq!((lineage.num_inputs(), lineage.num_outputs()), (3, 2));
    assert!(lineage.forked_from().is_none());

    let current = lineage.current();
    assert_eq!(current.number(), 6);
    assert_eq!(current.len(), SIZE);
    assert!(current.summary().is_none() && current.best().is_none());
    assert!(current.ranked().is_none() && current.champions(3).is_none());
    for (position, individual) in current.individuals().enumerate() {
        assert_eq!(individual.position(), position);
        assert_eq!(
            individual.fitness(),
            None,
            "the current generation is not evaluated"
        );
        assert_eq!(individual.network(), &current[position]);
        assert_eq!(current.individual(position).unwrap().id(), individual.id());
    }
    let mut ids: Vec<_> = current.individuals().map(|i| i.id()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), SIZE, "IDs are unique");

    // Species partition the population, and agree with the individuals.
    let species = current.species();
    let mut seen = [false; SIZE];
    for s in species {
        assert!(!s.members.is_empty());
        assert_eq!(current.species_by_id(s.id), Some(s));
        assert!(s.share.is_none() && s.offspring.is_none() && s.mean_fitness.is_none());
        for &m in &s.members {
            assert!(!seen[m]);
            seen[m] = true;
            assert_eq!(current.individual(m).unwrap().species(), s.id);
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
    let before: Vec<_> = current.individuals().map(|i| i.id()).collect();
    let f = fitness(&lineage);
    lineage.evolve(&f).unwrap();
    for individual in lineage.current().individuals() {
        if before.contains(&individual.id()) {
            continue; // an elite: unchanged, with its original parents
        }
        match individual.parents() {
            Parents::One(a) => assert!(before.contains(&a)),
            Parents::Two(a, b) => assert!(before.contains(&a) && before.contains(&b) && a != b),
            Parents::None => {}
        }
    }
}

#[test]
fn evaluated_generations_have_fitness_and_a_summary() {
    let mut lineage = lineage_with_seed(8);
    let first = lineage.current().clone();
    let f = fitness(&lineage);
    let summary = lineage.evolve(&f).unwrap();
    evolve(&mut lineage, 3);

    let read = lineage.generation(0).unwrap();
    assert_eq!(read.number(), 0);
    assert_eq!(read.summary(), Some(&summary));
    assert_eq!(read.best().unwrap().id(), summary.best_id);
    assert_eq!(read.best().unwrap().fitness(), Some(summary.best_fitness));

    // Ranked: every individual once, fitness descending, position ascending on ties.
    let ranked = read.ranked().unwrap();
    assert_eq!(ranked.len(), read.len());
    assert_eq!(ranked[0].id(), summary.best_id);
    assert!(ranked.windows(2).all(|w| {
        let (a, b) = (w[0].fitness().unwrap(), w[1].fitness().unwrap());
        a > b || (a == b && w[0].position() < w[1].position())
    }));
    let champions = read.champions(3).unwrap();
    assert_eq!(champions.len(), 3);
    assert!(champions.iter().zip(&ranked).all(|(c, r)| c.id() == r.id()));
    assert_eq!(read.champions(usize::MAX).unwrap().len(), read.len());
    for (i, (a, b)) in read.individuals().zip(first.individuals()).enumerate() {
        assert_eq!(a.fitness(), Some(f[i]));
        assert_eq!(
            (a.id(), a.parents(), a.species()),
            (b.id(), b.parents(), b.species())
        );
        assert_eq!(a.network(), b.network());
    }
    let shares: f64 = read
        .species()
        .iter()
        .map(|s| s.offspring.unwrap() as f64)
        .sum();
    assert_eq!(
        shares, SIZE as f64,
        "every next individual comes from a species"
    );
    assert!(matches!(
        lineage.generation(4),
        Err(TyrosineError::GenerationNotFound { generation: 4, .. })
    ));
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
fn genomes_and_standalone_networks() {
    let mut lineage = lineage_with_seed(6);
    evolve(&mut lineage, 20);
    for individual in lineage.current().individuals() {
        check_genome(&individual.genome(), 3, 2);
    }
    // Structure has grown beyond the initial fully connected networks (3 + 1 inputs × 2).
    assert!(
        lineage
            .current()
            .individuals()
            .any(|i| i.genome().connections.len() > 8)
    );

    // A copied network keeps working, unchanged, after the lineage moves on.
    let net: Network = lineage.current()[0].clone();
    let before = net.activate(&[0.1, 0.2, 0.3]);
    let f = fitness(&lineage);
    lineage.evolve(&f).unwrap();
    assert_eq!(net.activate(&[0.1, 0.2, 0.3]), before);
    assert_eq!((net.num_inputs(), net.num_outputs()), (3, 2));
}

#[test]
fn views_can_be_serialized() {
    // Views are sent to other processes by the server, so they must round-trip.
    let mut lineage = lineage_with_seed(7);
    evolve(&mut lineage, 2);
    let genome = lineage.current().individual(0).unwrap().genome();
    assert_eq!(rmp_serde_roundtrip(&genome), genome);
    let info = lineage.generation(1).unwrap().info();
    assert_eq!(rmp_serde_roundtrip(&info), info);
    let current = lineage.current().info();
    assert_eq!(rmp_serde_roundtrip(&current), current);
    let summary = lineage.summary().unwrap();
    assert_eq!(rmp_serde_roundtrip(&summary), summary);
    let best = lineage.generation(1).unwrap().best().unwrap().id();
    let ancestry = lineage.ancestry(best).unwrap();
    assert_eq!(rmp_serde_roundtrip(&ancestry), ancestry);
}

/// A round trip through MessagePack, the format the server uses.
fn rmp_serde_roundtrip<T>(value: &T) -> T
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    let bytes = rmp_serde::to_vec_named(value).unwrap();
    rmp_serde::from_slice(&bytes).unwrap()
}

/// A lineage with a species target, reopened partway, continues exactly as one that was
/// never closed: the moving threshold is saved with each generation.
#[test]
fn a_species_target_survives_reopening() {
    let config = LineageConfig::new(3, 2)
        .population(SIZE)
        .seed(11)
        .neat(NeatConfig {
            compatibility_threshold: 0.5,
            target_species: Some(4),
            ..NeatConfig::default()
        });
    let project = Project::temporary().unwrap();
    let mut reference = project.create_lineage(config.clone()).unwrap();
    let mut reopened = project.create_lineage(config).unwrap();
    let id = reopened.id().clone();
    let mut species_counts = Vec::new();
    for generation in 0..20 {
        if generation == 10 {
            drop(reopened);
            reopened = project.lineage(&id).unwrap();
        }
        let f = fitness(&reference);
        assert_eq!(fitness(&reopened), f, "generation {generation}");
        species_counts.push(reference.current().species().len());
        reference.evolve(&f).unwrap();
        reopened.evolve(&f).unwrap();
    }
    assert_eq!(reopened.current().info(), reference.current().info());
    assert_ne!(
        species_counts.first(),
        species_counts.last(),
        "the species count moved: {species_counts:?}"
    );
}

/// The score `fitness` gives, for one network.
fn score(network: &Network) -> f64 {
    let i = SIZE as f64; // any fixed input works; this one is not in `inputs`
    let o = network.activate(&[i * 0.01, 0.3, -0.5]);
    o[0] * 5.0 - o[1] * 3.0
}

#[test]
fn evolve_with_is_the_same_as_scoring_by_hand() {
    let mut with = lineage_with_seed(9);
    let mut by_hand = lineage_with_seed(9);

    for generation in 0..12 {
        let fitness: Vec<f64> = by_hand.current().networks().map(score).collect();
        let best = (0..SIZE)
            .find(|&p| fitness[p] == fitness.iter().copied().fold(f64::MIN, f64::max))
            .unwrap();
        let best_network = by_hand.current()[best].clone();
        let num_species = by_hand.current().species().len();
        let expected = by_hand.evolve(&fitness).unwrap();

        let summary = with.evolve_with(score).unwrap();
        assert_eq!(summary, expected);
        assert_eq!(summary.generation, generation);
        assert_eq!(summary.num_species, num_species);
        assert_eq!(summary.best_position, best);
        assert_eq!(summary.best, best_network);
    }
    assert_eq!(with.current().info(), by_hand.current().info());
}

#[test]
fn evolve_with_refuses_bad_scores() {
    let mut lineage = lineage_with_seed(4);
    let before = lineage.current().info();
    let mut calls = 0;
    let result = lineage.evolve_with(|_| {
        calls += 1;
        if calls == 7 { f64::NAN } else { 1.0 }
    });
    assert!(matches!(
        result,
        Err(TyrosineError::NonFiniteFitness { position: 6, .. })
    ));
    assert_eq!(
        calls, SIZE,
        "every network is scored before anything is checked"
    );
    assert_eq!(lineage.current().info(), before, "nothing changed");
    assert_eq!(lineage.num_evaluated().unwrap(), 0);
}
