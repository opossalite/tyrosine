// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lineages that start from evolved individuals, and shared files.

use tyrosine::{
    Generation, InitialConnectivity, Lineage, LineageConfig, LineageHistory, NeatConfig, Parents,
    Pick, Project, TyrosineError,
};

/// Settings that grow networks quickly.
fn growing() -> NeatConfig {
    NeatConfig {
        add_node_rate: 0.3,
        add_connection_rate: 0.3,
        ..NeatConfig::default()
    }
}

fn step(lineage: &mut Lineage) {
    let n = lineage.num_inputs();
    lineage
        .evolve_with(|network| {
            let inputs: Vec<f64> = (0..n).map(|i| 0.3 * i as f64 - 0.5).collect();
            let out = network.activate(&inputs);
            out.iter().sum::<f64>()
        })
        .unwrap();
}

fn evolved(project: &Project, inputs: usize, outputs: usize, seed: u64, steps: u64) -> String {
    let config = LineageConfig::new(inputs, outputs)
        .population(40)
        .seed(seed)
        .neat(growing());
    let mut lineage = project.create_lineage(config).unwrap();
    for _ in 0..steps {
        step(&mut lineage);
    }
    lineage.id().clone()
}

fn best(source: &LineageHistory) -> Pick<'_> {
    let generation = source.num_evaluated().unwrap() - 1;
    let individual = source.generation(generation).unwrap().best().unwrap().id();
    Pick {
        source,
        generation,
        individual,
    }
}

fn network(pick: &Pick<'_>) -> tyrosine::Network {
    let generation = pick.source.generation(pick.generation).unwrap();
    let individual = generation
        .individuals()
        .find(|i| i.id() == pick.individual)
        .unwrap();
    individual.network().clone()
}

/// Everything about the networks of a generation.
fn genomes(generation: &Generation) -> Vec<(u64, u64, tyrosine::GenomeView)> {
    generation
        .individuals()
        .map(|i| (i.id(), i.species(), i.genome()))
        .collect()
}

#[test]
fn founders_from_unrelated_lineages() {
    let (home, other) = (Project::temporary().unwrap(), Project::temporary().unwrap());
    // Different shapes, and the same ID "000001" in both projects.
    let a = home.inspect_lineage(evolved(&home, 3, 2, 1, 20)).unwrap();
    let b = other.inspect_lineage(evolved(&other, 5, 1, 2, 20)).unwrap();
    assert_eq!(a.id(), b.id());
    let picks = [best(&a), best(&b), best(&a)]; // picking one twice is fine

    let config = LineageConfig::for_picks(&picks).unwrap().seed(9);
    assert_eq!((config.num_inputs, config.num_outputs), (5, 2));
    assert_eq!(config.population_size, 150);
    assert!((1.0..=3.0).contains(&config.neat.compatibility_threshold));

    let mut lineage = home.create_lineage_from(config.clone(), &picks).unwrap();
    let start = genomes(lineage.current());
    assert_eq!(lineage.current().species().len(), 3);
    for i in lineage.current().individuals() {
        assert_eq!(
            i.species(),
            i.id() % 3,
            "every copy is in its founder's species"
        );
        assert_eq!(i.parents(), Parents::None);
        assert_eq!(i.fitness(), None);
    }

    // The founders compute what they did before; missing inputs and outputs are added at
    // the end.
    let inputs = [0.4, -0.9, 0.2, 1.5, -0.3];
    for (k, pick) in picks.iter().enumerate() {
        let before = network(pick);
        let now = lineage
            .current()
            .individuals()
            .find(|i| i.id() == k as u64)
            .unwrap()
            .network()
            .activate(&inputs);
        let expected = before.activate(&inputs[..before.num_inputs()]);
        for (x, y) in now.iter().zip(&expected) {
            assert!((x - y).abs() < 1e-12, "founder {k}: {x} instead of {y}");
        }
        assert!(now[expected.len()..].iter().all(|&x| x == 0.0));
    }

    let founders = lineage.summary().unwrap().founders;
    assert_eq!(founders.len(), 3);
    for (f, pick) in founders.iter().zip(&picks) {
        assert_eq!((&f.lineage, f.individual), (a.id(), pick.individual));
        let source = pick.source.generation(pick.generation).unwrap();
        assert_eq!(Some(f.fitness), source.best().unwrap().fitness());
    }
    assert_eq!(founders[0].project, folder_name(&home));
    assert_eq!(founders[1].project, folder_name(&other));

    // Deterministic, and independent of its sources from here on.
    let again = other.create_lineage_from(config, &picks).unwrap();
    assert_eq!(genomes(again.current()), start);
    let id = lineage.id().clone();
    drop(lineage);
    home.delete_lineage("000001").unwrap();
    lineage = home.lineage(&id).unwrap();
    assert_eq!(genomes(lineage.current()), start);
    for _ in 0..30 {
        step(&mut lineage);
    }
    let end = genomes(lineage.current());
    // Opening checks every genome, and computes the same generation again.
    drop(lineage);
    let lineage = home.lineage(&id).unwrap();
    assert_eq!(genomes(lineage.current()), end);
    let fork = lineage.fork_from(3).unwrap();
    assert_eq!(fork.summary().unwrap().founders, founders);
}

fn folder_name(project: &Project) -> String {
    let name = project.path().file_name().unwrap();
    name.to_string_lossy().into_owned()
}

#[test]
fn picks_from_one_lineage_still_line_up() {
    let project = Project::temporary().unwrap();
    let source = project
        .inspect_lineage(evolved(&project, 3, 2, 5, 25))
        .unwrap();
    let last = source.generation(24).unwrap();
    let ranked = last.ranked().unwrap();
    let (a, b) = (ranked[0], ranked[20]);
    let picks = [a, b].map(|i| Pick {
        source: &source,
        generation: 24,
        individual: i.id(),
    });
    let config = LineageConfig::for_picks(&picks).unwrap();
    let lineage = project.create_lineage_from(config, &picks).unwrap();
    let new: Vec<_> = (0..2)
        .map(|id| {
            let mut all = lineage.current().individuals();
            all.find(|i| i.id() == id).unwrap()
        })
        .collect();
    let innovations = |i: tyrosine::Individual<'_>| -> Vec<u64> {
        let genome = i.genome();
        genome.connections.iter().map(|c| c.innovation).collect()
    };
    let shared = |x: &[u64], y: &[u64]| x.iter().filter(|i| y.contains(i)).count();
    let (old_a, old_b) = (innovations(a), innovations(b));
    let (new_a, new_b) = (innovations(new[0]), innovations(new[1]));
    assert!(old_a.len() > 10 && shared(&old_a, &old_b) > 6);
    assert_eq!(shared(&new_a, &new_b), shared(&old_a, &old_b));
    // One source keeps its order of genes, so the outputs are bit-identical.
    for (old, new) in [a, b].iter().zip(&new) {
        let inputs = [0.123, -4.5, 0.77];
        assert_eq!(
            old.network().activate(&inputs),
            new.network().activate(&inputs)
        );
    }
}

#[test]
fn impossible_picks_are_refused_and_leave_nothing_behind() {
    let project = Project::temporary().unwrap();
    let small = project
        .inspect_lineage(evolved(&project, 2, 1, 1, 2))
        .unwrap();
    let large = project
        .inspect_lineage(evolved(&project, 4, 3, 1, 2))
        .unwrap();
    let picks = [best(&small), best(&large)];
    for (inputs, outputs) in [(3, 3), (4, 2)] {
        match project.create_lineage_from(LineageConfig::new(inputs, outputs), &picks) {
            Err(TyrosineError::PickShape {
                pick: 1,
                num_inputs: 4,
                num_outputs: 3,
            }) => {}
            other => panic!("{:?}", other.err()),
        }
    }
    let refused = |config: LineageConfig, picks: &[Pick<'_>]| {
        project.create_lineage_from(config, picks).err().unwrap()
    };
    let invalid = |e| matches!(e, TyrosineError::InvalidConfig(_));
    assert!(invalid(refused(LineageConfig::new(4, 3), &[])));
    assert!(invalid(refused(
        LineageConfig::new(4, 3).population(1),
        &picks
    )));
    assert!(invalid(LineageConfig::for_picks(&[]).unwrap_err()));
    let missing = Pick {
        individual: 10_000,
        ..picks[0]
    };
    assert!(matches!(
        refused(LineageConfig::new(4, 3), &[missing]),
        TyrosineError::IndividualNotFound { .. }
    ));
    let missing = Pick {
        generation: 2,
        ..picks[0]
    };
    assert!(matches!(
        refused(LineageConfig::new(4, 3), &[missing]),
        TyrosineError::GenerationNotFound { .. }
    ));
    assert_eq!(project.lineages().unwrap().len(), 2);
    // Every size from the number of picks upwards works.
    for population in 2..12 {
        let config = LineageConfig::new(4, 3).population(population);
        let lineage = project.create_lineage_from(config, &picks).unwrap();
        assert_eq!(lineage.current().species().len(), 2);
    }
}

#[test]
fn a_shared_generation() {
    let sender = Project::temporary().unwrap();
    let id = evolved(&sender, 3, 2, 1, 15);
    let source = sender.inspect_lineage(&id).unwrap();
    let shared = source.generation(9).unwrap();
    let data = source.share_generation(9).unwrap();
    let text = String::from_utf8_lossy(&data);
    assert!(
        !text.contains(&folder_name(&sender)),
        "nothing about the sender's computer"
    );
    drop(sender);

    let receiver = Project::temporary().unwrap();
    let mut first = receiver.import(&data).unwrap();
    let mut second = receiver.import(&data).unwrap();
    assert_eq!(first.config().neat, growing());
    assert_eq!(first.population_size(), 40);
    let species: Vec<Vec<usize>> = shared.species().iter().map(|s| s.members.clone()).collect();
    let now: Vec<Vec<usize>> = first
        .current()
        .species()
        .iter()
        .map(|s| s.members.clone())
        .collect();
    assert_eq!(now, species);
    let inputs = [0.123, -4.5, 0.77];
    for (old, new) in shared.individuals().zip(first.current().individuals()) {
        assert_eq!(
            old.network().activate(&inputs),
            new.network().activate(&inputs)
        );
        assert_eq!(new.id(), new.position() as u64);
    }
    // The records start again.
    assert!(
        first
            .current()
            .species()
            .iter()
            .all(|s| s.best_fitness.is_none())
    );
    let founders = first.summary().unwrap().founders;
    assert_eq!(founders.len(), 40);
    assert_eq!(
        (founders[7].project.as_str(), founders[7].generation),
        ("", 9)
    );
    assert_eq!(
        Some(founders[7].fitness),
        shared.individual(7).unwrap().fitness()
    );
    for _ in 0..10 {
        step(&mut first);
        step(&mut second);
    }
    assert_eq!(genomes(first.current()), genomes(second.current()));
}

#[test]
fn a_shared_individual() {
    let project = Project::temporary().unwrap();
    let source = project
        .inspect_lineage(evolved(&project, 3, 2, 1, 15))
        .unwrap();
    let pick = best(&source);
    let data = source
        .share_individual(pick.generation, pick.individual)
        .unwrap();
    let lineage = project.import(&data).unwrap();
    let inputs = [0.123, -4.5, 0.77];
    assert_eq!(
        lineage.current()[0].activate(&inputs),
        network(&pick).activate(&inputs)
    );
    assert_eq!(lineage.current().species().len(), 1);

    let config = LineageConfig::from_shared(&data).unwrap();
    let larger = project
        .import_with(&data, config.clone().population(77).seed(3))
        .unwrap();
    assert_eq!(larger.current().len(), 77);
    let mut fewer = config;
    fewer.num_inputs = 2;
    assert!(matches!(
        project.import_with(&data, fewer),
        Err(TyrosineError::PickShape { .. })
    ));
    assert!(matches!(
        source.share_individual(pick.generation, 1 << 40),
        Err(TyrosineError::IndividualNotFound { .. })
    ));
    assert!(matches!(
        source.share_generation(15),
        Err(TyrosineError::GenerationNotFound { .. })
    ));
}

#[test]
fn damaged_shared_files_are_errors() {
    let project = Project::temporary().unwrap();
    let source = project
        .inspect_lineage(evolved(&project, 2, 1, 1, 6))
        .unwrap();
    let pick = best(&source);
    let data = source
        .share_individual(pick.generation, pick.individual)
        .unwrap();
    let before = project.lineages().unwrap().len();
    for bad in [&b""[..], b"garbage", &data[..data.len() - 1]] {
        assert!(matches!(
            project.import(bad),
            Err(TyrosineError::Corrupt { .. })
        ));
    }
    assert_eq!(project.lineages().unwrap().len(), before);
    // Any single changed byte gives an error or a lineage that works, never a panic.
    let mut refused = 0;
    for position in 0..data.len() {
        for change in [1u8, 0x80, 0xff] {
            let mut bytes = data.clone();
            bytes[position] ^= change;
            match project.import(&bytes) {
                Ok(mut lineage) if lineage.population_size() <= 1000 => step(&mut lineage),
                Ok(_) => {}
                Err(_) => refused += 1,
            }
        }
    }
    assert!(refused > 500, "only {refused} refused");
}

#[test]
fn labels_dates_and_deleting() {
    let project = Project::temporary().unwrap();
    let lineage = project.create_lineage(LineageConfig::new(2, 1)).unwrap();
    let id = lineage.id().clone();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let summary = lineage.summary().unwrap();
    assert!(now - summary.created_at.unwrap() < 60);
    assert_eq!((summary.name.as_str(), summary.notes.as_str()), ("", ""));

    project
        .set_label(&id, "fast walker", "from\nthe café")
        .unwrap(); // while it is open
    let summary = &project.lineages().unwrap()[0];
    assert_eq!(
        (summary.name.as_str(), summary.notes.as_str()),
        ("fast walker", "from\nthe café")
    );
    assert!(matches!(
        project.delete_lineage(&id),
        Err(TyrosineError::LineageBusy { .. })
    ));
    drop(lineage);
    project.delete_lineage(&id).unwrap();
    assert!(!project.path().join("lineages").join(&id).exists());
    for missing in [id.as_str(), "../x", ""] {
        assert!(matches!(
            project.delete_lineage(missing),
            Err(TyrosineError::LineageNotFound { .. })
        ));
        assert!(matches!(
            project.set_label(missing, "a", "b"),
            Err(TyrosineError::LineageNotFound { .. })
        ));
    }
    // The ID can be used again, and the name does not come back with it.
    let again = project
        .create_lineage(LineageConfig::new(2, 1).neat(NeatConfig {
            initial_connectivity: InitialConnectivity::None,
            ..NeatConfig::default()
        }))
        .unwrap();
    assert_eq!(again.id(), &id);
    assert_eq!(again.summary().unwrap().name, "");
}
