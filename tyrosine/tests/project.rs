// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tests of reading a `Project` (lineages, generations, ancestry), using public items and
//! a real directory.

use tyrosine::{
    GenomeView, IndividualView, Lineage, LineageConfig, Parents, Project, TyrosineError,
};

const SIZE: usize = 30;

fn config(seed: u64) -> LineageConfig {
    LineageConfig::new(2, 1).population_size(SIZE).seed(seed)
}

fn fitness(lineage: &Lineage) -> Vec<f64> {
    let inputs: Vec<Vec<f64>> = (0..SIZE).map(|i| vec![i as f64 * 0.1, 0.5]).collect();
    lineage
        .activate_all(&inputs)
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, o)| o[0] * 10.0 + (i % 3) as f64)
        .collect()
}

/// Create a lineage in `project` and evolve it for `generations` generations.
fn evolved_lineage(project: &Project, seed: u64, generations: u64) -> Lineage {
    let mut lineage = project
        .create_lineage(format!("{seed:06}"), config(seed))
        .unwrap();
    for _ in 0..generations {
        let f = fitness(&lineage);
        lineage.evolve(&f).unwrap();
    }
    lineage
}

#[test]
fn lists_lineages_and_their_progress() {
    let project = Project::temporary().unwrap();
    assert!(project.lineages().unwrap().is_empty());

    let first = evolved_lineage(&project, 1, 3);
    let second = evolved_lineage(&project, 2, 0);
    // A folder left over from a crash during creation is skipped.
    std::fs::create_dir_all(project.path().join("lineages/000099")).unwrap();

    let lineages = project.lineages().unwrap();
    assert_eq!(lineages.len(), 2);
    assert_eq!(
        (&lineages[0].id, lineages[0].num_evaluated),
        (first.id(), 3)
    );
    assert_eq!(
        lineages[0].best_fitness,
        Some(first.generation(2).unwrap().summary().unwrap().best_fitness)
    );
    assert_eq!(
        lineages[0].best_species,
        Some(first.generation(2).unwrap().summary().unwrap().best_species)
    );
    assert_eq!(
        (&lineages[1].id, lineages[1].num_evaluated),
        (second.id(), 0)
    );
    assert_eq!(lineages[1].best_fitness, None);
    assert_eq!(lineages[0].config, config(1));
    assert!(lineages.iter().all(|l| l.forked_from.is_none()));
    assert_eq!(first.summary().unwrap(), lineages[0]);

    // Forks say where they came from.
    let fork = first.fork_from("fork", 1).unwrap();
    let lineages = project.lineages().unwrap();
    let listed = lineages.iter().find(|l| &l.id == fork.id()).unwrap();
    assert_eq!(listed.forked_from, fork.forked_from().cloned());
    assert_eq!(listed.num_evaluated, 2);
}

#[test]
fn evaluated_generations_are_what_was_submitted() {
    let project = Project::temporary().unwrap();
    let mut lineage = project.create_lineage("walker", config(5)).unwrap();
    let mut submitted: Vec<(Vec<f64>, Vec<IndividualView>, Vec<GenomeView>)> = Vec::new();
    for _ in 0..4 {
        let f = fitness(&lineage);
        let current = lineage.current();
        submitted.push((
            f.clone(),
            current.individuals().map(|i| i.info()).collect(),
            current.individuals().map(|i| i.genome()).collect(),
        ));
        lineage.evolve(&f).unwrap();
    }

    let history = project.inspect_lineage(lineage.id()).unwrap();
    for (g, (f, individuals, genomes)) in submitted.iter().enumerate() {
        let generation = history.generation(g as u64).unwrap();
        let summary = generation.summary().unwrap();
        let best = f.iter().copied().fold(f64::MIN, f64::max);
        let mean = f.iter().sum::<f64>() / f.len() as f64;
        assert_eq!(summary.generation, g as u64);
        assert_eq!(summary.best_fitness, best);
        assert_eq!(summary.mean_fitness, mean);
        assert_eq!(summary.num_species, generation.species().len());

        assert_eq!(generation.len(), SIZE);
        for (i, individual) in generation.individuals().enumerate() {
            // Everything but the fitness is what the current generation showed.
            let mut expected = individuals[i].clone();
            expected.fitness = Some(f[i]);
            assert_eq!(individual.info(), expected);
            assert_eq!(individual.genome(), genomes[i]);
        }

        // Species partition the population, and their best fitness includes this one.
        let mut seen = [false; SIZE];
        for s in generation.species() {
            let mut species_best = f64::MIN;
            for &m in &s.members {
                assert!(!seen[m]);
                seen[m] = true;
                assert_eq!(individuals[m].species, s.id);
                species_best = species_best.max(f[m]);
            }
            assert!(s.best_fitness.unwrap() >= species_best);
        }
        assert!(seen.iter().all(|&x| x));
    }

    // The current generation has not been evaluated, so it is not in the history.
    assert_eq!(
        history.generation(4).err(),
        Some(TyrosineError::GenerationNotFound {
            lineage: lineage.id().clone(),
            generation: 4
        })
    );
    assert!(matches!(
        project.inspect_lineage("000077"),
        Err(TyrosineError::LineageNotFound { .. })
    ));
}

#[test]
fn a_history_reads_while_the_lineage_evolves() {
    let project = Project::temporary().unwrap();
    let mut lineage = evolved_lineage(&project, 3, 2);
    let history = project.inspect_lineage(lineage.id()).unwrap();
    for expected in 2..5 {
        assert_eq!(history.num_evaluated().unwrap(), expected);
        let f = fitness(&lineage);
        lineage.evolve(&f).unwrap();
        assert_eq!(history.num_evaluated().unwrap(), expected + 1);
        let latest = history.latest().unwrap().unwrap();
        assert_eq!(latest.number(), expected);
        assert_eq!(latest.info(), lineage.latest().unwrap().unwrap().info());
    }
    let new = project.create_lineage("new", config(1)).unwrap();
    assert!(new.latest().unwrap().is_none());
    // A history can fork while the lineage is open.
    let fork = history.fork_from("fork", 4).unwrap();
    assert_eq!(fork.current().info(), lineage.current().info());
}

#[test]
fn ancestry_follows_parents_and_descendants() {
    let project = Project::temporary().unwrap();
    let lineage = evolved_lineage(&project, 7, 12);
    let last = lineage.num_evaluated() - 1;

    // An individual of the newest evaluated generation: ancestors, no descendants yet.
    let generation = lineage.generation(last).unwrap();
    // IDs are handed out in order, so the highest one is certainly new in this generation.
    let young = generation.individuals().max_by_key(|i| i.id()).unwrap();
    let ancestry = lineage.ancestry(young.id()).unwrap();
    assert_eq!(ancestry.individual, young.id());
    assert_eq!(ancestry.parents, young.parents());
    assert_eq!(
        (ancestry.first_generation, ancestry.last_generation),
        (last, last)
    );
    assert!(lineage.descendants(young.id()).unwrap().is_empty());
    assert!(!ancestry.ancestors.is_empty());
    assert!(!ancestry.ancestors.contains_key(&young.id()));

    // The parents are there, alive in the generation before.
    for p in young.parents().ids() {
        assert!(ancestry.in_generation(last - 1).contains(&p));
    }
    // Closed under parents, and it reaches the first generation.
    for a in ancestry.ancestors.values() {
        assert!(a.parents.ids().all(|p| ancestry.ancestors.contains_key(&p)));
        assert!(a.first_generation <= a.last_generation);
    }
    assert!(
        ancestry
            .ancestors
            .values()
            .any(|a| a.parents == Parents::None)
    );
    assert_eq!(ancestry.by_generation().last().unwrap().0, 0);

    // Descendants and ancestors agree, from the other side.
    let (&ancestor, _) = ancestry.ancestors.iter().next().unwrap();
    let descendants = lineage.descendants(ancestor).unwrap();
    assert!(descendants.contains(&young.id()));
    for &d in descendants.iter().take(5) {
        assert!(
            lineage
                .ancestry(d)
                .unwrap()
                .ancestors
                .contains_key(&ancestor)
        );
    }
    // In order of first appearance.
    let born: Vec<u64> = descendants
        .iter()
        .map(|&d| lineage.ancestry(d).unwrap().first_generation)
        .collect();
    assert!(born.windows(2).all(|w| w[0] <= w[1]));

    // A window is the recent part of the same ancestry.
    let window = lineage.ancestry_within(young.id(), 2).unwrap();
    assert!(window.ancestors.len() < ancestry.ancestors.len());
    for (id, a) in &window.ancestors {
        assert_eq!(ancestry.ancestors[id], *a);
    }
    assert!(window.root().parents().count() >= 1);
}

#[test]
fn elites_live_in_several_generations() {
    let project = Project::temporary().unwrap();
    let lineage = evolved_lineage(&project, 9, 8);
    let ids = |g| -> Vec<u64> {
        lineage
            .generation(g)
            .unwrap()
            .individuals()
            .map(|i| i.id())
            .collect()
    };
    let carried: Vec<u64> = ids(1)
        .into_iter()
        .filter(|id| ids(2).contains(id))
        .collect();
    let &elite = carried.first().expect("some elite survives");
    let ancestry = lineage.ancestry(elite).unwrap();
    assert!(ancestry.last_generation > ancestry.first_generation);
}

#[test]
fn ancestry_errors() {
    let project = Project::temporary().unwrap();
    let lineage = evolved_lineage(&project, 1, 2);
    assert_eq!(
        lineage.ancestry(1_000_000).err(),
        Some(TyrosineError::IndividualNotFound {
            lineage: lineage.id().clone(),
            individual: 1_000_000
        })
    );
    // An individual that exists only in the current generation is not evaluated yet.
    let newest = lineage
        .current()
        .individuals()
        .map(|i| i.id())
        .max()
        .unwrap();
    assert!(matches!(
        lineage.ancestry(newest),
        Err(TyrosineError::IndividualNotFound { .. })
    ));
}

#[test]
fn a_fork_keeps_its_ancestry_after_the_source_is_gone() {
    let project = Project::temporary().unwrap();
    let source = evolved_lineage(&project, 4, 6);
    let source_id = source.id().clone();
    let mut fork = source.fork_from("fork", 4).unwrap();
    drop(source);
    let f = fitness(&fork);
    fork.evolve(&f).unwrap();
    let id = fork.generation(5).unwrap().best().unwrap().id();

    let before = fork.ancestry(id).unwrap();
    std::fs::remove_dir_all(project.path().join("lineages").join(&source_id)).unwrap();
    assert_eq!(fork.ancestry(id).unwrap(), before);
    assert_eq!(fork.num_evaluated(), 6);
}

#[test]
fn damaged_files_are_reported_not_hidden() {
    let project = Project::temporary().unwrap();
    let lineage = evolved_lineage(&project, 1, 3);
    let id = lineage.id().clone();
    drop(lineage);
    let history = project.inspect_lineage(&id).unwrap();
    let path = project.path().join(format!(
        "lineages/{id}/generations/generation-000001.msgpack"
    ));
    std::fs::write(&path, b"garbage").unwrap();
    assert!(matches!(
        history.generation(1),
        Err(TyrosineError::Corrupt { .. })
    ));
    assert!(matches!(
        history.ancestry(0),
        Err(TyrosineError::Corrupt { .. })
    ));
    // Undamaged generations stay readable.
    assert!(history.generation(0).is_ok());

    std::fs::write(
        project
            .path()
            .join(format!("lineages/{id}/lineage.msgpack")),
        b"garbage",
    )
    .unwrap();
    assert!(matches!(
        project.lineages(),
        Err(TyrosineError::Corrupt { .. })
    ));
}
