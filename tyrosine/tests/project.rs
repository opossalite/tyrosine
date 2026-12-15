// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tests of reading a `Project` (runs, generations, lineage), using public items and a
//! real directory.

use std::path::PathBuf;

use tyrosine::{NeatConfig, Parents, Project, Run, RunConfig, TyrosineError};

const SIZE: usize = 30;

/// A fresh persistence root that is deleted when dropped.
struct Root(PathBuf);

impl Root {
    fn new(name: &str) -> Root {
        let path = std::env::temp_dir().join(format!("tyrosine-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        Root(path)
    }
}

impl Drop for Root {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn config(seed: u64) -> RunConfig {
    RunConfig {
        num_inputs: 2,
        num_outputs: 1,
        population_size: SIZE,
        seed,
        neat: NeatConfig::default(),
    }
}

fn fitness(run: &Run) -> Vec<f64> {
    let inputs: Vec<Vec<f64>> = (0..SIZE).map(|i| vec![i as f64 * 0.1, 0.5]).collect();
    run.activate_all(&inputs)
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, o)| o[0] * 10.0 + (i % 3) as f64)
        .collect()
}

/// Create a run in `root` and evolve it for `generations` generations.
fn evolved_run(root: &Root, seed: u64, generations: u64) -> Run {
    let mut run = Project::open_or_create(root.0.clone())
        .unwrap()
        .create_run(config(seed))
        .unwrap();
    for _ in 0..generations {
        let f = fitness(&run);
        run.evolve(&f).unwrap();
    }
    run
}

#[test]
fn lists_runs_and_their_progress() {
    let root = Root::new("history-runs");
    // A folder that does not exist yet is not a project; a new project has no runs.
    assert!(matches!(
        Project::open(&root.0),
        Err(TyrosineError::ProjectNotFound { .. })
    ));
    let history = Project::create(&root.0).unwrap();
    assert!(history.runs().unwrap().is_empty());

    let first = evolved_run(&root, 1, 3);
    let second = evolved_run(&root, 2, 0);
    // A directory left over from a crash during creation is skipped.
    std::fs::create_dir_all(root.0.join("runs/000099")).unwrap();

    let runs = history.runs().unwrap();
    assert_eq!(runs.len(), 2);
    assert_eq!(
        (runs[0].id.as_str(), runs[0].latest_generation),
        (first.id(), Some(2))
    );
    assert_eq!(
        (runs[1].id.as_str(), runs[1].latest_generation),
        (second.id(), None)
    );
    assert_eq!(runs[0].config, config(1));
    assert!(runs.iter().all(|r| r.forked_from.is_none()));

    // Forks say where they came from.
    drop(first);
    let fork = Project::open(&root.0)
        .unwrap()
        .fork_run("000001", 1)
        .unwrap();
    let runs = history.runs().unwrap();
    let fork_summary = runs.iter().find(|r| r.id == fork.id()).unwrap();
    assert_eq!(fork_summary.forked_from, fork.forked_from().cloned());
    assert_eq!(fork_summary.latest_generation, Some(0));
}

#[test]
fn lists_generations() {
    let root = Root::new("history-generations");
    let run = evolved_run(&root, 1, 4);
    let history = Project::open(&root.0).unwrap();
    assert_eq!(history.generations(run.id()).unwrap(), vec![0, 1, 2, 3]);
    assert_eq!(
        history.generations("000077"),
        Err(TyrosineError::RunNotFound {
            id: "000077".into()
        })
    );
}

#[test]
fn generation_records_match_what_was_submitted() {
    let root = Root::new("history-record");
    let mut run = Project::open_or_create(root.0.clone())
        .unwrap()
        .create_run(config(5))
        .unwrap();
    let mut submitted = Vec::new();
    for _ in 0..4 {
        let f = fitness(&run);
        submitted.push((
            f.clone(),
            run.individuals(),
            (0..SIZE)
                .map(|p| run.genome(p).unwrap())
                .collect::<Vec<_>>(),
        ));
        run.evolve(&f).unwrap();
    }

    let history = Project::open(&root.0).unwrap();
    for (g, (f, individuals, genomes)) in submitted.iter().enumerate() {
        let record = history.generation(run.id(), g as u64).unwrap();
        let best = f.iter().copied().fold(f64::MIN, f64::max);
        let mean = f.iter().sum::<f64>() / f.len() as f64;
        assert_eq!(record.summary.generation, g as u64);
        assert_eq!(record.summary.best_fitness, best);
        assert_eq!(record.summary.mean_fitness, mean);
        assert_eq!(record.summary.num_species, record.species.len());

        assert_eq!(record.individuals.len(), SIZE);
        for (i, view) in record.individuals.iter().enumerate() {
            assert_eq!(view.fitness, Some(f[i]));
            // Everything but the fitness is what the live run showed.
            let mut expected = individuals[i].clone();
            expected.fitness = Some(f[i]);
            assert_eq!(view, &expected);
        }
        assert_eq!(&record.genomes, genomes);

        // Species partition the population, and their best fitness includes this generation.
        let mut seen = [false; SIZE];
        for s in &record.species {
            let mut species_best = f64::MIN;
            for &m in &s.members {
                assert!(!seen[m]);
                seen[m] = true;
                assert_eq!(record.individuals[m].species_id, s.id);
                species_best = species_best.max(f[m]);
            }
            assert!(s.best_fitness.unwrap() >= species_best);
        }
        assert!(seen.iter().all(|&x| x));
    }

    // The current generation has not been evaluated, so it is not recorded.
    assert_eq!(
        history.generation(run.id(), 4),
        Err(TyrosineError::GenerationNotFound {
            run: run.id().into(),
            generation: 4
        })
    );
    assert!(matches!(
        history.generation("000077", 0),
        Err(TyrosineError::RunNotFound { .. })
    ));
}

#[test]
fn history_can_read_while_the_run_is_active() {
    let root = Root::new("history-live");
    let mut run = evolved_run(&root, 3, 2);
    let history = Project::open(&root.0).unwrap();
    for expected in 2..5 {
        let f = fitness(&run);
        run.evolve(&f).unwrap();
        assert_eq!(history.generations(run.id()).unwrap().len(), expected + 1);
    }
}

fn parents_of(p: Parents) -> Vec<u64> {
    match p {
        Parents::None => vec![],
        Parents::One(a) => vec![a],
        Parents::Two(a, b) => vec![a, b],
    }
}

#[test]
fn lineage_follows_parents_and_descendants() {
    let root = Root::new("history-lineage");
    let run = evolved_run(&root, 7, 12);
    let history = Project::open(&root.0).unwrap();
    let last = history.generations(run.id()).unwrap().len() as u64 - 1;

    // An individual of the last recorded generation: has ancestors, no descendants yet.
    let record = history.generation(run.id(), last).unwrap();
    // IDs are handed out in order, so the highest one is certainly new in this generation.
    let young = record.individuals.iter().max_by_key(|i| i.id).unwrap();
    let lineage = history.lineage(run.id(), young.id).unwrap();
    assert_eq!(lineage.individual, young.id);
    assert_eq!(lineage.generations, vec![last]);
    assert!(lineage.descendants.is_empty());
    assert!(!lineage.ancestors.is_empty());

    // Nearest first: the parents come before anyone else.
    let direct = parents_of(young.parents);
    let first: Vec<u64> = lineage
        .ancestors
        .iter()
        .take(direct.len())
        .map(|a| a.0)
        .collect();
    assert_eq!(first, direct);

    // The ancestry is closed and has no duplicates, and ends in the first generation.
    let ids: Vec<u64> = lineage.ancestors.iter().map(|a| a.0).collect();
    let mut unique = ids.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), ids.len());
    assert!(!ids.contains(&young.id));
    for (_, parents) in &lineage.ancestors {
        assert!(parents_of(*parents).iter().all(|p| ids.contains(p)));
    }
    assert!(lineage.ancestors.iter().any(|a| a.1 == Parents::None));

    // Descendants and ancestors agree, from the other side.
    let ancestor = lineage.ancestors.last().unwrap().0;
    let from_ancestor = history.lineage(run.id(), ancestor).unwrap();
    assert!(from_ancestor.descendants.contains(&young.id));
    for &d in from_ancestor.descendants.iter().take(5) {
        let down = history.lineage(run.id(), d).unwrap();
        assert!(down.ancestors.iter().any(|a| a.0 == ancestor));
    }
    // In order of first appearance: the generation of first appearance never decreases.
    let first_generation: Vec<u64> = from_ancestor
        .descendants
        .iter()
        .map(|&d| history.lineage(run.id(), d).unwrap().generations[0])
        .collect();
    assert!(first_generation.windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn elites_exist_in_several_generations() {
    let root = Root::new("history-elites");
    let run = evolved_run(&root, 9, 8);
    let history = Project::open(&root.0).unwrap();
    let ids = |g| -> Vec<u64> {
        history
            .generation(run.id(), g)
            .unwrap()
            .individuals
            .iter()
            .map(|i| i.id)
            .collect()
    };
    let carried: Vec<u64> = ids(1)
        .into_iter()
        .filter(|id| ids(2).contains(id))
        .collect();
    if let Some(&elite) = carried.first() {
        let lineage = history.lineage(run.id(), elite).unwrap();
        assert!(lineage.generations.len() >= 2);
        assert!(lineage.generations.windows(2).all(|w| w[0] < w[1]));
    }
}

#[test]
fn lineage_errors() {
    let root = Root::new("history-lineage-errors");
    let run = evolved_run(&root, 1, 2);
    let history = Project::open(&root.0).unwrap();
    assert_eq!(
        history.lineage(run.id(), 1_000_000),
        Err(TyrosineError::IndividualNotFound {
            run: run.id().into(),
            individual: 1_000_000
        })
    );
    assert!(matches!(
        history.lineage("000077", 0),
        Err(TyrosineError::RunNotFound { .. })
    ));
}

#[test]
fn a_fork_keeps_its_lineage_after_the_source_is_gone() {
    let root = Root::new("history-fork-lineage");
    let source = evolved_run(&root, 4, 6);
    let source_id = source.id().to_owned();
    drop(source);
    let mut fork = Project::open(&root.0)
        .unwrap()
        .fork_run(&source_id, 5)
        .unwrap();
    let f = fitness(&fork);
    fork.evolve(&f).unwrap();
    let fork_id = fork.id().to_owned();
    drop(fork);

    let history = Project::open(&root.0).unwrap();
    let before = history.lineage(&fork_id, 0).unwrap();
    std::fs::remove_dir_all(root.0.join("runs").join(&source_id)).unwrap();
    let after = Project::open(&root.0)
        .unwrap()
        .lineage(&fork_id, 0)
        .unwrap();
    assert_eq!(before, after);
    assert_eq!(history.generations(&fork_id).unwrap().len(), 6);
}

#[test]
fn damaged_files_are_reported_not_hidden() {
    let root = Root::new("history-damage");
    let run = evolved_run(&root, 1, 3);
    let id = run.id().to_owned();
    drop(run);
    let history = Project::open(&root.0).unwrap();
    let path = root
        .0
        .join(format!("runs/{id}/generations/generation-000001.msgpack"));
    std::fs::write(&path, b"garbage").unwrap();
    assert!(matches!(
        history.generation(&id, 1),
        Err(TyrosineError::Corrupt { .. })
    ));
    assert!(matches!(
        history.lineage(&id, 0),
        Err(TyrosineError::Corrupt { .. })
    ));
    // Undamaged generations stay readable.
    assert!(history.generation(&id, 0).is_ok());

    std::fs::write(root.0.join(format!("runs/{id}/run.msgpack")), b"garbage").unwrap();
    assert!(matches!(history.runs(), Err(TyrosineError::Corrupt { .. })));
}
