// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lineages that start from evolved individuals. `tyrosine-manager` creates them, and the
//! library must open and evolve them.

use std::path::Path;

use tyrosine::{
    Generation, InitialConnectivity, Lineage, LineageConfig, NeatConfig, Parents, Project,
    TyrosineError,
};

/// The `lineage.msgpack` of a lineage that `tyrosine-manager` made from two individuals of
/// unrelated lineages: one with 3 inputs and 2 outputs, one with 5 inputs and 1 output. It
/// has a population of 20.
const FOUNDED: &[u8] = include_bytes!("data/founders.msgpack");

/// A project whose lineage 000001 has this `lineage.msgpack`.
fn project_with(file: &[u8]) -> Project {
    let project = Project::temporary().unwrap();
    write(project.path(), file);
    project
}

fn write(project: &Path, file: &[u8]) {
    let folder = project.join("lineages").join("000001");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("lineage.msgpack"), file).unwrap();
}

fn step(lineage: &mut Lineage) -> Result<(), TyrosineError> {
    let n = lineage.num_inputs();
    let inputs: Vec<f64> = (0..n).map(|i| 0.3 * i as f64 - 0.5).collect();
    lineage.evolve_with(|network| network.activate(&inputs).iter().sum())?;
    Ok(())
}

/// Everything about the networks of a generation.
fn genomes(generation: &Generation) -> Vec<(u64, u64, tyrosine::GenomeView)> {
    generation
        .individuals()
        .map(|i| (i.id(), i.species(), i.genome()))
        .collect()
}

#[test]
fn a_lineage_made_by_the_manager() {
    let project = project_with(FOUNDED);
    let mut lineage = project.lineage("000001").unwrap();
    assert_eq!((lineage.num_inputs(), lineage.num_outputs()), (5, 2));
    let founders = lineage.summary().unwrap().founders;
    let from: Vec<_> = founders
        .iter()
        .map(|f| (&f.project[..], f.generation))
        .collect();
    assert_eq!(from, [("walkers", 14), ("runners", 14)]);

    // Each founder has a species of its own, with its copies.
    let current = lineage.current();
    assert_eq!((current.len(), current.species().len()), (20, 2));
    for i in current.individuals() {
        assert_eq!(i.species(), i.id() % 2);
        assert_eq!((i.parents(), i.fitness()), (Parents::None, None));
    }
    // The second one had a single output, so the other is not connected.
    let second = current.individuals().find(|i| i.id() == 1).unwrap();
    let outputs = second.network().activate(&[0.4, -0.9, 0.2, 1.5, -0.3]);
    assert!(outputs[0] != 0.0 && outputs[1] == 0.0, "{outputs:?}");

    // Opening it again gives the same networks, at the start and later.
    let start = genomes(current);
    drop(lineage);
    lineage = project.lineage("000001").unwrap();
    assert_eq!(genomes(lineage.current()), start);
    for _ in 0..20 {
        step(&mut lineage).unwrap();
    }
    let end = genomes(lineage.current());
    drop(lineage);
    lineage = project.lineage("000001").unwrap();
    assert_eq!(genomes(lineage.current()), end);
    let fork = lineage.fork_from(3).unwrap();
    assert_eq!(fork.summary().unwrap().founders, founders);
    let id = fork.id().clone();
    drop(fork);
    assert_eq!(project.lineage(id).unwrap().current().number(), 4);
}

#[test]
fn damaged_founders_are_errors() {
    // Any changed byte gives an error or a lineage that works, never a panic.
    let project = project_with(FOUNDED);
    let mut refused = 0;
    for position in 0..FOUNDED.len() {
        let mut bytes = FOUNDED.to_vec();
        bytes[position] ^= [1, 0x80, 0xff][position % 3];
        write(project.path(), &bytes);
        match project.inspect_lineage("000001") {
            // Damage can also give a valid, but huge, size.
            Ok(l) if l.population_size() > 1000 || l.num_inputs() + l.num_outputs() > 1000 => {}
            Ok(_) => match project.lineage("000001") {
                Ok(lineage) => assert_eq!(lineage.current().len(), lineage.population_size()),
                Err(_) => refused += 1,
            },
            Err(_) => refused += 1,
        }
    }
    assert!(refused > 200, "only {refused} refused");
}

#[test]
fn dates_and_deleting() {
    let project = Project::temporary().unwrap();
    let lineage = project.create_lineage(LineageConfig::new(2, 1)).unwrap();
    let id = lineage.id().clone();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let summary = lineage.summary().unwrap();
    assert!(now - summary.created_at.unwrap() < 60);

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
    }
    // The ID can be used again.
    let again = project
        .create_lineage(LineageConfig::new(2, 1).neat(NeatConfig {
            initial_connectivity: InitialConnectivity::None,
            ..NeatConfig::default()
        }))
        .unwrap();
    assert_eq!(again.id(), &id);
}
