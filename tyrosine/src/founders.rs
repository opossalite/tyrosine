// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Starting a lineage from evolved individuals: chosen ones, or ones from a shared file.
//!
//! Innovation numbers and hidden node IDs are assigned separately in each lineage, so the
//! same number can mean unrelated genes in two of them. [`merge`] therefore renumbers the
//! genomes for the new lineage: genes from the same source still line up, and genes from
//! different sources only where they connect the same inputs and outputs directly.
//!
//! The renumbered genomes are stored in the new `lineage.msgpack`. The sources are never
//! read again.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::TyrosineError;
use crate::genome::{Genome, NodeId, NodeKind};
use crate::innovation::InnovationTracker;
use crate::lineage::{LineageConfig, LineageHistory, LineageId};
use crate::persist::{self, DecodeError, v1};
use crate::population::{IndividualId, genome_record};

/// An evaluated individual to start a new lineage with: see
/// [`Project::create_lineage_from`](crate::Project::create_lineage_from).
#[derive(Clone, Copy)]
pub struct Pick<'a> {
    /// The lineage it is in, of any project.
    pub source: &'a LineageHistory,
    /// An evaluated generation it is in.
    pub generation: u64,
    /// Its ID.
    pub individual: IndividualId,
}

/// One of the individuals a lineage started from. Founder `i` is the individual with the
/// ID `i`, in generation 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Founder {
    /// The name of the project's folder it came from. Empty if it came from a shared file.
    pub project: String,
    /// The lineage it came from.
    pub lineage: LineageId,
    /// The generation it was chosen from.
    pub generation: u64,
    /// Its ID there.
    pub individual: IndividualId,
    /// Its fitness there. Fitness from different environments cannot be compared.
    pub fitness: f64,
}

impl From<&v1::FounderRecord> for Founder {
    fn from(r: &v1::FounderRecord) -> Founder {
        Founder {
            project: r.project.clone(),
            lineage: r.lineage.clone(),
            generation: r.generation,
            individual: r.individual,
            fitness: r.fitness,
        }
    }
}

/// An individual that will be a founder, still with the numbering of its source.
pub(crate) struct Candidate {
    /// Which lineage it is from: numbers mean the same within one source.
    pub source: (PathBuf, LineageId),
    pub num_inputs: u32,
    pub num_outputs: u32,
    pub genome: Genome,
    /// Where it came from. Its genome is not used.
    pub record: v1::FounderRecord,
}

/// Load the picks.
fn candidates(picks: &[Pick<'_>]) -> Result<Vec<Candidate>, TyrosineError> {
    picks
        .iter()
        .enumerate()
        .map(|(species, pick)| pick.source.candidate(pick, species as u32))
        .collect()
}

/// Renumber the candidates for one new lineage with this many inputs and outputs.
///
/// Inputs and outputs keep their order: a smaller genome's inputs become the first
/// inputs of the new lineage, and its outputs the first outputs.
fn merge(
    candidates: &[Candidate],
    num_inputs: usize,
    num_outputs: usize,
) -> Result<Vec<Genome>, TyrosineError> {
    for (pick, c) in candidates.iter().enumerate() {
        if (c.num_inputs as usize) > num_inputs || (c.num_outputs as usize) > num_outputs {
            return Err(TyrosineError::PickShape {
                pick,
                num_inputs: c.num_inputs as usize,
                num_outputs: c.num_outputs as usize,
            });
        }
    }
    let too_large = || TyrosineError::InvalidConfig("too many inputs, outputs or nodes".into());
    let first_hidden = num_inputs
        .checked_add(num_outputs)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n < u32::MAX / 2)
        .ok_or_else(too_large)?
        + 1;
    let (num_inputs, num_outputs) = (num_inputs as u32, num_outputs as u32);
    let mut tracker = InnovationTracker::new(first_hidden);
    let mut next_node = first_hidden;
    let mut merged: Vec<Option<Genome>> = vec![None; candidates.len()];

    let mut done = BTreeSet::new();
    for first in candidates {
        if !done.insert(&first.source) {
            continue;
        }
        let same: Vec<usize> = (0..candidates.len())
            .filter(|&i| candidates[i].source == first.source)
            .collect();

        // New IDs for the hidden nodes, in the order of the old ones.
        let mut nodes: BTreeMap<NodeId, NodeId> = BTreeMap::new();
        for &i in &same {
            for n in candidates[i].genome.nodes() {
                if n.kind == NodeKind::Hidden {
                    nodes.insert(n.id, 0);
                }
            }
        }
        for new in nodes.values_mut() {
            *new = next_node;
            next_node = next_node.checked_add(1).ok_or_else(too_large)?;
        }
        let new_node = |id: NodeId| match nodes.get(&id) {
            Some(&new) => new,
            None if id <= first.num_inputs => id,
            None => num_inputs + (id - first.num_inputs),
        };

        // New innovation numbers, in the order of the old ones. So a network sums its
        // inputs in the same order as before, and its outputs stay bit-identical (except
        // for direct connections that an earlier source already had).
        let mut genes = BTreeMap::new();
        for &i in &same {
            for c in candidates[i].genome.connections() {
                let pair = (c.source, c.target);
                if *genes.entry(c.innovation).or_insert(pair) != pair {
                    return Err(TyrosineError::InvalidConfig(format!(
                        "innovation {} does not mean the same connection in every genome",
                        c.innovation
                    )));
                }
            }
        }
        for &(source, target) in genes.values() {
            tracker.connection(new_node(source), new_node(target));
        }

        for &i in &same {
            let genome = &candidates[i].genome;
            let hidden: Vec<NodeId> = genome
                .nodes()
                .iter()
                .filter(|n| n.kind == NodeKind::Hidden)
                .map(|n| new_node(n.id))
                .collect();
            let mut connections: Vec<_> = genome
                .connections()
                .iter()
                .map(|c| {
                    let (source, target) = (new_node(c.source), new_node(c.target));
                    let innovation = tracker.connection(source, target);
                    (innovation, source, target, c.weight, c.enabled)
                })
                .collect();
            connections.sort_by_key(|c| c.0);
            merged[i] = Some(
                Genome::from_record(num_inputs, num_outputs, &hidden, &connections)
                    .map_err(TyrosineError::InvalidConfig)?,
            );
        }
    }
    Ok(merged.into_iter().flatten().collect())
}

/// The founders to store in a new lineage.
fn founder_records(
    candidates: Vec<Candidate>,
    config: &LineageConfig,
) -> Result<Vec<v1::FounderRecord>, TyrosineError> {
    if candidates.is_empty() {
        return Err(TyrosineError::InvalidConfig(
            "choose at least one individual to start from".into(),
        ));
    }
    let genomes = merge(&candidates, config.num_inputs, config.num_outputs)?;
    Ok(candidates
        .into_iter()
        .zip(&genomes)
        .map(|(c, genome)| v1::FounderRecord {
            genome: genome_record(genome),
            ..c.record
        })
        .collect())
}

pub(crate) fn founders_from_picks(
    picks: &[Pick<'_>],
    config: &LineageConfig,
) -> Result<Vec<v1::FounderRecord>, TyrosineError> {
    founder_records(candidates(picks)?, config)
}

impl LineageConfig {
    /// Suggested settings for a lineage that starts from `picks`
    /// ([`Project::create_lineage_from`](crate::Project::create_lineage_from)). Change
    /// them as you like.
    ///
    /// - As many inputs and outputs as the picks with the most. Fewer are not possible.
    /// - 10 individuals per pick, at least 150, and the same number for every pick. With
    ///   fewer than 6 per pick, evolution can lose a pick at once, because only species
    ///   with more than [`elitism_min_size`](crate::NeatConfig::elitism_min_size) members
    ///   keep their best network unchanged.
    /// - A compatibility threshold no larger than the smallest distance between two
    ///   picks, so that they stay in different species at first (but at least 1).
    /// - The defaults for everything else, and the seed 0.
    pub fn for_picks(picks: &[Pick<'_>]) -> Result<LineageConfig, TyrosineError> {
        let candidates = candidates(picks)?;
        let largest = |f: fn(&Candidate) -> u32| candidates.iter().map(f).max().unwrap_or(0);
        let mut config = LineageConfig::new(
            largest(|c| c.num_inputs) as usize,
            largest(|c| c.num_outputs) as usize,
        );
        let Some(count) = std::num::NonZero::new(picks.len()) else {
            return Err(TyrosineError::InvalidConfig(
                "choose at least one individual to start from".into(),
            ));
        };
        config.population_size = config
            .population_size
            .max(picks.len().saturating_mul(10))
            .next_multiple_of(count.get());
        let genomes = merge(&candidates, config.num_inputs, config.num_outputs)?;
        let mut threshold = config.neat.compatibility_threshold;
        for (i, a) in genomes.iter().enumerate() {
            for b in &genomes[..i] {
                threshold = libm::fmin(threshold, Genome::distance(a, b, &config.neat));
            }
        }
        config.neat.compatibility_threshold = libm::fmax(threshold, 1.0);
        Ok(config)
    }

    /// The settings in a shared file: those of the lineage it was shared from. Change
    /// them and use [`Project::import_with`](crate::Project::import_with).
    pub fn from_shared(data: &[u8]) -> Result<LineageConfig, TyrosineError> {
        Ok(shared_config(&decode_shared(data)?))
    }
}

// ----------------------------------------------------------------------------------
// Shared files
// ----------------------------------------------------------------------------------

/// Shared files come from other people, so what they claim is checked before memory or
/// time is spent on it. Real files are far below these limits.
const MAX_SHARED_GENES: u128 = 50_000_000;
const MAX_SHARED_WORK: u128 = 20_000_000_000;

fn corrupt(message: impl Into<String>) -> TyrosineError {
    TyrosineError::Corrupt {
        path: "the shared file".into(),
        message: message.into(),
    }
}

fn decode_shared(data: &[u8]) -> Result<v1::SharedFile, TyrosineError> {
    let file: v1::SharedFile =
        persist::decode(persist::KIND_SHARED, data).map_err(|e| match e {
            DecodeError::Corrupt(message) => corrupt(message),
            DecodeError::UnsupportedVersion(found) => TyrosineError::UnsupportedFormat {
                path: "the shared file".into(),
                found,
                supported: persist::format_version(persist::KIND_SHARED),
            },
        })?;
    if file.individuals.is_empty() {
        return Err(corrupt("it holds no individuals"));
    }
    if file.individuals.iter().any(|i| !i.fitness.is_finite()) {
        return Err(corrupt("a fitness is not finite"));
    }
    check_size(&file, &shared_config(&file))?;
    Ok(file)
}

/// Refuse sizes that would use up the memory or take forever.
fn check_size(file: &v1::SharedFile, config: &LineageConfig) -> Result<(), TyrosineError> {
    let fixed = config.num_inputs as u128 + config.num_outputs as u128 + 1;
    let mut largest = fixed;
    let mut work: u128 = 0;
    for i in &file.individuals {
        let nodes = fixed + i.genome.hidden_nodes.len() as u128;
        let connections = i.genome.connections.len() as u128;
        largest = largest.max(nodes + connections);
        work += nodes * (connections + 1);
    }
    // Generation 0 holds a copy of some network for every member of the population.
    let population = file.individuals.len().max(config.population_size) as u128;
    if largest * population > MAX_SHARED_GENES || work > MAX_SHARED_WORK {
        return Err(TyrosineError::InvalidConfig(
            "the shared networks or the population are too large".into(),
        ));
    }
    Ok(())
}

fn shared_config(file: &v1::SharedFile) -> LineageConfig {
    LineageConfig {
        num_inputs: file.num_inputs as usize,
        num_outputs: file.num_outputs as usize,
        population_size: usize::try_from(file.population_size).unwrap_or(usize::MAX),
        seed: file.seed,
        neat: file.config.clone(),
    }
}

/// The founders in a shared file, and the configuration to use: the given one, or the
/// file's own.
pub(crate) fn founders_from_shared(
    data: &[u8],
    config: Option<LineageConfig>,
) -> Result<(Vec<v1::FounderRecord>, LineageConfig), TyrosineError> {
    let file = decode_shared(data)?;
    let config = config.unwrap_or_else(|| shared_config(&file));
    check_size(&file, &config)?;
    let mut candidates = Vec::with_capacity(file.individuals.len());
    for i in file.individuals {
        let genome = Genome::from_record(
            file.num_inputs,
            file.num_outputs,
            &i.genome.hidden_nodes,
            &i.genome.connections,
        )
        .map_err(|e| corrupt(format!("individual {}: {e}", i.id)))?;
        candidates.push(Candidate {
            source: (PathBuf::new(), String::new()),
            num_inputs: file.num_inputs,
            num_outputs: file.num_outputs,
            genome,
            record: v1::FounderRecord {
                project: String::new(),
                lineage: file.lineage.clone(),
                generation: file.generation,
                individual: i.id,
                fitness: i.fitness,
                species: i.species,
                genome: i.genome,
            },
        });
    }
    Ok((founder_records(candidates, &config)?, config))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NeatConfig;
    use crate::project::Project;

    fn shared() -> v1::SharedFile {
        v1::SharedFile {
            num_inputs: 2,
            num_outputs: 1,
            population_size: 10,
            seed: 0,
            config: NeatConfig::default(),
            lineage: "000001".into(),
            generation: 0,
            individuals: vec![v1::SharedIndividual {
                id: 0,
                fitness: 0.0,
                species: 0,
                genome: v1::GenomeRecord {
                    hidden_nodes: vec![4],
                    connections: vec![(0, 1, 4, 1.0, true), (1, 4, 3, 1.0, true)],
                },
            }],
        }
    }

    fn import(change: impl FnOnce(&mut v1::SharedFile)) -> Result<(), TyrosineError> {
        let mut file = shared();
        change(&mut file);
        let project = Project::temporary().unwrap();
        let result = project.import(&persist::encode_named(persist::KIND_SHARED, &file));
        if result.is_err() {
            assert!(project.lineages().unwrap().is_empty());
        }
        result.map(|_| ())
    }

    #[test]
    fn absurd_shared_files_are_refused_before_using_memory() {
        import(|_| {}).unwrap();
        let too_large: [fn(&mut v1::SharedFile); 5] = [
            |f| f.num_inputs = u32::MAX,
            |f| f.num_outputs = u32::MAX,
            |f| f.population_size = u64::MAX,
            |f| f.population_size = 50_000_000,
            |f| {
                f.population_size = 10_000;
                f.individuals[0].genome.hidden_nodes = (4..20_000).collect();
            },
        ];
        for change in too_large {
            assert!(matches!(
                import(change),
                Err(TyrosineError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn invalid_shared_genomes_are_refused() {
        let changes: [fn(&mut v1::SharedFile); 8] = [
            |f| f.individuals.clear(),
            |f| f.individuals[0].fitness = f64::NAN,
            |f| f.individuals[0].species = 1,
            |f| f.individuals[0].species = u32::MAX,
            |f| f.individuals[0].genome.hidden_nodes.clear(),
            |f| f.individuals[0].genome.connections[0].3 = f64::NAN,
            // A cycle.
            |f| {
                f.individuals[0].genome.hidden_nodes = vec![4, 5];
                f.individuals[0].genome.connections =
                    vec![(0, 4, 5, 1.0, true), (1, 5, 4, 1.0, true)];
            },
            // One number for two different connections.
            |f| {
                let mut other = f.individuals[0].clone();
                other.genome.connections[0].1 = 2;
                f.individuals.push(other);
            },
        ];
        for (k, change) in changes.into_iter().enumerate() {
            assert!(import(change).is_err(), "change {k}");
        }
    }
}
