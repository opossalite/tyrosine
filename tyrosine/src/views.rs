// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Plain-data views of lineages, generations, individuals, species and genomes.
//!
//! Views are copies. Changing one never affects the lineage, and they can be sent to
//! other processes (they implement `Serialize` and `Deserialize`).

use serde::{Deserialize, Serialize};

use crate::config::LineageConfig;
use crate::generation::GenerationSummary;
use crate::genome::{Genome, Innovation, NodeId, NodeKind};
use crate::lineage::{ForkOrigin, LineageId};
use crate::persist::body;
use crate::population::{IndividualId, Parents};
use crate::species::{Species, SpeciesId};

/// A lineage found in a project, as listed by [`Project::lineages`](crate::Project::lineages).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LineageSummary {
    /// The lineage's ID.
    pub id: LineageId,
    /// The configuration the lineage evolves with.
    pub config: LineageConfig,
    /// The configurations its first generations evolved with, oldest first. Empty unless the
    /// lineage is a fork with changed settings
    /// ([`Lineage::fork_from_with`](crate::Lineage::fork_from_with)) or a fork of one.
    pub earlier_configs: Vec<EarlierConfig>,
    /// The number of evaluated generations, which is also the number of the current one.
    pub num_evaluated: u64,
    /// Where the lineage was forked from, if it is a fork.
    pub forked_from: Option<ForkOrigin>,
    /// The highest fitness of the newest evaluated generation; `None` before the first
    /// `evolve`.
    pub best_fitness: Option<f64>,
    /// The best species of the newest evaluated generation (see
    /// [`GenerationSummary::best_species`]); `None` before the first `evolve`.
    pub best_species: Option<SpeciesId>,
    /// When the lineage was created or forked, in seconds since 1970 (UTC). `None` for
    /// lineages from before Tyrosine kept it. Lineage IDs can be used again after a
    /// lineage is deleted: if a fork is older than the lineage it names in
    /// `forked_from`, it was forked from an earlier one with the same ID.
    pub created_at: Option<u64>,
    /// The evolved individuals generation 0 was made from. Empty if it was made from random
    /// networks, as by [`Project::create_lineage`](crate::Project::create_lineage);
    /// `tyrosine-manager` can create lineages with founders.
    pub founders: Vec<Founder>,
}

/// A configuration that the first generations of a lineage evolved with, before a fork
/// changed it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EarlierConfig {
    /// The configuration.
    pub config: LineageConfig,
    /// The first generation it was no longer used for: the one forked from. That one was
    /// made with this configuration, but its offspring with the next.
    pub before: u64,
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

impl From<&body::FounderRecord> for Founder {
    fn from(r: &body::FounderRecord) -> Founder {
        Founder {
            project: r.project.clone(),
            lineage: r.lineage.clone(),
            generation: r.generation,
            individual: r.individual,
            fitness: r.fitness,
        }
    }
}

/// One individual of a generation, as plain data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IndividualView {
    /// The individual's ID, unique within the lineage. Elites carried over unchanged
    /// keep their ID.
    pub id: IndividualId,
    /// The individual's position in the population.
    pub position: usize,
    /// The individuals this one was produced from.
    pub parents: Parents,
    /// The species the individual belongs to.
    pub species: SpeciesId,
    /// The fitness submitted for this individual. `None` in the current generation,
    /// which has not been evaluated yet.
    pub fitness: Option<f64>,
}

/// A generation as plain data, without networks or genomes (except the best network in
/// the summary). See [`Generation::info`](crate::Generation::info).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GenerationInfo {
    /// The generation number.
    pub number: u64,
    /// `None` for the current generation.
    pub summary: Option<GenerationSummary>,
    /// In position order.
    pub individuals: Vec<IndividualView>,
    /// Oldest first.
    pub species: Vec<SpeciesView>,
}

/// A node of a genome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NodeView {
    /// The node's ID.
    pub id: NodeId,
    /// The node's role.
    pub kind: NodeKind,
}

/// A connection gene of a genome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConnectionView {
    /// The gene's historical marking.
    pub innovation: Innovation,
    /// The node the connection comes from.
    pub source: NodeId,
    /// The node the connection goes to (never the bias or an input).
    pub target: NodeId,
    /// The connection's weight.
    pub weight: f64,
    /// Disabled genes are kept in the genome but ignored when the network is activated.
    pub enabled: bool,
}

/// The structure of one genome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GenomeView {
    /// Sorted by node ID. Node 0 is the bias, then the inputs, then the outputs; hidden
    /// nodes have higher IDs.
    pub nodes: Vec<NodeView>,
    /// Sorted by innovation number.
    pub connections: Vec<ConnectionView>,
}

/// One species of a generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SpeciesView {
    /// The species' ID, unique within the lineage.
    pub id: SpeciesId,
    /// Population positions of the members.
    pub members: Vec<usize>,
    /// The generation in which the species appeared.
    pub created_generation: u64,
    /// The best fitness any member has ever had, up to and including this generation if
    /// it is evaluated. `None` until the species is first evaluated.
    pub best_fitness: Option<f64>,
    /// The generation in which `best_fitness` last improved.
    pub last_improved_generation: u64,
    /// This generation's mean fitness. `None` in the current generation.
    pub mean_fitness: Option<f64>,
    /// This generation's mean rank score: the value fitness sharing uses to decide how
    /// many offspring the species gets, before the stagnation penalty. Ranks, not raw
    /// fitness, so one outlier cannot dominate it. `None` in the current generation.
    pub share: Option<f64>,
    /// The number of offspring the species was given for the next generation, after
    /// the stagnation penalty. `None` in the current generation.
    pub offspring: Option<u32>,
}

impl GenomeView {
    pub(crate) fn from_genome(genome: &Genome) -> GenomeView {
        GenomeView {
            nodes: genome
                .nodes()
                .iter()
                .map(|n| NodeView {
                    id: n.id,
                    kind: n.kind,
                })
                .collect(),
            connections: genome
                .connections()
                .iter()
                .map(|c| ConnectionView {
                    innovation: c.innovation,
                    source: c.source,
                    target: c.target,
                    weight: c.weight,
                    enabled: c.enabled,
                })
                .collect(),
        }
    }
}

/// What evaluating a species showed: see [`SpeciesView`].
pub(crate) struct SpeciesStats {
    pub mean_fitness: f64,
    pub share: f64,
    pub offspring: u32,
}

impl SpeciesView {
    pub(crate) fn from_species(species: &Species, stats: Option<SpeciesStats>) -> SpeciesView {
        SpeciesView {
            id: species.id,
            members: species.members.clone(),
            created_generation: species.created_generation,
            best_fitness: species.best_fitness,
            last_improved_generation: species.last_improved_generation,
            mean_fitness: stats.as_ref().map(|s| s.mean_fitness),
            share: stats.as_ref().map(|s| s.share),
            offspring: stats.map(|s| s.offspring),
        }
    }
}
