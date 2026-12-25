// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Plain-data views of lineages, generations, individuals, species and genomes.
//!
//! Views are copies. Changing one never affects the lineage, and they can be sent to
//! other processes (they implement `Serialize` and `Deserialize`).

use serde::{Deserialize, Serialize};

use crate::founders::Founder;
use crate::generation::GenerationSummary;
use crate::genome::{Genome, Innovation, NodeId, NodeKind};
use crate::lineage::{ForkOrigin, LineageConfig, LineageId};
use crate::population::{IndividualId, Parents};
use crate::species::{Species, SpeciesId};

/// A lineage found in a project, as listed by [`Project::lineages`](crate::Project::lineages).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LineageSummary {
    /// The lineage's ID.
    pub id: LineageId,
    /// The configuration the lineage was created with.
    pub config: LineageConfig,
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
    /// The name given with [`Project::set_label`](crate::Project::set_label), or empty.
    pub name: String,
    /// The notes given with [`Project::set_label`](crate::Project::set_label), or empty.
    pub notes: String,
    /// The individuals generation 0 was made from (see
    /// [`Project::create_lineage_from`](crate::Project::create_lineage_from)). Empty if
    /// it was made from random networks.
    pub founders: Vec<Founder>,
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
    /// The genome as a [Graphviz](https://graphviz.org) `digraph`, for drawing with
    /// `dot -Tsvg`.
    ///
    /// Inputs are on the left and outputs on the right. Connection labels show the
    /// weight to three decimals; positive weights are blue and negative ones red, and
    /// disabled connections are dashed and grey. The text is the same every time for
    /// the same genome.
    pub fn to_dot(&self) -> String {
        use std::fmt::Write as _;

        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut out = String::from(
            "digraph genome {\n  rankdir=LR;\n  node [shape=circle, fontname=\"Helvetica\"];\n  edge [fontname=\"Helvetica\", fontsize=10];\n",
        );
        let mut next_output = 0;
        for node in &self.nodes {
            let (label, shape) = match node.kind {
                NodeKind::Bias => ("bias".to_owned(), "box"),
                NodeKind::Input => {
                    inputs.push(node.id);
                    (format!("in {}", node.id), "box")
                }
                NodeKind::Output => {
                    outputs.push(node.id);
                    next_output += 1;
                    (format!("out {}", next_output - 1), "doublecircle")
                }
                NodeKind::Hidden => (format!("h{}", node.id), "circle"),
            };
            let _ = writeln!(out, "  n{} [label=\"{label}\", shape={shape}];", node.id);
        }
        for (rank, ids) in [("min", &inputs), ("max", &outputs)] {
            if !ids.is_empty() {
                let list: String = ids.iter().map(|id| format!(" n{id};")).collect();
                let _ = writeln!(out, "  {{ rank={rank};{list} }}");
            }
        }
        for c in &self.connections {
            let style = if !c.enabled {
                "style=dashed, color=\"#999999\", fontcolor=\"#999999\""
            } else if c.weight < 0.0 {
                "color=\"#c04020\", fontcolor=\"#c04020\""
            } else {
                "color=\"#2060c0\", fontcolor=\"#2060c0\""
            };
            let _ = writeln!(
                out,
                "  n{} -> n{} [label=\"{:.3}\", tooltip=\"innovation {}\", {style}];",
                c.source, c.target, c.weight, c.innovation
            );
        }
        out.push_str("}\n");
        out
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: NodeId, kind: NodeKind) -> NodeView {
        NodeView { id, kind }
    }

    fn connection(
        innovation: u64,
        source: NodeId,
        target: NodeId,
        weight: f64,
        enabled: bool,
    ) -> ConnectionView {
        ConnectionView {
            innovation,
            source,
            target,
            weight,
            enabled,
        }
    }

    /// bias(0), inputs 1-2, output 3, hidden 4; one of each kind of connection.
    fn small_genome() -> GenomeView {
        GenomeView {
            nodes: vec![
                node(0, NodeKind::Bias),
                node(1, NodeKind::Input),
                node(2, NodeKind::Input),
                node(3, NodeKind::Output),
                node(4, NodeKind::Hidden),
            ],
            connections: vec![
                connection(0, 1, 4, 1.0, true),
                connection(1, 2, 3, -0.5, true),
                connection(2, 4, 3, 0.25, true),
                connection(3, 1, 3, 2.0, false),
            ],
        }
    }

    #[test]
    fn dot_output_for_a_small_genome() {
        let expected = "\
digraph genome {
  rankdir=LR;
  node [shape=circle, fontname=\"Helvetica\"];
  edge [fontname=\"Helvetica\", fontsize=10];
  n0 [label=\"bias\", shape=box];
  n1 [label=\"in 1\", shape=box];
  n2 [label=\"in 2\", shape=box];
  n3 [label=\"out 0\", shape=doublecircle];
  n4 [label=\"h4\", shape=circle];
  { rank=min; n1; n2; }
  { rank=max; n3; }
  n1 -> n4 [label=\"1.000\", tooltip=\"innovation 0\", color=\"#2060c0\", fontcolor=\"#2060c0\"];
  n2 -> n3 [label=\"-0.500\", tooltip=\"innovation 1\", color=\"#c04020\", fontcolor=\"#c04020\"];
  n4 -> n3 [label=\"0.250\", tooltip=\"innovation 2\", color=\"#2060c0\", fontcolor=\"#2060c0\"];
  n1 -> n3 [label=\"2.000\", tooltip=\"innovation 3\", style=dashed, color=\"#999999\", fontcolor=\"#999999\"];
}
";
        assert_eq!(small_genome().to_dot(), expected);
    }

    #[test]
    fn dot_output_is_deterministic_and_complete() {
        let genome = small_genome();
        let dot = genome.to_dot();
        assert_eq!(dot, genome.clone().to_dot());
        assert_eq!(dot.matches(" -> ").count(), genome.connections.len());
        assert_eq!(
            dot.matches("[label=\"").count(),
            genome.nodes.len() + genome.connections.len()
        );
        assert_eq!(
            dot.matches("style=dashed").count(),
            1,
            "only the disabled connection"
        );
        assert_eq!(dot.matches('{').count(), dot.matches('}').count());
    }

    #[test]
    fn a_genome_without_connections_is_valid_dot() {
        let genome = GenomeView {
            nodes: vec![
                node(0, NodeKind::Bias),
                node(1, NodeKind::Input),
                node(2, NodeKind::Output),
            ],
            connections: vec![],
        };
        let dot = genome.to_dot();
        assert!(dot.starts_with("digraph genome {") && dot.ends_with("}\n"));
        assert!(!dot.contains("->"));
    }
}
