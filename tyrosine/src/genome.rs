// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Genotype: node and connection genes, crossover, mutation and compatibility distance.
//!
//! # Invariants
//!
//! 1. Node ids are laid out as: `0` = bias, `1..=num_inputs` = inputs,
//!    `num_inputs+1 ..= num_inputs+num_outputs` = outputs, larger ids = hidden nodes.
//!    Every genome contains the bias, input and output nodes.
//! 2. `nodes` is sorted by id and `connections` by innovation number, with no duplicates.
//!    No two connections share the same `(source, target)` pair.
//! 3. The graph formed by **all** connection genes, enabled or not, is acyclic. Because
//!    disabled genes count too, enabling a gene (by toggling or in crossover) can never
//!    create a cycle, so every genome always yields a valid feed-forward network.
//! 4. No connection targets the bias or an input node.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::config::{InitialConnectivity, LineageConfig};
use crate::innovation::InnovationTracker;
use crate::rng::{self, Rng};

/// A connection gene in stored form: `(innovation, source, target, weight, enabled)`.
pub(crate) type ConnectionRecord = (Innovation, NodeId, NodeId, f64, bool);

/// Identifies a node. Fixed width, so it is the same on every platform.
pub type NodeId = u32;
/// A connection gene's historical marking.
pub type Innovation = u64;

/// The role of a node in the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum NodeKind {
    /// The bias node: always 1. Node ID 0.
    Bias,
    /// An input node. Node IDs `1..=num_inputs`.
    Input,
    /// An output node, directly after the inputs.
    Output,
    /// A hidden node, added by evolution. Has an ID above all outputs.
    Hidden,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct NodeGene {
    pub id: NodeId,
    pub kind: NodeKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct ConnectionGene {
    pub innovation: Innovation,
    pub source: NodeId,
    pub target: NodeId,
    pub weight: f64,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Genome {
    /// Number of inputs, not counting the bias.
    num_inputs: u32,
    num_outputs: u32,
    nodes: Vec<NodeGene>,
    connections: Vec<ConnectionGene>,
}

impl Genome {
    /// The first node id available for hidden nodes.
    pub(crate) fn first_hidden_id(num_inputs: u32, num_outputs: u32) -> NodeId {
        num_inputs + num_outputs + 1
    }

    /// A genome with only the bias, input and output nodes and no connections.
    pub(crate) fn empty(num_inputs: u32, num_outputs: u32) -> Self {
        let mut nodes = Vec::with_capacity((num_inputs + num_outputs + 1) as usize);
        nodes.push(NodeGene {
            id: 0,
            kind: NodeKind::Bias,
        });
        nodes.extend((1..=num_inputs).map(|id| NodeGene {
            id,
            kind: NodeKind::Input,
        }));
        nodes.extend(
            (num_inputs + 1..=num_inputs + num_outputs).map(|id| NodeGene {
                id,
                kind: NodeKind::Output,
            }),
        );
        Genome {
            num_inputs,
            num_outputs,
            nodes,
            connections: Vec::new(),
        }
    }

    /// A genome for generation 0, connected according to `config.initial_connectivity`.
    pub(crate) fn initial(
        num_inputs: u32,
        num_outputs: u32,
        config: &LineageConfig,
        tracker: &mut InnovationTracker,
        rng: &mut Rng,
    ) -> Self {
        let mut genome = Genome::empty(num_inputs, num_outputs);
        let probability = match config.initial_connectivity {
            InitialConnectivity::Full => 1.0,
            InitialConnectivity::Partial(p) => p,
            InitialConnectivity::None => 0.0,
        };
        if probability > 0.0 {
            for source in 0..=num_inputs {
                for target in num_inputs + 1..=num_inputs + num_outputs {
                    if probability >= 1.0 || rng::chance(rng, probability) {
                        let innovation = tracker.connection(source, target);
                        let weight = rng::symmetric(rng, config.weight_init_range);
                        genome.insert_connection(ConnectionGene {
                            innovation,
                            source,
                            target,
                            weight,
                            enabled: true,
                        });
                    }
                }
            }
        }
        genome
    }

    /// The new ID of a node when a network of shape `old` (inputs, outputs) gets the shape
    /// `new`, which is not smaller. New inputs and outputs come after the existing ones, and
    /// the order of the nodes stays the same.
    pub(crate) fn renumbered(old: (u32, u32), new: (u32, u32), id: NodeId) -> NodeId {
        if id <= old.0 {
            id
        } else if id < Genome::first_hidden_id(old.0, old.1) {
            id + (new.0 - old.0)
        } else {
            id + (new.0 - old.0) + (new.1 - old.1)
        }
    }

    /// This genome with more inputs and outputs, which are not connected yet. Innovation
    /// numbers stay the same, and so do the values of the existing outputs.
    pub(crate) fn grown(&self, num_inputs: u32, num_outputs: u32) -> Genome {
        let id = |node| Genome::renumbered(self.shape(), (num_inputs, num_outputs), node);
        let mut genome = Genome::empty(num_inputs, num_outputs);
        let hidden = self.nodes.iter().filter(|n| n.kind == NodeKind::Hidden);
        genome.nodes.extend(hidden.map(|n| NodeGene {
            id: id(n.id),
            kind: n.kind,
        }));
        genome.connections = self
            .connections
            .iter()
            .map(|c| ConnectionGene {
                source: id(c.source),
                target: id(c.target),
                ..*c
            })
            .collect();
        genome
    }

    /// The number of inputs and outputs.
    pub(crate) fn shape(&self) -> (u32, u32) {
        (self.num_inputs, self.num_outputs)
    }

    pub(crate) fn num_inputs(&self) -> u32 {
        self.num_inputs
    }

    pub(crate) fn nodes(&self) -> &[NodeGene] {
        &self.nodes
    }

    pub(crate) fn connections(&self) -> &[ConnectionGene] {
        &self.connections
    }

    fn has_node(&self, id: NodeId) -> bool {
        self.nodes.binary_search_by_key(&id, |n| n.id).is_ok()
    }

    fn insert_node(&mut self, node: NodeGene) {
        if let Err(pos) = self.nodes.binary_search_by_key(&node.id, |n| n.id) {
            self.nodes.insert(pos, node);
        }
    }

    /// Insert a connection, keeping the list sorted by innovation number.
    fn insert_connection(&mut self, gene: ConnectionGene) {
        match self
            .connections
            .binary_search_by_key(&gene.innovation, |c| c.innovation)
        {
            Ok(pos) => self.connections[pos] = gene,
            Err(pos) => self.connections.insert(pos, gene),
        }
    }

    #[cfg(test)]
    fn node_kind(&self, id: NodeId) -> NodeKind {
        if id == 0 {
            NodeKind::Bias
        } else if id <= self.num_inputs {
            NodeKind::Input
        } else if id <= self.num_inputs + self.num_outputs {
            NodeKind::Output
        } else {
            NodeKind::Hidden
        }
    }

    /// Every node that can reach `node` through connection genes (enabled or not),
    /// including `node` itself.
    ///
    /// Works from the connections alone, because crossover calls it while the child is
    /// still being built and not every endpoint is in `self.nodes` yet.
    pub(crate) fn ancestors(&self, node: NodeId) -> BTreeSet<NodeId> {
        let mut incoming: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        for c in &self.connections {
            incoming.entry(c.target).or_default().push(c.source);
        }
        let mut found = BTreeSet::from([node]);
        let mut stack = vec![node];
        while let Some(current) = stack.pop() {
            for &source in incoming.get(&current).into_iter().flatten() {
                if found.insert(source) {
                    stack.push(source);
                }
            }
        }
        found
    }

    /// The position of a node in `self.nodes`, which is sorted by ID.
    fn node_position(&self, id: NodeId) -> Option<usize> {
        self.nodes.binary_search_by_key(&id, |n| n.id).ok()
    }

    /// For every node (by position), the positions of the nodes with a connection into
    /// it. One pass over the connections, so graph searches need not rescan them. Only
    /// for complete genomes, where every connection's endpoints are in `self.nodes`.
    fn incoming(&self) -> Vec<Vec<usize>> {
        let mut incoming = vec![Vec::new(); self.nodes.len()];
        for c in &self.connections {
            if let (Some(source), Some(target)) =
                (self.node_position(c.source), self.node_position(c.target))
            {
                incoming[target].push(source);
            }
        }
        incoming
    }

    /// Which nodes (by position) can reach the node at `start` through `incoming`,
    /// including `start` itself. Linear in the size of the genome.
    fn reaching(&self, incoming: &[Vec<usize>], start: usize) -> Vec<bool> {
        let mut found = vec![false; self.nodes.len()];
        found[start] = true;
        let mut stack = vec![start];
        while let Some(current) = stack.pop() {
            for &source in &incoming[current] {
                if !found[source] {
                    found[source] = true;
                    stack.push(source);
                }
            }
        }
        found
    }

    /// Whether adding `source → target` would create a cycle in the graph of all genes.
    pub(crate) fn creates_cycle(&self, source: NodeId, target: NodeId) -> bool {
        self.ancestors(source).contains(&target)
    }

    // ------------------------------------------------------------------------------
    // Crossover
    // ------------------------------------------------------------------------------

    /// A child of two parents (\[P2\] §3.2). `fit` is the fitter parent.
    ///
    /// - Matching genes are inherited from either parent at random. If the gene is
    ///   disabled in either parent, the child's copy is disabled with probability
    ///   `disable_inherit_rate` and enabled otherwise.
    /// - If the parents are not equally fit, disjoint and excess genes come from `fit`
    ///   only, so the child has exactly `fit`'s structure.
    /// - If they are equally fit, each disjoint and excess gene of either parent is
    ///   inherited with probability 0.5. A gene from `other` is skipped if it would close a
    ///   cycle (invariant 3).
    pub(crate) fn crossover(
        fit: &Genome,
        other: &Genome,
        equal_fitness: bool,
        config: &LineageConfig,
        rng: &mut Rng,
    ) -> Genome {
        let mut child = Genome::empty(fit.num_inputs, fit.num_outputs);
        // Genes only in `other`, added after `fit`'s genes so the cycle check sees them all.
        let mut from_other = Vec::new();

        let (x, y) = (&fit.connections, &other.connections);
        let (mut i, mut j) = (0, 0);
        while i < x.len() || j < y.len() {
            match (x.get(i), y.get(j)) {
                (Some(a), Some(b)) if a.innovation == b.innovation => {
                    let mut gene = if rng::chance(rng, 0.5) { *b } else { *a };
                    if !(a.enabled && b.enabled) {
                        gene.enabled = !rng::chance(rng, config.disable_inherit_rate);
                    }
                    child.connections.push(gene);
                    i += 1;
                    j += 1;
                }
                (Some(a), b) if b.is_none_or(|b| a.innovation < b.innovation) => {
                    if !equal_fitness || rng::chance(rng, 0.5) {
                        child.connections.push(*a);
                    }
                    i += 1;
                }
                (_, Some(b)) => {
                    if equal_fitness && rng::chance(rng, 0.5) {
                        from_other.push(*b);
                    }
                    j += 1;
                }
                (_, None) => unreachable!("the loop condition guarantees one side has a gene"),
            }
        }
        for gene in from_other {
            if !child.creates_cycle(gene.source, gene.target) {
                child.insert_connection(gene);
            }
        }

        let hidden_start = Genome::first_hidden_id(child.num_inputs, child.num_outputs);
        let endpoints: BTreeSet<NodeId> = child
            .connections
            .iter()
            .flat_map(|c| [c.source, c.target])
            .filter(|&id| id >= hidden_start)
            .collect();
        for id in endpoints {
            child.insert_node(NodeGene {
                id,
                kind: NodeKind::Hidden,
            });
        }
        child
    }

    // ------------------------------------------------------------------------------
    // Mutation
    // ------------------------------------------------------------------------------

    /// Apply every kind of mutation, each with its configured probability.
    pub(crate) fn mutate(
        &mut self,
        config: &LineageConfig,
        tracker: &mut InnovationTracker,
        rng: &mut Rng,
    ) {
        if rng::chance(rng, config.weight_mutation_rate) {
            self.mutate_weights(config, rng);
        }
        if config.connection_toggle_rate > 0.0 {
            for conn in &mut self.connections {
                if rng::chance(rng, config.connection_toggle_rate) {
                    conn.enabled = !conn.enabled; // safe: invariant 3
                }
            }
        }
        if rng::chance(rng, config.add_node_rate) {
            self.add_node(tracker, rng);
        }
        if rng::chance(rng, config.add_connection_rate) {
            self.add_connection(config, tracker, rng);
        }
    }

    fn mutate_weights(&mut self, config: &LineageConfig, rng: &mut Rng) {
        for conn in &mut self.connections {
            if rng::chance(rng, config.weight_perturb_rate) {
                conn.weight += rng::symmetric(rng, config.weight_perturb_range);
            } else {
                conn.weight = rng::symmetric(rng, config.weight_init_range);
            }
            if let Some(limit) = config.weight_limit {
                conn.weight = conn.weight.clamp(-limit, limit);
            }
        }
    }

    /// Split a random enabled connection `a → b` into `a → new → b`. The old gene is
    /// disabled (its weight is kept). `a → new` gets weight 1 and `new → b` the old
    /// weight (\[P2\]), so the network's behaviour changes as little as possible.
    pub(crate) fn add_node(&mut self, tracker: &mut InnovationTracker, rng: &mut Rng) {
        let candidates: Vec<usize> = (0..self.connections.len())
            .filter(|&i| self.connections[i].enabled)
            .collect();
        if candidates.is_empty() {
            return;
        }
        let old = self.connections[candidates[rng::index(rng, candidates.len())]];

        let node = tracker.split_node(old.innovation, |id| self.has_node(id));
        let in_innovation = tracker.connection(old.source, node);
        let out_innovation = tracker.connection(node, old.target);

        if let Ok(pos) = self
            .connections
            .binary_search_by_key(&old.innovation, |c| c.innovation)
        {
            self.connections[pos].enabled = false;
        }
        self.insert_node(NodeGene {
            id: node,
            kind: NodeKind::Hidden,
        });
        self.insert_connection(ConnectionGene {
            innovation: in_innovation,
            source: old.source,
            target: node,
            weight: 1.0,
            enabled: true,
        });
        self.insert_connection(ConnectionGene {
            innovation: out_innovation,
            source: node,
            target: old.target,
            weight: old.weight,
            enabled: true,
        });
    }

    /// Add a connection between two unconnected nodes, chosen uniformly among all
    /// directed pairs that keep the genome valid: the target is a hidden or output node,
    /// the pair is not already connected (in either state), and no cycle is created.
    ///
    /// Listing every valid pair costs time proportional to the square of the number of
    /// nodes, so a few random pairs are tried first. Each try is uniform over all pairs,
    /// so the first valid one is uniform over the valid pairs, exactly like a draw from
    /// the full list. Only if every try fails (the genome is nearly fully connected) is
    /// the full list built.
    pub(crate) fn add_connection(
        &mut self,
        config: &LineageConfig,
        tracker: &mut InnovationTracker,
        rng: &mut Rng,
    ) {
        let Some((source, target)) = self
            .draw_connection(rng)
            .or_else(|| self.pick_from_all_connections(rng))
        else {
            return;
        };
        let innovation = tracker.connection(source, target);
        let weight = rng::symmetric(rng, config.weight_init_range);
        self.insert_connection(ConnectionGene {
            innovation,
            source,
            target,
            weight,
            enabled: true,
        });
    }

    /// How many random pairs `add_connection` tries before listing all valid pairs.
    const CONNECTION_DRAWS: usize = 12;

    /// The first valid pair among a few random draws, if any.
    fn draw_connection(&self, rng: &mut Rng) -> Option<(NodeId, NodeId)> {
        let count = self.nodes.len();
        let mut incoming = None; // built only if a draw gets that far
        for _ in 0..Self::CONNECTION_DRAWS {
            let source = rng::index(rng, count);
            let target = rng::index(rng, count);
            let (source_id, target_node) = (self.nodes[source].id, &self.nodes[target]);
            if matches!(target_node.kind, NodeKind::Bias | NodeKind::Input)
                || self
                    .connections
                    .iter()
                    .any(|c| c.source == source_id && c.target == target_node.id)
            {
                continue;
            }
            let incoming = incoming.get_or_insert_with(|| self.incoming());
            if self.reaching(incoming, source)[target] {
                continue; // the target is an ancestor of the source: a cycle
            }
            return Some((source_id, target_node.id));
        }
        None
    }

    /// A uniformly chosen valid pair, from the list of all of them.
    fn pick_from_all_connections(&self, rng: &mut Rng) -> Option<(NodeId, NodeId)> {
        let existing: BTreeSet<(NodeId, NodeId)> = self
            .connections
            .iter()
            .map(|c| (c.source, c.target))
            .collect();
        let incoming = self.incoming();
        let mut candidates = Vec::new();
        for (position, source) in self.nodes.iter().enumerate() {
            // A target that is an ancestor of the source would close a cycle.
            let ancestors = self.reaching(&incoming, position);
            for (target, &is_ancestor) in self.nodes.iter().zip(&ancestors) {
                if matches!(target.kind, NodeKind::Bias | NodeKind::Input)
                    || is_ancestor
                    || existing.contains(&(source.id, target.id))
                {
                    continue;
                }
                candidates.push((source.id, target.id));
            }
        }
        if candidates.is_empty() {
            return None;
        }
        Some(candidates[rng::index(rng, candidates.len())])
    }

    // ------------------------------------------------------------------------------
    // Compatibility distance
    // ------------------------------------------------------------------------------

    /// δ = U/N + c3·W̄: \[P1\] eq. 1 with c1 = c2 = 1, so that disjoint and excess genes count
    /// the same.
    ///
    /// U = genes that only one of the genomes has, W̄ = mean absolute weight difference of
    /// matching genes (0 if there are none), N = number of genes in the larger genome,
    /// or 1 if that is below `species_normalize_min_connections` or that is off.
    pub(crate) fn distance(a: &Genome, b: &Genome, config: &LineageConfig) -> f64 {
        let (x, y) = (&a.connections, &b.connections);
        let (mut i, mut j) = (0, 0);
        let mut matching = 0usize;
        let mut weight_diff = 0.0;
        while let (Some(g), Some(h)) = (x.get(i), y.get(j)) {
            match g.innovation.cmp(&h.innovation) {
                Ordering::Equal => {
                    matching += 1;
                    weight_diff += (g.weight - h.weight).abs();
                    i += 1;
                    j += 1;
                }
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
            }
        }
        let unmatched = x.len() + y.len() - 2 * matching;

        let larger = x.len().max(y.len());
        let n = match config.species_normalize_min_connections {
            Some(min) if larger >= min => larger as f64,
            _ => 1.0,
        };
        let w = if matching > 0 {
            weight_diff / matching as f64
        } else {
            0.0
        };
        unmatched as f64 / n + config.species_weight_coefficient * w
    }

    /// Rebuild a genome from stored parts, checking every invariant. Used when loading
    /// files, so corrupted data becomes an error instead of a panic later on.
    pub(crate) fn from_record(
        num_inputs: u32,
        num_outputs: u32,
        hidden: &[NodeId],
        connections: &[ConnectionRecord],
    ) -> Result<Self, String> {
        let first_hidden = Genome::first_hidden_id(num_inputs, num_outputs);
        if hidden.iter().any(|&id| id < first_hidden) {
            return Err("a hidden node uses a bias, input or output id".into());
        }
        if !hidden.windows(2).all(|w| w[0] < w[1]) {
            return Err("hidden nodes are not sorted and unique".into());
        }
        if !connections.windows(2).all(|w| w[0].0 < w[1].0) {
            return Err("connections are not sorted by innovation and unique".into());
        }
        let mut genome = Genome::empty(num_inputs, num_outputs);
        genome.nodes.extend(hidden.iter().map(|&id| NodeGene {
            id,
            kind: NodeKind::Hidden,
        }));
        genome.connections = connections
            .iter()
            .map(
                |&(innovation, source, target, weight, enabled)| ConnectionGene {
                    innovation,
                    source,
                    target,
                    weight,
                    enabled,
                },
            )
            .collect();
        genome.validate()?;
        Ok(genome)
    }

    /// Check the invariants that loading must guarantee: endpoints exist, nothing
    /// targets the bias or an input, pairs are unique, weights are finite, and the graph
    /// of all genes is acyclic.
    pub(crate) fn validate(&self) -> Result<(), String> {
        let mut pairs = BTreeSet::new();
        let mut in_degree = vec![0usize; self.nodes.len()];
        let position = |id: NodeId| self.nodes.binary_search_by_key(&id, |n| n.id).ok();
        for c in &self.connections {
            let (Some(_), Some(t)) = (position(c.source), position(c.target)) else {
                return Err(format!(
                    "connection {} has a missing endpoint",
                    c.innovation
                ));
            };
            if matches!(self.nodes[t].kind, NodeKind::Bias | NodeKind::Input) {
                return Err(format!(
                    "connection {} targets the bias or an input",
                    c.innovation
                ));
            }
            if !pairs.insert((c.source, c.target)) {
                return Err(format!(
                    "connection {} duplicates a node pair",
                    c.innovation
                ));
            }
            if !c.weight.is_finite() {
                return Err(format!(
                    "connection {} has a non-finite weight",
                    c.innovation
                ));
            }
            in_degree[t] += 1;
        }
        // Kahn's algorithm over all genes: every node must be removable.
        let mut ready: Vec<usize> = (0..self.nodes.len())
            .filter(|&i| in_degree[i] == 0)
            .collect();
        let mut removed = 0;
        while let Some(i) = ready.pop() {
            removed += 1;
            for c in self
                .connections
                .iter()
                .filter(|c| c.source == self.nodes[i].id)
            {
                let t = position(c.target).expect("checked above");
                in_degree[t] -= 1;
                if in_degree[t] == 0 {
                    ready.push(t);
                }
            }
        }
        if removed != self.nodes.len() {
            return Err("connection genes form a cycle".into());
        }
        Ok(())
    }

    /// Stored form: `(hidden node ids, connections as (innovation, source, target, weight, enabled))`.
    pub(crate) fn to_record(&self) -> (Vec<NodeId>, Vec<ConnectionRecord>) {
        let hidden = self
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Hidden)
            .map(|n| n.id)
            .collect();
        let connections = self
            .connections
            .iter()
            .map(|c| (c.innovation, c.source, c.target, c.weight, c.enabled))
            .collect();
        (hidden, connections)
    }

    /// Check every invariant listed in the module documentation. Used by tests.
    #[cfg(test)]
    pub(crate) fn check_invariants(&self) {
        self.validate().unwrap();
        let ids: Vec<NodeId> = self.nodes.iter().map(|n| n.id).collect();
        assert!(
            ids.windows(2).all(|w| w[0] < w[1]),
            "nodes sorted and unique"
        );
        for id in 0..Genome::first_hidden_id(self.num_inputs, self.num_outputs) {
            assert!(self.has_node(id), "fixed node {id} present");
        }
        for n in &self.nodes {
            assert_eq!(n.kind, self.node_kind(n.id), "node kind matches id layout");
        }
        let innovs: Vec<Innovation> = self.connections.iter().map(|c| c.innovation).collect();
        assert!(
            innovs.windows(2).all(|w| w[0] < w[1]),
            "connections sorted and unique"
        );
        let pairs: BTreeSet<_> = self
            .connections
            .iter()
            .map(|c| (c.source, c.target))
            .collect();
        assert_eq!(pairs.len(), self.connections.len(), "no duplicate pairs");
        for c in &self.connections {
            assert!(
                self.has_node(c.source) && self.has_node(c.target),
                "endpoints exist"
            );
            assert!(
                !matches!(self.node_kind(c.target), NodeKind::Bias | NodeKind::Input),
                "no link into an input"
            );
            assert!(c.source != c.target, "no self loop");
        }
        for c in &self.connections {
            let mut without = self.clone();
            without.connections.retain(|d| d.innovation != c.innovation);
            assert!(
                !without.creates_cycle(c.source, c.target),
                "acyclic over all genes"
            );
        }
    }

    #[cfg(test)]
    pub(crate) fn from_parts(
        num_inputs: u32,
        num_outputs: u32,
        hidden: &[NodeId],
        connections: &[(Innovation, NodeId, NodeId, f64, bool)],
    ) -> Self {
        let mut g = Genome::empty(num_inputs, num_outputs);
        for &id in hidden {
            g.insert_node(NodeGene {
                id,
                kind: NodeKind::Hidden,
            });
        }
        for &(innovation, source, target, weight, enabled) in connections {
            g.insert_connection(ConnectionGene {
                innovation,
                source,
                target,
                weight,
                enabled,
            });
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup(inputs: u32, outputs: u32) -> (LineageConfig, InnovationTracker, Rng) {
        (
            LineageConfig::new(2, 1),
            InnovationTracker::new(Genome::first_hidden_id(inputs, outputs)),
            rng::from_seed(1),
        )
    }

    #[test]
    fn initial_genomes_are_fully_connected_with_shared_innovations() {
        let (cfg, mut t, mut r) = setup(2, 1);
        let a = Genome::initial(2, 1, &cfg, &mut t, &mut r);
        let b = Genome::initial(2, 1, &cfg, &mut t, &mut r);
        assert_eq!(a.connections.len(), 3); // bias + 2 inputs → 1 output
        let ia: Vec<_> = a.connections.iter().map(|c| c.innovation).collect();
        let ib: Vec<_> = b.connections.iter().map(|c| c.innovation).collect();
        assert_eq!(ia, vec![0, 1, 2]);
        assert_eq!(ia, ib);
        assert_ne!(a, b, "weights are random");
        a.check_invariants();
    }

    #[test]
    fn distance_to_self_is_zero() {
        let (cfg, mut t, mut r) = setup(3, 2);
        let g = Genome::initial(3, 2, &cfg, &mut t, &mut r);
        assert_eq!(Genome::distance(&g, &g, &cfg), 0.0);
        let e = Genome::empty(3, 2);
        assert_eq!(Genome::distance(&e, &e, &cfg), 0.0);
    }

    #[test]
    fn distance_matches_paper_figure() {
        // [P1] figure 3: parent 1 has innovations 1-5 and 8, parent 2 has 1-7, 9 and 10.
        // Disjoint: 6, 7 (in parent 2) and 8 (in parent 1) = 3. Excess: 9, 10 = 2.
        let p1 = Genome::from_parts(
            3,
            1,
            &[5, 6],
            &[
                (1, 1, 4, 0.5, true),
                (2, 2, 4, 0.5, false),
                (3, 3, 4, 0.5, true),
                (4, 2, 5, 0.5, true),
                (5, 5, 4, 0.5, true),
                (8, 1, 5, 0.5, true),
            ],
        );
        let p2 = Genome::from_parts(
            3,
            1,
            &[5, 6],
            &[
                (1, 1, 4, 1.5, true),
                (2, 2, 4, 0.5, false),
                (3, 3, 4, 0.5, true),
                (4, 2, 5, 0.5, true),
                (5, 5, 4, 0.5, false),
                (6, 5, 6, 0.5, true),
                (7, 6, 4, 0.5, true),
                (9, 3, 5, 0.5, true),
                (10, 1, 6, 0.5, true),
            ],
        );
        let cfg = LineageConfig {
            species_normalize_min_connections: Some(9),
            ..LineageConfig::new(2, 1)
        };
        // N = 9; W̄ = 1.0 / 5 matching genes.
        let expected = 5.0 / 9.0 + 0.4 * (1.0 / 5.0);
        assert!((Genome::distance(&p1, &p2, &cfg) - expected).abs() < 1e-12);
        assert!((Genome::distance(&p2, &p1, &cfg) - expected).abs() < 1e-12);
        // With fewer connections than the setting, or when it is off, N = 1.
        let expected = 5.0 + 0.4 * (1.0 / 5.0);
        for off in [Some(10), None] {
            let cfg = LineageConfig::new(2, 1).species_normalize_min_connections(off);
            assert!((Genome::distance(&p1, &p2, &cfg) - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn add_node_splits_with_paper_weights() {
        let (cfg, mut t, mut r) = setup(1, 1);
        let mut g = Genome::initial(1, 1, &cfg, &mut t, &mut r);
        let before = g.clone();
        g.add_node(&mut t, &mut r);
        g.check_invariants();
        assert_eq!(g.nodes.len(), before.nodes.len() + 1);
        let disabled: Vec<_> = g.connections.iter().filter(|c| !c.enabled).collect();
        assert_eq!(disabled.len(), 1);
        let old = disabled[0];
        let original = before
            .connections
            .iter()
            .find(|c| c.innovation == old.innovation)
            .unwrap();
        assert_eq!(
            old.weight, original.weight,
            "disabled gene keeps its weight"
        );
        let new_node = g.nodes.last().unwrap().id;
        let into = g.connections.iter().find(|c| c.target == new_node).unwrap();
        let out = g.connections.iter().find(|c| c.source == new_node).unwrap();
        assert_eq!(into.weight, 1.0);
        assert_eq!(out.weight, original.weight);
    }

    #[test]
    fn add_node_with_everything_disabled_does_nothing() {
        let (cfg, mut t, mut r) = setup(2, 1);
        let mut g = Genome::initial(2, 1, &cfg, &mut t, &mut r);
        for c in &mut g.connections {
            c.enabled = false;
        }
        let before = g.clone();
        g.add_node(&mut t, &mut r);
        assert_eq!(g, before);
    }

    #[test]
    fn same_split_gives_same_node_across_genomes() {
        let (cfg, mut t, mut r) = setup(1, 1);
        let a0 = Genome::initial(1, 1, &cfg, &mut t, &mut r);
        // Two genomes with one connection each: both splits must hit innovation 1 (bias is 0).
        let mut a = a0.clone();
        a.connections.retain(|c| c.source == 1);
        let mut b = a.clone();
        a.add_node(&mut t, &mut r);
        b.add_node(&mut t, &mut r);
        assert_eq!(a.nodes, b.nodes);
        let ia: Vec<_> = a.connections.iter().map(|c| c.innovation).collect();
        let ib: Vec<_> = b.connections.iter().map(|c| c.innovation).collect();
        assert_eq!(ia, ib);
    }

    #[test]
    fn mutation_keeps_invariants() {
        let cfg = LineageConfig {
            add_node_rate: 0.5,
            add_connection_rate: 0.5,
            connection_toggle_rate: 0.05,
            ..LineageConfig::new(2, 1)
        };
        let mut t = InnovationTracker::new(Genome::first_hidden_id(3, 2));
        let mut r = rng::from_seed(9);
        let mut g = Genome::initial(3, 2, &cfg, &mut t, &mut r);
        let mut other = g.clone();
        for step in 0..300 {
            g.mutate(&cfg, &mut t, &mut r);
            other.mutate(&cfg, &mut t, &mut r);
            if step % 10 == 0 {
                g = Genome::crossover(&g, &other, step % 20 == 0, &cfg, &mut r);
            }
            g.check_invariants();
        }
        assert!(g.nodes.len() > 6, "structure grew");
    }

    #[test]
    fn crossover_takes_structure_from_fit_parent() {
        let p1 = Genome::from_parts(
            3,
            1,
            &[5],
            &[
                (1, 1, 4, 0.1, true),
                (2, 2, 4, 0.1, true),
                (8, 1, 5, 0.1, true),
                (9, 5, 4, 0.1, true),
            ],
        );
        let p2 = Genome::from_parts(
            3,
            1,
            &[6],
            &[
                (1, 1, 4, 0.9, true),
                (2, 2, 4, 0.9, true),
                (6, 3, 6, 0.9, true),
                (7, 6, 4, 0.9, true),
            ],
        );
        let cfg = LineageConfig::new(2, 1);
        let mut r = rng::from_seed(3);
        for _ in 0..20 {
            let child = Genome::crossover(&p1, &p2, false, &cfg, &mut r);
            child.check_invariants();
            let innovs: Vec<_> = child.connections.iter().map(|c| c.innovation).collect();
            assert_eq!(innovs, vec![1, 2, 8, 9]);
            assert_eq!(child.nodes, p1.nodes);
        }
    }

    #[test]
    fn equal_fitness_crossover_mixes_structure_without_cycles() {
        // p1 has 3 → 4 (innovation 5), p2 has 4 → 3 (innovation 7): both would make a cycle.
        let p1 = Genome::from_parts(
            1,
            1,
            &[3, 4],
            &[
                (0, 1, 2, 0.1, true),
                (1, 1, 3, 0.1, true),
                (2, 3, 2, 0.1, true),
                (5, 3, 4, 0.1, true),
                (6, 4, 2, 0.1, true),
            ],
        );
        let p2 = Genome::from_parts(
            1,
            1,
            &[3, 4],
            &[
                (0, 1, 2, 0.9, true),
                (2, 3, 2, 0.9, true),
                (3, 1, 4, 0.9, true),
                (6, 4, 2, 0.9, true),
                (7, 4, 3, 0.9, true),
            ],
        );
        let cfg = LineageConfig::new(2, 1);
        let mut r = rng::from_seed(4);
        let mut saw_both_sides = false;
        for _ in 0..200 {
            let child = Genome::crossover(&p1, &p2, true, &cfg, &mut r);
            child.check_invariants();
            let innovs: BTreeSet<_> = child.connections.iter().map(|c| c.innovation).collect();
            assert!(
                !(innovs.contains(&5) && innovs.contains(&7)),
                "cycle 3 → 4 → 3"
            );
            saw_both_sides |= innovs.contains(&1) && innovs.contains(&3);
        }
        assert!(saw_both_sides, "disjoint genes come from both parents");
    }

    #[test]
    fn disabled_genes_are_usually_inherited_disabled() {
        let p1 = Genome::from_parts(1, 1, &[], &[(0, 1, 2, 0.5, false)]);
        let p2 = Genome::from_parts(1, 1, &[], &[(0, 1, 2, 0.5, true)]);
        let cfg = LineageConfig::new(2, 1);
        let mut r = rng::from_seed(8);
        let disabled = (0..10_000)
            .filter(|_| !Genome::crossover(&p1, &p2, false, &cfg, &mut r).connections[0].enabled)
            .count();
        assert!(
            (7300..7700).contains(&disabled),
            "about 75% disabled, got {disabled}"
        );
    }

    /// Every pair `add_connection` may add, found the slow, obvious way.
    fn valid_pairs(g: &Genome) -> Vec<(NodeId, NodeId)> {
        let mut pairs = Vec::new();
        for source in &g.nodes {
            for target in &g.nodes {
                let taken = g
                    .connections
                    .iter()
                    .any(|c| c.source == source.id && c.target == target.id);
                if !matches!(target.kind, NodeKind::Bias | NodeKind::Input)
                    && !taken
                    && !g.creates_cycle(source.id, target.id)
                {
                    pairs.push((source.id, target.id));
                }
            }
        }
        pairs
    }

    /// Call `add_connection` many times on copies of `g` and count which pair was added.
    fn tally_added_connections(g: &Genome, trials: usize) -> BTreeMap<(NodeId, NodeId), usize> {
        let cfg = LineageConfig::new(2, 1);
        let mut tracker =
            InnovationTracker::new(Genome::first_hidden_id(g.num_inputs, g.num_outputs));
        let mut rng = rng::from_seed(99);
        let mut counts = BTreeMap::new();
        for _ in 0..trials {
            let mut copy = g.clone();
            copy.add_connection(&cfg, &mut tracker, &mut rng);
            copy.check_invariants();
            let added: Vec<_> = copy
                .connections
                .iter()
                .filter(|c| !g.connections.iter().any(|o| o.innovation == c.innovation))
                .collect();
            assert_eq!(added.len(), usize::from(!valid_pairs(g).is_empty()));
            for c in added {
                *counts.entry((c.source, c.target)).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Each valid pair must be chosen with probability 1/K, within five standard deviations.
    fn assert_uniform(g: &Genome, trials: usize) {
        let valid = valid_pairs(g);
        let counts = tally_added_connections(g, trials);
        assert!(
            counts.keys().all(|p| valid.contains(p)),
            "an invalid pair was added"
        );
        let k = valid.len() as f64;
        let expected = trials as f64 / k;
        let sigma = (trials as f64 * (1.0 / k) * (1.0 - 1.0 / k)).sqrt();
        for pair in &valid {
            let n = counts.get(pair).copied().unwrap_or(0) as f64;
            assert!(
                (n - expected).abs() <= 5.0 * sigma,
                "pair {pair:?} was chosen {n} times, expected about {expected:.0} (±{sigma:.0})"
            );
        }
    }

    #[test]
    fn add_connection_is_uniform_over_the_valid_pairs() {
        // Bias 0, inputs 1-2, output 3, hidden 4-6: a chain 1→4→5→3 and a side branch 2→6.
        let g = Genome::from_parts(
            2,
            1,
            &[4, 5, 6],
            &[
                // High innovation numbers, so the test's fresh tracker cannot collide.
                (1000, 1, 4, 1.0, true),
                (1001, 4, 5, 1.0, true),
                (1002, 5, 3, 1.0, true),
                (1003, 2, 6, 1.0, false),
            ],
        );
        assert!(valid_pairs(&g).len() > 10, "a rich enough set to test");
        assert_uniform(&g, 30_000);
    }

    #[test]
    fn add_connection_in_a_nearly_complete_genome_uses_the_full_list() {
        // Bias 0, input 1, output 2, hidden 3-4, every forward connection except 4→2. Only
        // two pairs are valid (4→2 and 2→4), so random draws mostly fail and the list of
        // all pairs has to take over.
        let all = [
            (0, 3),
            (0, 4),
            (0, 2),
            (1, 3),
            (1, 4),
            (1, 2),
            (3, 4),
            (3, 2),
        ];
        let connections: Vec<_> = all
            .iter()
            .enumerate()
            .map(|(i, &(s, t))| (1000 + i as Innovation, s, t, 1.0, true))
            .collect();
        let g = Genome::from_parts(1, 1, &[3, 4], &connections);
        assert_eq!(valid_pairs(&g), vec![(2, 4), (4, 2)]);
        assert_uniform(&g, 4_000);

        // With 4→2 as well, nothing can be added, and nothing is.
        let mut full = connections.clone();
        full.push((1008, 4, 2, 1.0, true));
        let g = Genome::from_parts(1, 1, &[3, 4], &full);
        assert!(valid_pairs(&g).is_empty());
        let counts = tally_added_connections(&g, 50);
        assert!(counts.is_empty());
    }

    #[test]
    fn add_connection_never_targets_inputs_or_creates_cycles() {
        let cfg = LineageConfig::new(2, 1);
        let mut t = InnovationTracker::new(Genome::first_hidden_id(2, 2));
        let mut r = rng::from_seed(5);
        let mut g = Genome::initial(2, 2, &cfg, &mut t, &mut r);
        for _ in 0..5 {
            g.add_node(&mut t, &mut r);
        }
        for _ in 0..200 {
            g.add_connection(&cfg, &mut t, &mut r);
            g.check_invariants();
        }
    }
}
