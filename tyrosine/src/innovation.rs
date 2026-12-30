// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Population-wide bookkeeping of structural innovations.
//!
//! NEAT needs the same structural change to get the same historical marking in every
//! genome, so that crossover can line genes up and the compatibility distance is
//! meaningful. Tyrosine keeps these records for the whole lineage (not just one generation):
//!
//! - A connection `source → target` always gets the same innovation number.
//! - Splitting the connection with innovation `i` (add-node) always produces the same
//!   hidden node, unless the genome already contains that node (it split the same
//!   connection before, and the connection was re-enabled since). Then the next recorded
//!   node for `i` is used, or a new one is created and recorded.
//!
//! All maps are `BTreeMap`s so that nothing here depends on hash ordering.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::genome::{Genome, Innovation, NodeId};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct InnovationTracker {
    next_innovation: Innovation,
    next_node_id: NodeId,
    connections: BTreeMap<(NodeId, NodeId), Innovation>,
    splits: BTreeMap<Innovation, Vec<NodeId>>,
}

impl InnovationTracker {
    /// `first_hidden_id` is the first node id not used by the bias, inputs and outputs.
    pub(crate) fn new(first_hidden_id: NodeId) -> Self {
        InnovationTracker {
            next_innovation: 0,
            next_node_id: first_hidden_id,
            connections: BTreeMap::new(),
            splits: BTreeMap::new(),
        }
    }

    /// The records of a lineage that starts from these genomes. Which connections their
    /// hidden nodes came from is not known, so splitting one of those again gives a new
    /// node.
    pub(crate) fn from_genomes<'a>(
        first_hidden_id: NodeId,
        genomes: impl Iterator<Item = &'a Genome>,
    ) -> Result<Self, String> {
        let mut tracker = InnovationTracker::new(first_hidden_id);
        let mut pairs = BTreeMap::new();
        for genome in genomes {
            for node in genome.nodes() {
                tracker.next_node_id = tracker.next_node_id.max(node.id.saturating_add(1));
            }
            for c in genome.connections() {
                let pair = (c.source, c.target);
                if *pairs.entry(c.innovation).or_insert(pair) != pair
                    || *tracker.connections.entry(pair).or_insert(c.innovation) != c.innovation
                {
                    return Err(format!(
                        "innovation {} does not mean the same connection in every genome",
                        c.innovation
                    ));
                }
                tracker.next_innovation =
                    tracker.next_innovation.max(c.innovation.saturating_add(1));
            }
        }
        Ok(tracker)
    }

    /// The innovation number of the connection `source → target`, creating it if new.
    pub(crate) fn connection(&mut self, source: NodeId, target: NodeId) -> Innovation {
        if let Some(&innov) = self.connections.get(&(source, target)) {
            return innov;
        }
        let innov = self.next_innovation;
        self.next_innovation += 1;
        self.connections.insert((source, target), innov);
        innov
    }

    /// The hidden node created by splitting the connection with innovation `split`.
    /// `in_genome` says whether a node id is already used by the genome being mutated.
    pub(crate) fn split_node(
        &mut self,
        split: Innovation,
        in_genome: impl Fn(NodeId) -> bool,
    ) -> NodeId {
        let nodes = self.splits.entry(split).or_default();
        if let Some(&node) = nodes.iter().find(|&&n| !in_genome(n)) {
            return node;
        }
        let node = self.next_node_id;
        self.next_node_id += 1;
        nodes.push(node);
        node
    }

    /// Give every node another ID, and leave room for `added` more nodes. `None` if there are
    /// too many.
    pub(crate) fn renumber(&self, added: u32, id: impl Fn(NodeId) -> NodeId) -> Option<Self> {
        Some(InnovationTracker {
            next_innovation: self.next_innovation,
            next_node_id: self.next_node_id.checked_add(added)?,
            connections: self
                .connections
                .iter()
                .map(|(&(s, t), &i)| ((id(s), id(t)), i))
                .collect(),
            splits: self
                .splits
                .iter()
                .map(|(&i, nodes)| (i, nodes.iter().map(|&n| id(n)).collect()))
                .collect(),
        })
    }

    /// Stored form: `(next innovation, next node id, connections, splits)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn to_record(
        &self,
    ) -> (
        Innovation,
        NodeId,
        Vec<(NodeId, NodeId, Innovation)>,
        Vec<(Innovation, Vec<NodeId>)>,
    ) {
        (
            self.next_innovation,
            self.next_node_id,
            self.connections
                .iter()
                .map(|(&(s, t), &i)| (s, t, i))
                .collect(),
            self.splits
                .iter()
                .map(|(&i, nodes)| (i, nodes.clone()))
                .collect(),
        )
    }

    pub(crate) fn from_record(
        next_innovation: Innovation,
        next_node_id: NodeId,
        connections: &[(NodeId, NodeId, Innovation)],
        splits: &[(Innovation, Vec<NodeId>)],
    ) -> Result<Self, String> {
        let tracker = InnovationTracker {
            next_innovation,
            next_node_id,
            connections: connections.iter().map(|&(s, t, i)| ((s, t), i)).collect(),
            splits: splits.iter().cloned().collect(),
        };
        if tracker.connections.values().any(|&i| i >= next_innovation)
            || tracker
                .splits
                .values()
                .flatten()
                .any(|&n| n >= next_node_id)
        {
            return Err("innovation records exceed their counters".into());
        }
        Ok(tracker)
    }

    #[cfg(test)]
    pub(crate) fn next_innovation(&self) -> Innovation {
        self.next_innovation
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connections_are_reused() {
        let mut t = InnovationTracker::new(10);
        let a = t.connection(1, 5);
        let b = t.connection(2, 5);
        assert_ne!(a, b);
        assert_eq!(t.connection(1, 5), a);
        assert_eq!(t.next_innovation(), 2);
    }

    #[test]
    fn splits_are_reused_unless_already_present() {
        let mut t = InnovationTracker::new(10);
        let first = t.split_node(3, |_| false);
        assert_eq!(first, 10);
        // Another genome splitting the same connection gets the same node.
        assert_eq!(t.split_node(3, |_| false), 10);
        // A genome that already has node 10 gets a new node.
        let second = t.split_node(3, |n| n == 10);
        assert_eq!(second, 11);
        // A different connection gets a different node.
        assert_eq!(t.split_node(4, |_| false), 12);
    }
}
