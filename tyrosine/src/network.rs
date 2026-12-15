// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Compiled feed-forward networks (phenotypes).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::config::Activation;
use crate::error::TyrosineError;
use crate::genome::{Genome, NodeId, NodeKind};

/// One computed node: its value slot and the range of its incoming links in `links`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Step {
    slot: u32,
    start: u32,
    len: u32,
}

/// A neural network compiled from a genome, ready to be activated.
///
/// Activation is stateless: every call starts from fresh node values. A `Network` is an
/// owned, standalone value, so it can be kept and used after the population evolves.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Network {
    num_inputs: usize,
    activation: Activation,
    num_slots: usize,
    /// Hidden and output nodes in topological order.
    steps: Vec<Step>,
    /// `(source slot, weight)` pairs, grouped by step, in innovation order.
    links: Vec<(u32, f64)>,
    output_slots: Vec<u32>,
}

impl Network {
    /// Compile a genome. Disabled connections are ignored.
    ///
    /// Slots: `0` is the bias, `1..=num_inputs` the inputs, then every hidden and output
    /// node in topological order. Among nodes that are ready at the same time, the lower
    /// node id comes first, so the order is deterministic.
    pub(crate) fn from_genome(genome: &Genome, activation: Activation) -> Network {
        let nodes = genome.nodes();
        let num_inputs = genome.num_inputs() as usize;
        let enabled: Vec<_> = genome.connections().iter().filter(|c| c.enabled).collect();

        let position = |id: NodeId| {
            nodes
                .binary_search_by_key(&id, |n| n.id)
                .expect("connection endpoint exists")
        };
        let mut in_degree = vec![0usize; nodes.len()];
        for c in &enabled {
            in_degree[position(c.target)] += 1;
        }

        let mut slot_of = vec![u32::MAX; nodes.len()];
        let mut ready: BTreeSet<NodeId> = BTreeSet::new();
        for (i, n) in nodes.iter().enumerate() {
            if matches!(n.kind, NodeKind::Bias | NodeKind::Input) {
                slot_of[i] = n.id; // bias = 0, inputs = 1..=num_inputs
            }
            if in_degree[i] == 0 {
                ready.insert(n.id);
            }
        }

        let mut order: Vec<usize> = Vec::with_capacity(nodes.len());
        while let Some(id) = ready.pop_first() {
            let i = position(id);
            order.push(i);
            for c in enabled.iter().filter(|c| c.source == id) {
                let t = position(c.target);
                in_degree[t] -= 1;
                if in_degree[t] == 0 {
                    ready.insert(c.target);
                }
            }
        }
        assert_eq!(
            order.len(),
            nodes.len(),
            "genome invariant violated: enabled connections form a cycle"
        );

        let mut next_slot = (num_inputs + 1) as u32;
        let mut steps = Vec::new();
        let mut links = Vec::with_capacity(enabled.len());
        for &i in &order {
            let node = nodes[i];
            if matches!(node.kind, NodeKind::Bias | NodeKind::Input) {
                continue;
            }
            slot_of[i] = next_slot;
            next_slot += 1;
            let start = links.len() as u32;
            for c in enabled.iter().filter(|c| c.target == node.id) {
                let source_slot = slot_of[position(c.source)];
                debug_assert_ne!(source_slot, u32::MAX, "sources are computed first");
                links.push((source_slot, c.weight));
            }
            steps.push(Step {
                slot: slot_of[i],
                start,
                len: links.len() as u32 - start,
            });
        }

        let output_slots = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == NodeKind::Output)
            .map(|(i, _)| slot_of[i])
            .collect();

        Network {
            num_inputs,
            activation,
            num_slots: next_slot as usize,
            steps,
            links,
            output_slots,
        }
    }

    /// Number of inputs, not counting the bias.
    pub fn num_inputs(&self) -> usize {
        self.num_inputs
    }

    /// Number of outputs.
    pub fn num_outputs(&self) -> usize {
        self.output_slots.len()
    }

    /// Compute the outputs for one input vector.
    pub fn activate(&self, inputs: &[f64]) -> Result<Vec<f64>, TyrosineError> {
        let mut outputs = vec![0.0; self.num_outputs()];
        let mut scratch = Vec::new();
        self.activate_into(inputs, &mut outputs, &mut scratch)?;
        Ok(outputs)
    }

    /// Like [`Network::activate`], but writes into `outputs` and reuses `scratch` for the
    /// node values, so repeated calls do not allocate.
    pub fn activate_into(
        &self,
        inputs: &[f64],
        outputs: &mut [f64],
        scratch: &mut Vec<f64>,
    ) -> Result<(), TyrosineError> {
        if inputs.len() != self.num_inputs {
            return Err(TyrosineError::InputLength {
                expected: self.num_inputs,
                actual: inputs.len(),
                row: None,
            });
        }
        if outputs.len() != self.num_outputs() {
            return Err(TyrosineError::BatchLength {
                expected: self.num_outputs(),
                actual: outputs.len(),
            });
        }
        scratch.clear();
        scratch.resize(self.num_slots, 0.0);
        scratch[0] = 1.0;
        scratch[1..=self.num_inputs].copy_from_slice(inputs);
        for step in &self.steps {
            let mut sum = 0.0;
            for &(source, weight) in
                &self.links[step.start as usize..(step.start + step.len) as usize]
            {
                sum += scratch[source as usize] * weight;
            }
            scratch[step.slot as usize] = self.activation.apply(sum);
        }
        for (out, &slot) in outputs.iter_mut().zip(&self.output_slots) {
            *out = scratch[slot as usize];
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_a_hand_built_network() {
        // inputs 1, 2; output 3; hidden 4. 1→3 (w=1), 2→4 (w=2), 4→3 (w=3), bias→4 (w=-1).
        let g = Genome::from_parts(
            2,
            1,
            &[4],
            &[
                (0, 1, 3, 1.0, true),
                (1, 2, 4, 2.0, true),
                (2, 4, 3, 3.0, true),
                (3, 0, 4, -1.0, true),
                (4, 2, 3, 100.0, false),
            ],
        );
        let net = Network::from_genome(&g, Activation::Identity);
        let out = net.activate(&[0.5, 2.0]).unwrap();
        // hidden = 2*2 - 1 = 3; output = 0.5 + 3*3 = 9.5 (the disabled link is ignored)
        assert_eq!(out, vec![9.5]);
    }

    #[test]
    fn wrong_input_length_is_an_error() {
        let net = Network::from_genome(&Genome::empty(3, 1), Activation::SteepSigmoid);
        assert_eq!(
            net.activate(&[1.0]),
            Err(TyrosineError::InputLength {
                expected: 3,
                actual: 1,
                row: None
            })
        );
    }

    #[test]
    fn wrong_output_buffer_is_an_error() {
        let net = Network::from_genome(&Genome::empty(2, 2), Activation::Identity);
        let mut out = [0.0; 3];
        assert_eq!(
            net.activate_into(&[0.0, 0.0], &mut out, &mut Vec::new()),
            Err(TyrosineError::BatchLength {
                expected: 2,
                actual: 3
            })
        );
    }

    #[test]
    fn unconnected_output_is_activation_of_zero() {
        let net = Network::from_genome(&Genome::empty(2, 2), Activation::SteepSigmoid);
        assert_eq!(net.activate(&[1.0, 1.0]).unwrap(), vec![0.5, 0.5]);
    }
}
