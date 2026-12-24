// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Compiled feed-forward networks (phenotypes).

use std::cell::RefCell;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::TyrosineError;
use crate::genome::{Genome, NodeId, NodeKind};

thread_local! {
    /// The node values of the activation in progress on this thread, reused by every
    /// call so activating allocates nothing. Every call clears it first, so results never
    /// depend on what ran before. Activation never calls back into user code, so the
    /// buffer is never borrowed twice.
    static SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// One computed node: its value slot and the range of its incoming links in `links`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Step {
    slot: u32,
    start: u32,
    len: u32,
}

/// A neural network compiled from a genome, ready to be activated.
///
/// Every hidden and output node is `tanh` of the weighted sum of its inputs, so outputs
/// are between -1 and 1, and an output that nothing connects to is 0.
///
/// Activation is stateless: every call starts from fresh node values. A `Network` is an
/// owned, standalone value, so it can be kept and used after the population evolves.
// Networks saved when the activation function was still a setting have an `activation`
// field. Refusing it keeps them from silently computing something else.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Network {
    num_inputs: usize,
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
    pub(crate) fn from_genome(genome: &Genome) -> Network {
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

    /// The network as a [Graphviz](https://graphviz.org) `digraph`, for drawing with
    /// `dot -Tsvg` (or `-Tpng`).
    ///
    /// Drawn like [`GenomeView::to_dot`](crate::GenomeView::to_dot), but from the
    /// compiled network: only enabled connections are shown, and hidden nodes are
    /// numbered in the order they are computed rather than by node ID. The text is the
    /// same every time for the same network.
    pub fn to_dot(&self) -> String {
        use std::fmt::Write as _;

        let mut out = String::from(
            "digraph network {\n  rankdir=LR;\n  node [shape=circle, fontname=\"Helvetica\"];\n  edge [fontname=\"Helvetica\", fontsize=10];\n",
        );
        let _ = writeln!(out, "  n0 [label=\"bias\", shape=box];");
        for i in 1..=self.num_inputs {
            let _ = writeln!(out, "  n{i} [label=\"in {i}\", shape=box];");
        }
        let mut hidden = 0;
        for step in &self.steps {
            match self.output_slots.iter().position(|&s| s == step.slot) {
                Some(o) => {
                    let _ = writeln!(
                        out,
                        "  n{} [label=\"out {o}\", shape=doublecircle];",
                        step.slot
                    );
                }
                None => {
                    hidden += 1;
                    let _ = writeln!(out, "  n{} [label=\"h{hidden}\"];", step.slot);
                }
            }
        }
        let inputs: String = (1..=self.num_inputs).map(|i| format!(" n{i};")).collect();
        if !inputs.is_empty() {
            let _ = writeln!(out, "  {{ rank=min;{inputs} }}");
        }
        let outputs: String = self
            .output_slots
            .iter()
            .map(|s| format!(" n{s};"))
            .collect();
        let _ = writeln!(out, "  {{ rank=max;{outputs} }}");
        for step in &self.steps {
            let links = &self.links[step.start as usize..(step.start + step.len) as usize];
            for &(source, weight) in links {
                let color = if weight < 0.0 { "#c04020" } else { "#2060c0" };
                let _ = writeln!(
                    out,
                    "  n{source} -> n{} [label=\"{weight:.3}\", color=\"{color}\", fontcolor=\"{color}\"];",
                    step.slot
                );
            }
        }
        out.push_str("}\n");
        out
    }

    /// Compute the outputs for one input vector.
    ///
    /// ```
    /// # use tyrosine::{LineageConfig, Project};
    /// let project = Project::temporary().unwrap();
    /// let lineage = project.create_lineage(LineageConfig::new(2, 1)).unwrap();
    /// let network = &lineage.current()[0];
    /// let outputs: Vec<f64> = network.activate(&[1.0, 0.0]);
    /// assert_eq!(outputs.len(), 1);
    /// ```
    ///
    /// # Panics
    ///
    /// If `inputs` does not have [`num_inputs`](Network::num_inputs) values, like indexing
    /// a slice out of bounds. [`Network::try_activate`] returns an error instead.
    pub fn activate(&self, inputs: &[f64]) -> Vec<f64> {
        self.try_activate(inputs)
            .unwrap_or_else(|e| panic!("Network::activate: {e}"))
    }

    /// Like [`Network::activate`], but a wrong number of inputs is an
    /// [`InputLength`](TyrosineError::InputLength) error instead of a panic.
    pub fn try_activate(&self, inputs: &[f64]) -> Result<Vec<f64>, TyrosineError> {
        let mut outputs = vec![0.0; self.num_outputs()];
        self.try_activate_into(inputs, &mut outputs)?;
        Ok(outputs)
    }

    /// Like [`Network::activate`], but writes the outputs into `outputs`, so repeated
    /// calls allocate nothing. The node values in between live in a buffer that
    /// Tyrosine keeps for each thread.
    ///
    /// # Panics
    ///
    /// If `inputs` does not have [`num_inputs`](Network::num_inputs) values or `outputs`
    /// does not have [`num_outputs`](Network::num_outputs) values.
    pub fn activate_into(&self, inputs: &[f64], outputs: &mut [f64]) {
        self.try_activate_into(inputs, outputs)
            .unwrap_or_else(|e| panic!("Network::activate_into: {e}"));
    }

    /// Like [`Network::activate_into`], but wrong lengths are an
    /// [`InputLength`](TyrosineError::InputLength) or
    /// [`BatchLength`](TyrosineError::BatchLength) error instead of a panic.
    pub fn try_activate_into(
        &self,
        inputs: &[f64],
        outputs: &mut [f64],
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
        SCRATCH.with_borrow_mut(|scratch| self.run(inputs, outputs, scratch));
        Ok(())
    }

    /// Compute the outputs. The lengths are checked already.
    pub(crate) fn run(&self, inputs: &[f64], outputs: &mut [f64], scratch: &mut Vec<f64>) {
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
            scratch[step.slot as usize] = libm::tanh(sum);
        }
        for (out, &slot) in outputs.iter_mut().zip(&self.output_slots) {
            *out = scratch[slot as usize];
        }
    }
}

/// Run `f` with this thread's scratch buffer, for activating many networks in a row
/// with one lookup of the thread-local buffer.
#[cfg(not(feature = "parallel"))]
pub(crate) fn with_scratch<R>(f: impl FnOnce(&mut Vec<f64>) -> R) -> R {
    SCRATCH.with_borrow_mut(f)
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
        let net = Network::from_genome(&g);
        let out = net.activate(&[0.5, 0.6]);
        // The disabled link is ignored.
        let hidden = libm::tanh(2.0 * 0.6 - 1.0);
        assert_eq!(out, vec![libm::tanh(0.5 + 3.0 * hidden)]);
    }

    #[test]
    fn wrong_input_length_is_an_error_with_try_activate() {
        let net = Network::from_genome(&Genome::empty(3, 1));
        assert_eq!(
            net.try_activate(&[1.0]),
            Err(TyrosineError::InputLength {
                expected: 3,
                actual: 1,
                row: None
            })
        );
    }

    #[test]
    #[should_panic(expected = "expected 3 input values")]
    fn wrong_input_length_panics_with_activate() {
        let net = Network::from_genome(&Genome::empty(3, 1));
        let _ = net.activate(&[1.0]);
    }

    #[test]
    fn wrong_output_buffer_is_an_error() {
        let net = Network::from_genome(&Genome::empty(2, 2));
        let mut out = [0.0; 3];
        assert_eq!(
            net.try_activate_into(&[0.0, 0.0], &mut out),
            Err(TyrosineError::BatchLength {
                expected: 2,
                actual: 3
            })
        );
    }

    #[test]
    fn draws_the_enabled_connections() {
        // inputs 1, 2; output 3; hidden 4. 1→3, 2→4, 4→3 (negative), bias→4; 2→3 disabled.
        let g = Genome::from_parts(
            2,
            1,
            &[4],
            &[
                (0, 1, 3, 1.0, true),
                (1, 2, 4, 2.0, true),
                (2, 4, 3, -3.0, true),
                (3, 0, 4, -1.0, true),
                (4, 2, 3, 5.0, false),
            ],
        );
        let dot = Network::from_genome(&g).to_dot();
        // Slots: bias 0, inputs 1 and 2, then hidden 4 (slot 3), then the output (slot 4).
        assert!(dot.contains("n3 [label=\"h1\"]"), "{dot}");
        assert!(
            dot.contains("n4 [label=\"out 0\", shape=doublecircle]"),
            "{dot}"
        );
        assert!(
            dot.contains("n3 -> n4 [label=\"-3.000\", color=\"#c04020\""),
            "{dot}"
        );
        assert_eq!(
            dot.matches("->").count(),
            4,
            "the disabled connection is left out"
        );
        assert_eq!(dot, Network::from_genome(&g).to_dot());
    }

    #[test]
    fn unconnected_output_is_zero() {
        let net = Network::from_genome(&Genome::empty(2, 2));
        assert_eq!(net.activate(&[1.0, 1.0]), vec![0.0, 0.0]);
    }
}
