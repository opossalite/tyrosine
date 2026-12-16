// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Species: groups of genomes that are close in compatibility distance.

use serde::{Deserialize, Serialize};

use crate::genome::Genome;

/// Identifies a species within a lineage.
pub type SpeciesId = u64;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Species {
    pub id: SpeciesId,
    /// New genomes are compared against this genome. It is a random member of the
    /// species from the previous generation (\[P1\]).
    pub representative: Genome,
    /// Positions of the members in the population, in population order.
    pub members: Vec<usize>,
    /// The generation in which the species appeared.
    pub created_generation: u64,
    /// The best raw fitness any member has ever had.
    pub best_fitness: Option<f64>,
    /// The generation in which `best_fitness` last improved.
    pub last_improved_generation: u64,
}

impl Species {
    pub(crate) fn new(id: SpeciesId, representative: Genome, generation: u64) -> Self {
        Species {
            id,
            representative,
            members: Vec::new(),
            created_generation: generation,
            best_fitness: None,
            last_improved_generation: generation,
        }
    }

    /// Record a new best fitness if `best` improves on it.
    pub(crate) fn record_fitness(&mut self, best: f64, generation: u64) {
        if self.best_fitness.is_none_or(|b| best > b) {
            self.best_fitness = Some(best);
            self.last_improved_generation = generation;
        }
    }
}
