// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tyrosine: a deterministic Rust implementation of NEAT (NeuroEvolution of Augmenting
//! Topologies).
//!
//! The application evaluates the networks itself: it activates them, computes one
//! fitness value per individual, and passes the fitness array to
//! [`Population::evolve`].
//!
//! ```
//! use tyrosine::{NeatConfig, Population};
//!
//! let mut pop = Population::new(2, 1, 50, 42, NeatConfig::default()).unwrap();
//! for _ in 0..3 {
//!     let fitness: Vec<f64> = (0..pop.size())
//!         .map(|i| pop.activate(i, &[1.0, 0.0]).unwrap()[0])
//!         .collect();
//!     pop.evolve(&fitness).unwrap();
//! }
//! assert_eq!(pop.generation(), 3);
//! ```

mod config;
mod error;
mod genome;
mod innovation;
mod network;
mod persist;
mod population;
mod rng;
mod run;
mod selection;
mod species;
mod storage;

pub use config::{Activation, InitialConnectivity, NeatConfig};
pub use error::TyrosineError;
pub use genome::{Innovation, NodeId, NodeKind};
pub use network::Network;
pub use population::{IndividualId, Parents, Population};
pub use run::{ForkOrigin, Persistence, Run, RunConfig, RunId};
pub use species::SpeciesId;
