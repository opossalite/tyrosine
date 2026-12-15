// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tyrosine: a deterministic Rust implementation of NEAT (NeuroEvolution of Augmenting
//! Topologies).
//!
//! The application evaluates the networks itself. The loop is:
//!
//! 1. [`Run::activate`] every individual on its inputs,
//! 2. compute one fitness value per individual (higher is better, any finite number),
//! 3. pass the fitness array to [`Run::evolve`], and repeat.
//!
//! ```
//! use tyrosine::{NeatConfig, Persistence, Run, RunConfig};
//!
//! let config = RunConfig {
//!     num_inputs: 2,
//!     num_outputs: 1,
//!     population_size: 50,
//!     seed: 42,
//!     neat: NeatConfig::default(),
//! };
//! // `Persistence::Directory(path)` would also keep the run's history on disk.
//! let mut run = Run::create(config, Persistence::InMemory).unwrap();
//!
//! for _ in 0..3 {
//!     let inputs = vec![vec![1.0, 0.0]; 50]; // one input row per individual
//!     let outputs = run.activate(&inputs).unwrap();
//!     let fitness: Vec<f64> = outputs.iter().map(|row| row[0]).collect();
//!     run.evolve(&fitness).unwrap();
//! }
//! assert_eq!(run.generation(), 3);
//! ```
//!
//! Everything is deterministic: the same seed, configuration and fitness values always
//! give the same populations, on every operating system.
//!
//! The population, genomes and species are internal. Use the read-only views
//! ([`Run::individuals`], [`Run::genome`], [`Run::species`], [`Run::info`]) to inspect a
//! run.
//!
//! ```compile_fail
//! // The population type is not part of the public API.
//! use tyrosine::Population;
//! ```

#![warn(missing_docs)]

mod config;
mod error;
mod genome;
mod history;
mod innovation;
mod manifest;
mod network;
mod persist;
mod population;
mod rng;
mod run;
mod selection;
mod species;
mod storage;
mod views;

pub use config::{Activation, InitialConnectivity, NeatConfig};
pub use error::TyrosineError;
pub use genome::{Innovation, NodeId, NodeKind};
pub use history::{GenerationRecord, History, Lineage, RunSummary};
pub use network::Network;
pub use population::{IndividualId, Parents};
pub use run::{ForkOrigin, Persistence, Run, RunConfig, RunId};
pub use species::SpeciesId;
pub use views::{
    ConnectionView, GenerationSummary, GenomeView, IndividualView, NodeView, RunInfo, SpeciesView,
};
