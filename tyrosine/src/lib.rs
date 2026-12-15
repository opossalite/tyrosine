// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tyrosine: a deterministic Rust implementation of NEAT (NeuroEvolution of Augmenting
//! Topologies). It evolves neural networks: you score them, it breeds better ones.
//!
//! # Start here
//!
//! Five types are all most programs need:
//!
//! - [`RunConfig`]: what to evolve. `RunConfig::new(inputs, outputs)`, then chain
//!   `.population(n)`, `.seed(s)` or `.neat(settings)` to change the defaults.
//! - [`Run`]: one evolution experiment. Activate its networks, score them, evolve.
//! - [`Project`]: a folder where runs are saved, so they can be resumed later.
//! - [`Network`]: one evolved network, to keep and use on its own.
//! - [`TyrosineError`]: what can go wrong.
//!
//! Each generation, you score every network: one fitness value each, higher is better.
//! [`Run::evolve_with`] does the rest: it hands you the networks one by one, then
//! breeds the next generation from the best.
//!
//! ```
//! use tyrosine::{Run, RunConfig};
//!
//! // Networks with 2 inputs and 1 output, a population of 50.
//! let mut run = Run::new(RunConfig::new(2, 1).population(50)).unwrap();
//!
//! for _ in 0..3 {
//!     let report = run
//!         .evolve_with(|network| {
//!             let outputs = network.activate(&[1.0, 0.0]);
//!             outputs[0] // the fitness: here, the closer the output is to 1, the better
//!         })
//!         .unwrap();
//!     println!("generation {}: best {:.3}", report.generation, report.best_fitness);
//! }
//! assert_eq!(run.generation(), 3);
//! ```
//!
//! When networks can't be scored one at a time (they compete, or a simulation steps
//! them all together), run them yourself with [`Run::activate_all`], or one at a time
//! with [`Run::activate`], and pass the fitness values to [`Run::evolve`].
//!
//! `Run::new` keeps the run in memory only. To save every generation and resume later,
//! create it in a project: `Project::named("xor")?.create_run(config)?`.
//!
//! Everything is deterministic: the same seed, configuration and fitness values always
//! give the same networks, on every operating system.
//!
//! # Settings
//!
//! [`NeatConfig`] holds how evolution behaves (mutation rates, species, ...). Its
//! defaults are a good start; [`Activation`] and [`InitialConnectivity`] are two of
//! its settings.
//!
//! # Looking at runs
//!
//! While a run is open: [`Run::individuals`], [`Run::genome`], [`Run::species`] and
//! [`Run::info`], which return [`IndividualView`], [`GenomeView`], [`SpeciesView`] and
//! [`RunInfo`]. Saved runs: [`Project::runs`], [`Project::generation`] and
//! [`Project::lineage`]. The other exported types are the pieces of these views.
//!
//! ```compile_fail
//! // The population type is not part of the public API.
//! use tyrosine::Population;
//! ```

#![warn(missing_docs)]

mod config;
mod error;
mod genome;
mod innovation;
mod manifest;
mod network;
mod persist;
mod population;
mod project;
mod rng;
mod run;
mod selection;
mod species;
mod storage;
mod views;

pub use config::{Activation, InitialConnectivity, NeatConfig};
pub use error::TyrosineError;
pub use genome::{Innovation, NodeId, NodeKind};
pub use network::Network;
pub use population::{IndividualId, Parents};
pub use project::{GenerationRecord, Lineage, Project, RunSummary};
pub use run::{ForkOrigin, Run, RunConfig, RunId};
pub use species::SpeciesId;
pub use views::{
    ConnectionView, GenerationReport, GenerationSummary, GenomeView, IndividualView, NodeView,
    RunInfo, SpeciesView,
};
