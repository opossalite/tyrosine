// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tyrosine: a deterministic Rust implementation of NEAT (NeuroEvolution of Augmenting
//! Topologies). It evolves neural networks: you score them, it breeds better ones.
//!
//! # Start here
//!
//! - [`Project`]: a folder of lineages. [`Project::named`] keeps it in Tyrosine's
//!   default location, [`Project::open`] in a folder you choose, and
//!   [`Project::temporary`] deletes it when you are done.
//! - [`LineageConfig`]: what to evolve. `LineageConfig::new(inputs, outputs)`, then
//!   chain `.population(n)`, `.seed(s)` or `.neat(settings)` to change the defaults.
//! - [`Lineage`]: one evolving population and its saved history. Score the networks of
//!   its [`current`](Lineage::current) generation, then [`evolve`](Lineage::evolve).
//! - [`Network`]: one evolved network, to keep and use on its own.
//! - [`TyrosineError`]: what can go wrong.
//!
//! Each generation, you score every network: one fitness value each, higher is better.
//! [`Lineage::evolve_with`] does the rest: it hands you the networks one by one, then
//! breeds the next generation from the best.
//!
//! ```
//! use tyrosine::{LineageConfig, Project};
//!
//! let project = Project::temporary().unwrap();
//! // Networks with 2 inputs and 1 output, a population of 50.
//! let mut lineage = project
//!     .create_lineage(LineageConfig::new(2, 1).population(50))
//!     .unwrap();
//!
//! for _ in 0..3 {
//!     let summary = lineage
//!         .evolve_with(|network| {
//!             let outputs = network.activate(&[1.0, 0.0]);
//!             outputs[0] // the fitness: here, the closer the output is to 1, the better
//!         })
//!         .unwrap();
//!     println!("generation {}: best {:.3}", summary.generation, summary.best_fitness);
//! }
//! assert_eq!(lineage.num_evaluated().unwrap(), 3);
//! ```
//!
//! When networks can't be scored one at a time (they compete, or a simulation steps
//! them all together), run them yourself, through [`Lineage::current`] (index it for a
//! network: `lineage.current()[3]`) or [`Lineage::activate_all`], and pass the fitness
//! values to [`Lineage::evolve`].
//!
//! Every `evolve` is saved before it returns, so a lineage can be continued at any time
//! with [`Project::lineage`]; there is nothing to close. Everything is deterministic:
//! the same seed, configuration and fitness values always give the same networks, on
//! every operating system.
//!
//! # Settings
//!
//! [`NeatConfig`] holds how evolution behaves (mutation rates, species, ...). Its
//! defaults are a good start. The activation function is not a setting: every hidden and
//! output node applies `tanh`, so outputs are between -1 and 1.
//!
//! # Looking back
//!
//! A [`Generation`] (the current one, or an evaluated one from
//! [`Lineage::generation`]) has its [`Individual`]s, [`SpeciesView`]s and, once
//! evaluated, a [`GenerationSummary`]. [`Lineage::ancestry`] gives an individual's
//! [`Ancestry`]. To read a lineage that is being evolved elsewhere, open it with
//! [`Project::inspect_lineage`], which returns a read-only [`LineageHistory`].
//!
//! # Starting from evolved networks
//!
//! [`Project::create_lineage_from`] starts a new lineage from individuals you choose
//! ([`Pick`]), from any lineages of any projects. To give an individual or a generation to
//! someone else, turn it into a file with [`Lineage::share_individual`] or
//! [`Lineage::share_generation`]; [`Project::import`] makes a lineage from it. The other
//! exported types are the pieces of these.
//!
//! ```compile_fail
//! // The population type is not part of the public API.
//! use tyrosine::Population;
//! ```

#![warn(missing_docs)]

mod ancestry;
mod config;
mod error;
mod founders;
mod generation;
mod genome;
mod innovation;
mod lineage;
mod manifest;
mod network;
mod persist;
mod population;
mod project;
mod rng;
mod selection;
mod species;
mod storage;
mod views;

pub use ancestry::{Ancestor, AncestorRef, Ancestry};
pub use config::{InitialConnectivity, NeatConfig};
pub use error::TyrosineError;
pub use founders::{Founder, Pick};
pub use generation::{Generation, GenerationSummary, Individual, Networks};
pub use genome::{Innovation, NodeId, NodeKind};
pub use lineage::{ForkOrigin, Lineage, LineageConfig, LineageHistory, LineageId};
pub use network::Network;
pub use population::{IndividualId, Parents};
pub use project::Project;
pub use species::SpeciesId;
pub use views::{
    ConnectionView, GenerationInfo, GenomeView, IndividualView, LineageSummary, NodeView,
    SpeciesView,
};
