// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Structured errors returned by the public API.

use thiserror::Error;

/// Every error the public API can return. Public operations never panic on bad input:
/// they return one of these instead.
#[derive(Debug, Error, Clone, PartialEq)]
#[non_exhaustive]
pub enum TyrosineError {
    /// A configuration value is out of range or inconsistent.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// An input vector had the wrong number of values.
    #[error("expected {expected} input values, got {actual}")]
    InputLength { expected: usize, actual: usize },

    /// The fitness array did not contain exactly one value per individual.
    #[error("expected {expected} fitness values, got {actual}")]
    FitnessLength { expected: usize, actual: usize },

    /// A fitness value was NaN or infinite.
    #[error("fitness value at position {position} is not finite ({value})")]
    NonFiniteFitness { position: usize, value: f64 },

    /// Reading or writing a persistence file failed. If `committed` is true, the
    /// operation still took effect: the generation was recorded and the run moved on,
    /// and only a file that can be rebuilt (such as the working state) is missing or
    /// stale. If `committed` is false, nothing changed.
    #[error("could not access {path}: {message} (operation {})", if *committed { "completed" } else { "not performed" })]
    Persistence {
        committed: bool,
        path: String,
        message: String,
    },

    /// A persistence file exists but its contents are invalid.
    #[error("{path} is corrupt: {message}")]
    Corrupt { path: String, message: String },

    /// A persistence file was written by a newer Tyrosine.
    #[error(
        "{path} has format version {found}, but this version of Tyrosine reads up to {supported}"
    )]
    UnsupportedFormat {
        path: String,
        found: u16,
        supported: u16,
    },

    /// No run with this ID exists under the persistence root.
    #[error("no run with ID {id}")]
    RunNotFound { id: String },

    /// The run has no recorded generation with this number.
    #[error("run {run} has no recorded generation {generation}")]
    GenerationNotFound { run: String, generation: u64 },

    /// The session was finalized. Open the run again to continue it.
    #[error("this session was finalized; open the run again to continue it")]
    RunFinalized,

    /// A population position was outside `0..population_size`.
    #[error("position {position} is out of range for a population of {size}")]
    PositionOutOfRange { position: usize, size: usize },
}
