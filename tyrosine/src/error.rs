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

    /// An input vector had the wrong number of values. `row` says which row of a batch
    /// it was, or is `None` for a single input vector.
    #[error("expected {expected} input values, got {actual}{}", row_suffix(*.row))]
    InputLength {
        /// The number of input values the network takes (not counting the bias).
        expected: usize,
        /// The number of values that were given.
        actual: usize,
        /// The row of the batch, or `None` for a single input vector.
        row: Option<usize>,
    },

    /// A batch had the wrong size: the number of rows for calls that take rows, the
    /// number of values for calls that take flat buffers (inputs or outputs).
    #[error("expected a batch of {expected}, got {actual}")]
    BatchLength {
        /// The size that was required.
        expected: usize,
        /// The size that was given.
        actual: usize,
    },

    /// The fitness array did not contain exactly one value per individual.
    #[error("expected {expected} fitness values, got {actual}")]
    FitnessLength {
        /// The population size.
        expected: usize,
        /// The number of fitness values that were given.
        actual: usize,
    },

    /// A fitness value was NaN or infinite.
    #[error("fitness value at position {position} is not finite ({value})")]
    NonFiniteFitness {
        /// The population position of the offending value.
        position: usize,
        /// The value (NaN or ±infinity).
        value: f64,
    },

    /// Reading or writing a persistence file failed. If `committed` is true, the
    /// operation still took effect: the generation was recorded and the run moved on,
    /// and only a file that can be rebuilt (such as the working state) is missing or
    /// stale. If `committed` is false, nothing changed.
    #[error("could not access {path}: {message} (operation {})", if *committed { "completed" } else { "not performed" })]
    Persistence {
        /// Whether the operation took effect despite the error (see above).
        committed: bool,
        /// The file that could not be accessed, relative to the persistence root.
        path: String,
        /// The underlying error.
        message: String,
    },

    /// A persistence file exists but its contents are invalid.
    #[error("{path} is corrupt: {message}")]
    Corrupt {
        /// The corrupt file, relative to the persistence root.
        path: String,
        /// What is wrong with it.
        message: String,
    },

    /// A persistence file was written by a newer Tyrosine.
    #[error(
        "{path} has format version {found}, but this version of Tyrosine reads up to {supported}"
    )]
    UnsupportedFormat {
        /// The file, relative to the persistence root.
        path: String,
        /// The format version of the file.
        found: u16,
        /// The newest format version this build reads.
        supported: u16,
    },

    /// The folder is not a project (it has no `runs/` folder).
    #[error("{path} is not a Tyrosine project")]
    ProjectNotFound {
        /// The folder that was asked for.
        path: String,
    },

    /// The folder already is a project, so it cannot be created again.
    #[error("{path} is already a Tyrosine project")]
    ProjectExists {
        /// The folder that was asked for.
        path: String,
    },

    /// A project name is not 1 to 64 ASCII letters, digits, `-` or `_`.
    #[error("`{name}` is not a valid project name (use 1 to 64 letters, digits, - or _)")]
    InvalidProjectName {
        /// The name that was given.
        name: String,
    },

    /// No run with this ID exists in the project.
    #[error("no run with ID {id}")]
    RunNotFound {
        /// The run ID that was asked for.
        id: String,
    },

    /// Another `Run` already has this run open, in this or another process.
    #[error("run {id} is already open elsewhere")]
    RunBusy {
        /// The run ID.
        id: String,
    },

    /// No recorded generation of the run contains this individual.
    #[error("run {run} has no recorded individual {individual}")]
    IndividualNotFound {
        /// The run that was searched.
        run: String,
        /// The individual ID that was asked for.
        individual: u64,
    },

    /// The run has no recorded generation with this number.
    #[error("run {run} has no recorded generation {generation}")]
    GenerationNotFound {
        /// The run that was searched.
        run: String,
        /// The generation number that was asked for.
        generation: u64,
    },

    /// The session was finalized. Open the run again to continue it.
    #[error("this session was finalized; open the run again to continue it")]
    RunFinalized,

    /// A population position was outside `0..population_size`.
    #[error("position {position} is out of range for a population of {size}")]
    PositionOutOfRange {
        /// The position that was asked for.
        position: usize,
        /// The population size.
        size: usize,
    },
}

impl TyrosineError {
    /// A short, stable, machine-readable name for the kind of error, in `snake_case`.
    /// Every variant has its own code, and codes never change, so other programs (such
    /// as clients of the server) can match on them instead of on the message.
    pub fn code(&self) -> &'static str {
        // No wildcard arm: adding a variant must fail to compile until it has a code.
        match self {
            TyrosineError::InvalidConfig(_) => "invalid_config",
            TyrosineError::InputLength { .. } => "input_length",
            TyrosineError::BatchLength { .. } => "batch_length",
            TyrosineError::FitnessLength { .. } => "fitness_length",
            TyrosineError::NonFiniteFitness { .. } => "non_finite_fitness",
            TyrosineError::Persistence { .. } => "persistence",
            TyrosineError::Corrupt { .. } => "corrupt",
            TyrosineError::UnsupportedFormat { .. } => "unsupported_format",
            TyrosineError::ProjectNotFound { .. } => "project_not_found",
            TyrosineError::ProjectExists { .. } => "project_exists",
            TyrosineError::InvalidProjectName { .. } => "invalid_project_name",
            TyrosineError::RunNotFound { .. } => "run_not_found",
            TyrosineError::RunBusy { .. } => "run_busy",
            TyrosineError::IndividualNotFound { .. } => "individual_not_found",
            TyrosineError::GenerationNotFound { .. } => "generation_not_found",
            TyrosineError::RunFinalized => "run_finalized",
            TyrosineError::PositionOutOfRange { .. } => "position_out_of_range",
        }
    }
}

fn row_suffix(row: Option<usize>) -> String {
    row.map_or_else(String::new, |r| format!(" (in row {r})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s() -> String {
        String::new()
    }

    /// One value of every variant.
    fn all_variants() -> Vec<TyrosineError> {
        vec![
            TyrosineError::InvalidConfig(s()),
            TyrosineError::InputLength {
                expected: 0,
                actual: 0,
                row: None,
            },
            TyrosineError::BatchLength {
                expected: 0,
                actual: 0,
            },
            TyrosineError::FitnessLength {
                expected: 0,
                actual: 0,
            },
            TyrosineError::NonFiniteFitness {
                position: 0,
                value: 0.0,
            },
            TyrosineError::Persistence {
                committed: false,
                path: s(),
                message: s(),
            },
            TyrosineError::Corrupt {
                path: s(),
                message: s(),
            },
            TyrosineError::ProjectNotFound { path: s() },
            TyrosineError::ProjectExists { path: s() },
            TyrosineError::InvalidProjectName { name: s() },
            TyrosineError::UnsupportedFormat {
                path: s(),
                found: 0,
                supported: 0,
            },
            TyrosineError::RunNotFound { id: s() },
            TyrosineError::RunBusy { id: s() },
            TyrosineError::IndividualNotFound {
                run: s(),
                individual: 0,
            },
            TyrosineError::GenerationNotFound {
                run: s(),
                generation: 0,
            },
            TyrosineError::RunFinalized,
            TyrosineError::PositionOutOfRange {
                position: 0,
                size: 0,
            },
        ]
    }

    /// The number of variants, from a match with no wildcard arm: adding a variant fails
    /// to compile here until `all_variants` above is extended too.
    fn variant_index(e: &TyrosineError) -> usize {
        match e {
            TyrosineError::InvalidConfig(_) => 0,
            TyrosineError::InputLength { .. } => 1,
            TyrosineError::BatchLength { .. } => 2,
            TyrosineError::FitnessLength { .. } => 3,
            TyrosineError::NonFiniteFitness { .. } => 4,
            TyrosineError::Persistence { .. } => 5,
            TyrosineError::Corrupt { .. } => 6,
            TyrosineError::UnsupportedFormat { .. } => 7,
            TyrosineError::RunNotFound { .. } => 8,
            TyrosineError::RunBusy { .. } => 9,
            TyrosineError::IndividualNotFound { .. } => 10,
            TyrosineError::GenerationNotFound { .. } => 11,
            TyrosineError::RunFinalized => 12,
            TyrosineError::PositionOutOfRange { .. } => 13,
            TyrosineError::ProjectNotFound { .. } => 14,
            TyrosineError::ProjectExists { .. } => 15,
            TyrosineError::InvalidProjectName { .. } => 16,
        }
    }

    #[test]
    fn every_variant_has_its_own_snake_case_code() {
        let variants = all_variants();
        let mut indexes: Vec<usize> = variants.iter().map(variant_index).collect();
        indexes.sort_unstable();
        assert_eq!(
            indexes,
            (0..variants.len()).collect::<Vec<_>>(),
            "a variant is missing"
        );

        let mut codes: Vec<&str> = variants.iter().map(TyrosineError::code).collect();
        assert!(codes.iter().all(|c| {
            !c.is_empty() && c.chars().all(|ch| ch.is_ascii_lowercase() || ch == '_')
        }));
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), variants.len(), "codes must be distinct");
    }
}
