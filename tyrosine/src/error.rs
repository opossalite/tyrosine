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

    /// Reading or writing a file failed. Nothing changed: every operation that writes has
    /// exactly one write that counts, and it either happened completely or not at all.
    #[error("could not access {path}: {message}")]
    Persistence {
        /// The file that could not be accessed, relative to the project folder.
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

    /// The lineage was evolved by an older Tyrosine with another activation function than
    /// `tanh`, the only one there is now. Its networks would compute something else, so
    /// it cannot be opened.
    #[error(
        "lineage {id} was evolved with the activation function {activation}, but this version of Tyrosine only has tanh"
    )]
    UnsupportedActivation {
        /// The lineage ID.
        id: String,
        /// The activation function it was evolved with.
        activation: String,
    },

    /// A new lineage has fewer inputs or outputs than one of the individuals it should
    /// start from. More are allowed.
    #[error(
        "individual {pick} of the chosen ones has {num_inputs} inputs and {num_outputs} outputs; the new lineage needs at least as many"
    )]
    PickShape {
        /// Which of the chosen individuals, counted from 0.
        pick: usize,
        /// Its number of inputs.
        num_inputs: usize,
        /// Its number of outputs.
        num_outputs: usize,
    },

    /// There is no project with this name (only the server reports this: opening a
    /// project from the library creates it).
    #[error("{path} is not a Tyrosine project")]
    ProjectNotFound {
        /// The folder that was asked for.
        path: String,
    },

    /// A project name is not 1 to 64 ASCII letters, digits, `-` or `_`.
    #[error("`{name}` is not a valid project name (use 1 to 64 letters, digits, - or _)")]
    InvalidProjectName {
        /// The name that was given.
        name: String,
    },

    /// No lineage with this ID exists in the project.
    #[error("no lineage with ID {id}")]
    LineageNotFound {
        /// The lineage ID that was asked for.
        id: String,
    },

    /// Another [`Lineage`](crate::Lineage) already has this lineage open, in this or
    /// another process.
    #[error("lineage {id} is already open elsewhere")]
    LineageBusy {
        /// The lineage ID.
        id: String,
    },

    /// No evaluated generation of the lineage contains this individual.
    #[error("lineage {lineage} has no evaluated individual {individual}")]
    IndividualNotFound {
        /// The lineage that was searched.
        lineage: String,
        /// The individual ID that was asked for.
        individual: u64,
    },

    /// The lineage has no evaluated generation with this number.
    #[error("lineage {lineage} has no evaluated generation {generation}")]
    GenerationNotFound {
        /// The lineage that was searched.
        lineage: String,
        /// The generation number that was asked for.
        generation: u64,
    },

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
            TyrosineError::UnsupportedActivation { .. } => "unsupported_activation",
            TyrosineError::PickShape { .. } => "pick_shape",
            TyrosineError::ProjectNotFound { .. } => "project_not_found",
            TyrosineError::InvalidProjectName { .. } => "invalid_project_name",
            TyrosineError::LineageNotFound { .. } => "lineage_not_found",
            TyrosineError::LineageBusy { .. } => "lineage_busy",
            TyrosineError::IndividualNotFound { .. } => "individual_not_found",
            TyrosineError::GenerationNotFound { .. } => "generation_not_found",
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
                path: s(),
                message: s(),
            },
            TyrosineError::Corrupt {
                path: s(),
                message: s(),
            },
            TyrosineError::ProjectNotFound { path: s() },
            TyrosineError::InvalidProjectName { name: s() },
            TyrosineError::UnsupportedFormat {
                path: s(),
                found: 0,
                supported: 0,
            },
            TyrosineError::UnsupportedActivation {
                id: s(),
                activation: s(),
            },
            TyrosineError::PickShape {
                pick: 0,
                num_inputs: 0,
                num_outputs: 0,
            },
            TyrosineError::LineageNotFound { id: s() },
            TyrosineError::LineageBusy { id: s() },
            TyrosineError::IndividualNotFound {
                lineage: s(),
                individual: 0,
            },
            TyrosineError::GenerationNotFound {
                lineage: s(),
                generation: 0,
            },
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
            TyrosineError::LineageNotFound { .. } => 8,
            TyrosineError::LineageBusy { .. } => 9,
            TyrosineError::IndividualNotFound { .. } => 10,
            TyrosineError::GenerationNotFound { .. } => 11,
            TyrosineError::PositionOutOfRange { .. } => 12,
            TyrosineError::ProjectNotFound { .. } => 13,
            TyrosineError::InvalidProjectName { .. } => 14,
            TyrosineError::UnsupportedActivation { .. } => 15,
            TyrosineError::PickShape { .. } => 16,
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
