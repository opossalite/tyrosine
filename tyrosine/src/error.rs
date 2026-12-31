// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Structured errors returned by the public API.

use std::fmt;

/// Every error the public API can return. Public operations never panic on bad input:
/// they return one of these instead.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TyrosineError {
    /// A configuration value is out of range or inconsistent.
    InvalidConfig(String),

    /// An input vector had the wrong number of values. `row` says which row of a batch
    /// it was, or is `None` for a single input vector.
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
    BatchLength {
        /// The size that was required.
        expected: usize,
        /// The size that was given.
        actual: usize,
    },

    /// The fitness array did not contain exactly one value per individual.
    FitnessLength {
        /// The population size.
        expected: usize,
        /// The number of fitness values that were given.
        actual: usize,
    },

    /// A fitness value was NaN or infinite.
    NonFiniteFitness {
        /// The population position of the offending value.
        position: usize,
        /// The value (NaN or ±infinity).
        value: f64,
    },

    /// Reading or writing a file failed. Nothing changed: every operation that writes has
    /// exactly one write that counts, and it either happened completely or not at all.
    Persistence {
        /// The file that could not be accessed, relative to the project folder.
        path: String,
        /// The underlying error.
        message: String,
    },

    /// A persistence file exists but its contents are invalid.
    Corrupt {
        /// The corrupt file, relative to the persistence root.
        path: String,
        /// What is wrong with it.
        message: String,
    },

    /// A persistence file was written by a newer Tyrosine.
    UnsupportedFormat {
        /// The file, relative to the persistence root.
        path: String,
        /// The format version of the file.
        found: u16,
        /// The newest format version this build reads.
        supported: u16,
    },

    /// There is no project with this name (only the server reports this: opening a
    /// project from the library creates it).
    ProjectNotFound {
        /// The folder that was asked for.
        path: String,
    },

    /// A project name is not 1 to 64 ASCII letters, digits, `-` or `_`.
    InvalidProjectName {
        /// The name that was given.
        name: String,
    },

    /// The ID for a new lineage is not 1 to 64 ASCII letters, digits, `-` or `_`.
    InvalidLineageId {
        /// The ID that was given.
        id: String,
    },

    /// The project already has a lineage with the ID for a new one.
    LineageExists {
        /// The lineage ID.
        id: String,
    },

    /// No lineage with this ID exists in the project.
    LineageNotFound {
        /// The lineage ID that was asked for.
        id: String,
    },

    /// Another [`Lineage`](crate::Lineage) already has this lineage open, in this or
    /// another process.
    LineageBusy {
        /// The lineage ID.
        id: String,
    },

    /// No evaluated generation of the lineage contains this individual.
    IndividualNotFound {
        /// The lineage that was searched.
        lineage: String,
        /// The individual ID that was asked for.
        individual: u64,
    },

    /// The lineage has no evaluated generation with this number.
    GenerationNotFound {
        /// The lineage that was searched.
        lineage: String,
        /// The generation number that was asked for.
        generation: u64,
    },

    /// A population position was outside `0..population_size`.
    PositionOutOfRange {
        /// The position that was asked for.
        position: usize,
        /// The population size.
        size: usize,
    },
}

impl fmt::Display for TyrosineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TyrosineError::InvalidConfig(message) => write!(f, "invalid configuration: {message}"),
            TyrosineError::InputLength {
                expected,
                actual,
                row,
            } => {
                write!(f, "expected {expected} input values, got {actual}")?;
                match row {
                    Some(row) => write!(f, " (in row {row})"),
                    None => Ok(()),
                }
            }
            TyrosineError::BatchLength { expected, actual } => {
                write!(f, "expected a batch of {expected}, got {actual}")
            }
            TyrosineError::FitnessLength { expected, actual } => {
                write!(f, "expected {expected} fitness values, got {actual}")
            }
            TyrosineError::NonFiniteFitness { position, value } => write!(
                f,
                "fitness value at position {position} is not finite ({value})"
            ),
            TyrosineError::Persistence { path, message } => {
                write!(f, "could not access {path}: {message}")
            }
            TyrosineError::Corrupt { path, message } => write!(f, "{path} is corrupt: {message}"),
            TyrosineError::UnsupportedFormat {
                path,
                found,
                supported,
            } => write!(
                f,
                "{path} has format version {found}, but this version of Tyrosine reads up to {supported}"
            ),
            TyrosineError::ProjectNotFound { path } => {
                write!(f, "{path} is not a Tyrosine project")
            }
            TyrosineError::InvalidProjectName { name } => write!(
                f,
                "`{name}` is not a valid project name (use 1 to 64 letters, digits, - or _)"
            ),
            TyrosineError::InvalidLineageId { id } => write!(
                f,
                "`{id}` is not a valid lineage ID (use 1 to 64 letters, digits, - or _)"
            ),
            TyrosineError::LineageExists { id } => write!(f, "lineage {id} already exists"),
            TyrosineError::LineageNotFound { id } => write!(f, "no lineage with ID {id}"),
            TyrosineError::LineageBusy { id } => {
                write!(f, "lineage {id} is already open elsewhere")
            }
            TyrosineError::IndividualNotFound {
                lineage,
                individual,
            } => write!(
                f,
                "lineage {lineage} has no evaluated individual {individual}"
            ),
            TyrosineError::GenerationNotFound {
                lineage,
                generation,
            } => write!(
                f,
                "lineage {lineage} has no evaluated generation {generation}"
            ),
            TyrosineError::PositionOutOfRange { position, size } => write!(
                f,
                "position {position} is out of range for a population of {size}"
            ),
        }
    }
}

impl std::error::Error for TyrosineError {}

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
            TyrosineError::InvalidProjectName { .. } => "invalid_project_name",
            TyrosineError::InvalidLineageId { .. } => "invalid_lineage_id",
            TyrosineError::LineageExists { .. } => "lineage_exists",
            TyrosineError::LineageNotFound { .. } => "lineage_not_found",
            TyrosineError::LineageBusy { .. } => "lineage_busy",
            TyrosineError::IndividualNotFound { .. } => "individual_not_found",
            TyrosineError::GenerationNotFound { .. } => "generation_not_found",
            TyrosineError::PositionOutOfRange { .. } => "position_out_of_range",
        }
    }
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
            TyrosineError::InvalidLineageId { id: s() },
            TyrosineError::LineageExists { id: s() },
            TyrosineError::UnsupportedFormat {
                path: s(),
                found: 0,
                supported: 0,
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
            TyrosineError::InvalidLineageId { .. } => 15,
            TyrosineError::LineageExists { .. } => 16,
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

    #[test]
    fn messages_say_what_is_wrong() {
        // Every field has its own value, so a mix-up of two fields shows.
        let cases = [
            (
                TyrosineError::InvalidConfig("bad".into()),
                "invalid configuration: bad",
            ),
            (
                TyrosineError::InputLength {
                    expected: 3,
                    actual: 4,
                    row: None,
                },
                "expected 3 input values, got 4",
            ),
            (
                TyrosineError::InputLength {
                    expected: 3,
                    actual: 4,
                    row: Some(5),
                },
                "expected 3 input values, got 4 (in row 5)",
            ),
            (
                TyrosineError::BatchLength {
                    expected: 3,
                    actual: 4,
                },
                "expected a batch of 3, got 4",
            ),
            (
                TyrosineError::FitnessLength {
                    expected: 3,
                    actual: 4,
                },
                "expected 3 fitness values, got 4",
            ),
            (
                TyrosineError::NonFiniteFitness {
                    position: 3,
                    value: f64::NAN,
                },
                "fitness value at position 3 is not finite (NaN)",
            ),
            (
                TyrosineError::Persistence {
                    path: "a".into(),
                    message: "b".into(),
                },
                "could not access a: b",
            ),
            (
                TyrosineError::Corrupt {
                    path: "a".into(),
                    message: "b".into(),
                },
                "a is corrupt: b",
            ),
            (
                TyrosineError::UnsupportedFormat {
                    path: "a".into(),
                    found: 3,
                    supported: 2,
                },
                "a has format version 3, but this version of Tyrosine reads up to 2",
            ),
            (
                TyrosineError::ProjectNotFound { path: "a".into() },
                "a is not a Tyrosine project",
            ),
            (
                TyrosineError::InvalidProjectName { name: "a".into() },
                "`a` is not a valid project name (use 1 to 64 letters, digits, - or _)",
            ),
            (
                TyrosineError::InvalidLineageId { id: "a b".into() },
                "`a b` is not a valid lineage ID (use 1 to 64 letters, digits, - or _)",
            ),
            (
                TyrosineError::LineageExists { id: "a".into() },
                "lineage a already exists",
            ),
            (
                TyrosineError::LineageNotFound { id: "a".into() },
                "no lineage with ID a",
            ),
            (
                TyrosineError::LineageBusy { id: "a".into() },
                "lineage a is already open elsewhere",
            ),
            (
                TyrosineError::IndividualNotFound {
                    lineage: "a".into(),
                    individual: 3,
                },
                "lineage a has no evaluated individual 3",
            ),
            (
                TyrosineError::GenerationNotFound {
                    lineage: "a".into(),
                    generation: 3,
                },
                "lineage a has no evaluated generation 3",
            ),
            (
                TyrosineError::PositionOutOfRange {
                    position: 3,
                    size: 2,
                },
                "position 3 is out of range for a population of 2",
            ),
        ];
        for (error, message) in cases {
            assert_eq!(error.to_string(), message);
        }
    }
}
