// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persistence file formats (plan §2.2, §2.7).
//!
//! These types are separate from the in-memory types (R15), so the file format can stay
//! stable while the implementation changes. Every file starts with an envelope that names
//! the file kind and its format version; a reader rejects versions newer than its own and
//! upgrades older ones (there is only version 1 so far).
//!
//! Encoding: `run.msgpack` uses named fields (MessagePack maps) so it is readable with
//! generic tools. Working and generation files use positional encoding (arrays) to stay
//! compact.

use serde::de::{DeserializeOwned, IgnoredAny};
use serde::{Deserialize, Serialize};

use crate::config::NeatConfig;

/// The newest format version this build writes and reads.
pub(crate) const FORMAT_VERSION: u16 = 1;

pub(crate) const KIND_RUN: &str = "tyrosine.run";
pub(crate) const KIND_WORKING: &str = "tyrosine.working";
pub(crate) const KIND_GENERATION: &str = "tyrosine.generation";
pub(crate) const KIND_MANIFEST: &str = "tyrosine.manifest";

#[derive(Serialize, Deserialize)]
struct Envelope<T> {
    kind: String,
    format_version: u16,
    tyrosine_version: String,
    body: T,
}

#[derive(Deserialize)]
struct Header {
    kind: String,
    format_version: u16,
    #[allow(dead_code)]
    tyrosine_version: String,
    #[allow(dead_code)]
    body: IgnoredAny,
}

/// Why a file could not be decoded.
#[derive(Debug)]
pub(crate) enum DecodeError {
    /// The file is from a newer Tyrosine.
    UnsupportedVersion(u16),
    /// The bytes are not a valid file of the expected kind.
    Corrupt(String),
}

fn envelope<'a, T: Serialize>(kind: &str, body: &'a T) -> Envelope<&'a T> {
    Envelope {
        kind: kind.to_owned(),
        format_version: FORMAT_VERSION,
        tyrosine_version: env!("CARGO_PKG_VERSION").to_owned(),
        body,
    }
}

/// Encode with named fields (maps).
pub(crate) fn encode_named<T: Serialize>(kind: &str, body: &T) -> Vec<u8> {
    rmp_serde::to_vec_named(&envelope(kind, body)).expect("in-memory encoding cannot fail")
}

/// Encode positionally (arrays).
pub(crate) fn encode_compact<T: Serialize>(kind: &str, body: &T) -> Vec<u8> {
    rmp_serde::to_vec(&envelope(kind, body)).expect("in-memory encoding cannot fail")
}

/// Decode a file of the given kind, checking the envelope first.
pub(crate) fn decode<T: DeserializeOwned>(kind: &str, bytes: &[u8]) -> Result<T, DecodeError> {
    let header: Header =
        rmp_serde::from_slice(bytes).map_err(|e| DecodeError::Corrupt(e.to_string()))?;
    if header.kind != kind {
        return Err(DecodeError::Corrupt(format!(
            "expected a {kind} file, found {}",
            header.kind
        )));
    }
    if header.format_version > FORMAT_VERSION {
        return Err(DecodeError::UnsupportedVersion(header.format_version));
    }
    // Version 1 is the only one so far. When version 2 exists, decode the old body type
    // here and convert it: `if header.format_version == 1 { v1 → v2 }`.
    let envelope: Envelope<T> =
        rmp_serde::from_slice(bytes).map_err(|e| DecodeError::Corrupt(e.to_string()))?;
    Ok(envelope.body)
}

/// Format version 1.
pub(crate) mod v1 {
    use super::*;

    /// `run.msgpack`: static metadata. The full configuration is stored so that later
    /// changes to the defaults cannot alter an existing run.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct RunFile {
        pub run_id: String,
        pub num_inputs: u32,
        pub num_outputs: u32,
        pub population_size: u64,
        pub seed: u64,
        pub config: NeatConfig,
        /// Set when the run was forked from another run. Missing in files written before
        /// forking existed, which reads as `None`.
        #[serde(default)]
        pub forked_from: Option<ForkRecord>,
    }

    /// The run and generation a fork started from.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct ForkRecord {
        pub run: String,
        pub generation: u64,
    }

    /// `manifest.msgpack` at the persistence root: an index of the runs. It is only a
    /// cache, written after every commit and rebuilt from the run directories whenever it
    /// is missing or unreadable. Nothing in the library depends on it being correct;
    /// external tools may use it to list runs without scanning the directories.
    #[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
    pub(crate) struct ManifestFile {
        /// Sorted by run ID.
        pub runs: Vec<ManifestEntry>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct ManifestEntry {
        pub id: String,
        /// The newest recorded generation, if any.
        pub latest_generation: Option<u64>,
        /// Whether the last session ended with `finalize_generation` and the run has not
        /// been opened again since.
        pub finalized: bool,
    }

    /// `working.msgpack`: the current, not yet evaluated generation.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct WorkingFile {
        pub state: PopulationState,
    }

    /// `generations/generation-NNNNNN.msgpack`: an evaluated generation.
    ///
    /// `state` is the population exactly as it was evaluated, including the random
    /// generator and counters, and `fitness` is what was submitted. Together they are
    /// enough to evolve the next generation again, which is how finalized runs are
    /// resumed and how a crash during `evolve` is recovered.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct GenerationFile {
        pub fitness: Vec<f64>,
        pub summary: Summary,
        pub state: PopulationState,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct Summary {
        pub best_fitness: f64,
        pub mean_fitness: f64,
        pub num_species: u64,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct PopulationState {
        pub generation: u64,
        pub rng: RngState,
        pub innovations: InnovationState,
        pub next_species_id: u64,
        pub next_individual_id: u64,
        pub best_fitness: Option<f64>,
        pub last_improved_generation: u64,
        /// In population order.
        pub individuals: Vec<IndividualRecord>,
        /// Oldest first.
        pub species: Vec<SpeciesRecord>,
        /// The compatibility threshold for the next speciation, saved only when
        /// `NeatConfig::target_species` makes it change (F5).
        ///
        /// Generation files store this struct positionally (as an array), so this field
        /// must stay **last**: files written before it existed, and runs with a fixed
        /// threshold, have one element fewer, which reads as `None`. A fixed-threshold
        /// generation file is therefore byte-identical to the layout before F5.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub compatibility_threshold: Option<f64>,
    }

    /// The ChaCha8 generator's position. `word_pos` is a `u128` split into two halves,
    /// because MessagePack has no 128-bit integers.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct RngState {
        pub seed: [u8; 32],
        pub stream: u64,
        pub word_pos_high: u64,
        pub word_pos_low: u64,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct InnovationState {
        pub next_innovation: u64,
        pub next_node_id: u32,
        /// `(source, target, innovation)`.
        pub connections: Vec<(u32, u32, u64)>,
        /// `(split innovation, hidden nodes created by splitting it)`.
        pub splits: Vec<(u64, Vec<u32>)>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct IndividualRecord {
        pub id: u64,
        /// Empty, one or two parent IDs.
        pub parents: Vec<u64>,
        pub species_id: u64,
        pub genome: GenomeRecord,
    }

    /// Bias, input and output nodes are implied by the counts; only hidden nodes are
    /// listed.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct GenomeRecord {
        pub hidden_nodes: Vec<u32>,
        /// `(innovation, source, target, weight, enabled)`, sorted by innovation.
        pub connections: Vec<(u64, u32, u32, f64, bool)>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct SpeciesRecord {
        pub id: u64,
        pub representative: GenomeRecord,
        /// Population positions of the members.
        pub members: Vec<u64>,
        pub created_generation: u64,
        pub best_fitness: Option<f64>,
        pub last_improved_generation: u64,
    }
}

/// `generations/generation-000042.msgpack`
pub(crate) fn generation_file_name(generation: u64) -> String {
    format!("generation-{generation:06}.msgpack")
}

/// The generation number in a generation file name, if it is one.
pub(crate) fn parse_generation_file_name(name: &str) -> Option<u64> {
    name.strip_prefix("generation-")?
        .strip_suffix(".msgpack")?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_version_checks() {
        let run = v1::RunFile {
            run_id: "000001".into(),
            num_inputs: 2,
            num_outputs: 1,
            population_size: 150,
            seed: 7,
            config: NeatConfig::default(),
            forked_from: None,
        };
        let bytes = encode_named(KIND_RUN, &run);
        assert_eq!(decode::<v1::RunFile>(KIND_RUN, &bytes).unwrap(), run);
        assert!(matches!(
            decode::<v1::RunFile>(KIND_WORKING, &bytes),
            Err(DecodeError::Corrupt(_))
        ));
        assert!(matches!(
            decode::<v1::RunFile>(KIND_RUN, &bytes[..bytes.len() / 2]),
            Err(DecodeError::Corrupt(_))
        ));

        let mut future = envelope(KIND_RUN, &run);
        future.format_version = FORMAT_VERSION + 1;
        let bytes = rmp_serde::to_vec_named(&future).unwrap();
        assert!(matches!(
            decode::<v1::RunFile>(KIND_RUN, &bytes),
            Err(DecodeError::UnsupportedVersion(2))
        ));
    }

    #[test]
    fn run_files_without_fork_field_still_load() {
        // The layout of version-1 run files before `forked_from` was added.
        #[derive(Serialize)]
        struct OldRunFile {
            run_id: String,
            num_inputs: u32,
            num_outputs: u32,
            population_size: u64,
            seed: u64,
            config: NeatConfig,
        }
        let old = OldRunFile {
            run_id: "000001".into(),
            num_inputs: 2,
            num_outputs: 1,
            population_size: 10,
            seed: 1,
            config: NeatConfig::default(),
        };
        let decoded: v1::RunFile = decode(KIND_RUN, &encode_named(KIND_RUN, &old)).unwrap();
        assert_eq!(decoded.forked_from, None);
        assert_eq!(decoded.seed, 1);
    }

    #[test]
    fn generation_file_names() {
        assert_eq!(generation_file_name(42), "generation-000042.msgpack");
        assert_eq!(
            parse_generation_file_name("generation-000042.msgpack"),
            Some(42)
        );
        assert_eq!(
            parse_generation_file_name(".generation-000042.msgpack.tmp-1-1"),
            None
        );
        assert_eq!(parse_generation_file_name("working.msgpack"), None);
    }
}
