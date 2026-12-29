// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persistence file formats (plan §2.2, §2.7).
//!
//! These types are separate from the in-memory types (R15), so the file format can stay
//! stable while the implementation changes. Every file starts with an envelope that names
//! the file kind and its format version; a reader rejects versions newer than its own.
//!
//! Everything is at version 1, except `lineage.msgpack`. Its versions have the same
//! layout:
//!
//! - Version 1, from before every network used `tanh`, is no longer read.
//! - Version 2 is written for ordinary lineages.
//! - Version 3 is written only for lineages with `founders`. A version that did not know
//!   them would start from random networks instead, so it must refuse the file.
//!
//! Encoding: `lineage.msgpack` uses named fields (MessagePack maps) so
//! it is readable with generic tools. Generation files use positional encoding
//! (arrays) to stay compact.

use serde::de::{DeserializeOwned, IgnoredAny};
use serde::{Deserialize, Serialize};

use crate::config::NeatConfig;

pub(crate) const KIND_LINEAGE: &str = "tyrosine.lineage";
pub(crate) const KIND_GENERATION: &str = "tyrosine.generation";

/// The newest format version of a file kind that this build reads.
pub(crate) fn format_version(kind: &str) -> u16 {
    if kind == KIND_LINEAGE { 3 } else { 1 }
}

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
        format_version: format_version(kind),
        tyrosine_version: env!("CARGO_PKG_VERSION").to_owned(),
        body,
    }
}

/// Encode `lineage.msgpack`, in the oldest version that can express it.
pub(crate) fn encode_lineage(file: &v1::LineageFile) -> Vec<u8> {
    let mut envelope = envelope(KIND_LINEAGE, file);
    envelope.format_version = if file.founders.is_empty() { 2 } else { 3 };
    rmp_serde::to_vec_named(&envelope).expect("in-memory encoding cannot fail")
}

/// Encode a generation file, positionally.
pub(crate) fn encode_generation(file: &v1::GenerationFile) -> Vec<u8> {
    rmp_serde::to_vec(&envelope(KIND_GENERATION, file)).expect("in-memory encoding cannot fail")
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
    if header.format_version > format_version(kind) {
        return Err(DecodeError::UnsupportedVersion(header.format_version));
    }
    if kind == KIND_LINEAGE && header.format_version < 2 {
        return Err(DecodeError::Corrupt("its format is too old".into()));
    }
    // Both versions of `lineage.msgpack` have the same layout. When a layout changes,
    // decode the old body type here and convert it.
    let envelope: Envelope<T> =
        rmp_serde::from_slice(bytes).map_err(|e| DecodeError::Corrupt(e.to_string()))?;
    Ok(envelope.body)
}

/// The file bodies, as first defined in format version 1.
pub(crate) mod v1 {
    use super::*;

    /// `lineage.msgpack`: static metadata. The full configuration is stored so that later
    /// changes to the defaults cannot alter an existing lineage.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct LineageFile {
        pub lineage_id: String,
        pub num_inputs: u32,
        pub num_outputs: u32,
        pub population_size: u64,
        pub seed: u64,
        pub config: NeatConfig,
        /// Set when the lineage was forked from another one.
        pub forked_from: Option<ForkRecord>,
        /// When the lineage was created, in seconds since 1970 (UTC). Only information:
        /// evolution never depends on it. Older versions ignore it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub created_at: Option<u64>,
        /// The individuals generation 0 was made from. Empty if it was made from random
        /// networks.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub founders: Vec<FounderRecord>,
    }

    /// A founder: its genome, in the numbering of this lineage, and where it came from.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct FounderRecord {
        pub project: String,
        pub lineage: String,
        pub generation: u64,
        pub individual: u64,
        pub fitness: f64,
        /// The index of its species in generation 0.
        pub species: u32,
        pub genome: GenomeRecord,
    }

    /// The lineage a fork was made from, and the last generation copied from it.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct ForkRecord {
        pub lineage: String,
        pub generation: u64,
    }

    /// `generations/generation-NNNNNN.msgpack`: an evaluated generation.
    ///
    /// `state` is the population exactly as it was evaluated, including the random
    /// generator and counters, and `fitness` is what was submitted. Together they are
    /// enough to evolve the next generation again, which is how the current generation
    /// is recomputed whenever a lineage is opened.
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
        pub best_species: u64,
        pub best_id: u64,
        pub best_position: u64,
    }

    /// A generation file read for its summary only: the rest is skipped without being
    /// decoded. Must follow the field order of [`GenerationFile`].
    #[derive(Deserialize)]
    pub(crate) struct GenerationSummaryOnly {
        _fitness: IgnoredAny,
        pub summary: Summary,
        _state: IgnoredAny,
    }

    /// A generation file read for its individuals' IDs and parents only (for ancestry).
    /// Must follow the field order of [`GenerationFile`] and [`PopulationState`].
    #[derive(Deserialize)]
    pub(crate) struct GenerationIds {
        _fitness: IgnoredAny,
        _summary: IgnoredAny,
        pub state: StateIds,
    }

    #[derive(Deserialize)]
    pub(crate) struct StateIds {
        pub generation: u64,
        _rng: IgnoredAny,
        _innovations: IgnoredAny,
        _next_species_id: IgnoredAny,
        pub next_individual_id: u64,
        _best_fitness: IgnoredAny,
        _last_improved_generation: IgnoredAny,
        pub individuals: Vec<IndividualIds>,
        _species: IgnoredAny,
        #[serde(default)]
        _compatibility_threshold: Option<IgnoredAny>,
    }

    #[derive(Deserialize)]
    pub(crate) struct IndividualIds {
        pub id: u64,
        pub parents: Vec<u64>,
        _species_id: IgnoredAny,
        _genome: IgnoredAny,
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
        /// must stay **last**: files written before it existed, and lineages with a fixed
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
    fn lineage_files_from_before_version_2_are_refused() {
        let mut old = envelope(KIND_LINEAGE, &());
        old.format_version = 1;
        let bytes = rmp_serde::to_vec_named(&old).unwrap();
        match decode::<()>(KIND_LINEAGE, &bytes) {
            Err(DecodeError::Corrupt(message)) => assert!(message.contains("too old")),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn round_trip_and_version_checks() {
        let lineage = v1::LineageFile {
            lineage_id: "000001".into(),
            num_inputs: 2,
            num_outputs: 1,
            population_size: 150,
            seed: 7,
            config: NeatConfig::default(),
            forked_from: None,
            created_at: None,
            founders: Vec::new(),
        };
        let bytes = encode_lineage(&lineage);
        assert_eq!(
            decode::<v1::LineageFile>(KIND_LINEAGE, &bytes).unwrap(),
            lineage
        );
        assert!(matches!(
            decode::<v1::LineageFile>(KIND_GENERATION, &bytes),
            Err(DecodeError::Corrupt(_))
        ));
        assert!(matches!(
            decode::<v1::LineageFile>(KIND_LINEAGE, &bytes[..bytes.len() / 2]),
            Err(DecodeError::Corrupt(_))
        ));

        let mut future = envelope(KIND_LINEAGE, &lineage);
        future.format_version = format_version(KIND_LINEAGE) + 1;
        let bytes = rmp_serde::to_vec_named(&future).unwrap();
        assert!(matches!(
            decode::<v1::LineageFile>(KIND_LINEAGE, &bytes),
            Err(DecodeError::UnsupportedVersion(4))
        ));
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
        assert_eq!(parse_generation_file_name("lineage.msgpack"), None);
    }
}
