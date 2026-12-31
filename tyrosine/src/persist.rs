// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persistence file formats (plan §2.2, §2.7).
//!
//! These types are separate from the in-memory types (R15), so the file format can stay
//! stable while the implementation changes. Every file starts with an envelope that names
//! the file kind and its format version; a reader rejects versions newer than its own.
//!
//! Generation files are at version 1, or version 2 if they were trimmed
//! ([`body::TrimmedGenerationFile`]). `lineage.msgpack` is at version 4, and older ones are
//! no longer read: version 4 keeps the whole [`LineageConfig`] in `config`.
//!
//! Encoding: `lineage.msgpack` uses named fields (MessagePack maps) so
//! it is readable with generic tools. Generation files use positional encoding
//! (arrays) to stay compact.

use serde::de::{DeserializeOwned, IgnoredAny};
use serde::{Deserialize, Serialize};

use crate::config::LineageConfig;
use crate::views::EarlierConfig;

pub(crate) const KIND_LINEAGE: &str = "tyrosine.lineage";
pub(crate) const KIND_GENERATION: &str = "tyrosine.generation";

const LINEAGE_VERSION: u16 = 4;
const FULL_GENERATION_VERSION: u16 = 1;
const TRIMMED_GENERATION_VERSION: u16 = 2;

/// The newest format version of a file kind that this build reads.
pub(crate) fn format_version(kind: &str) -> u16 {
    if kind == KIND_LINEAGE {
        LINEAGE_VERSION
    } else {
        TRIMMED_GENERATION_VERSION
    }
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

fn envelope<'a, T: Serialize>(kind: &str, format_version: u16, body: &'a T) -> Envelope<&'a T> {
    Envelope {
        kind: kind.to_owned(),
        format_version,
        tyrosine_version: env!("CARGO_PKG_VERSION").to_owned(),
        body,
    }
}

/// Encode `lineage.msgpack`, with named fields.
pub(crate) fn encode_lineage(file: &body::LineageFile) -> Vec<u8> {
    rmp_serde::to_vec_named(&envelope(KIND_LINEAGE, LINEAGE_VERSION, file))
        .expect("in-memory encoding cannot fail")
}

/// Encode a generation file, positionally.
pub(crate) fn encode_generation(file: &body::GenerationFile) -> Vec<u8> {
    rmp_serde::to_vec(&envelope(KIND_GENERATION, FULL_GENERATION_VERSION, file))
        .expect("in-memory encoding cannot fail")
}

/// Encode a trimmed generation file, positionally.
pub(crate) fn encode_trimmed_generation(file: &body::TrimmedGenerationFile) -> Vec<u8> {
    rmp_serde::to_vec(&envelope(KIND_GENERATION, TRIMMED_GENERATION_VERSION, file))
        .expect("in-memory encoding cannot fail")
}

/// A generation file, full or trimmed.
pub(crate) enum StoredGeneration {
    Full(body::GenerationFile),
    Trimmed(body::TrimmedGenerationFile),
}

/// Decode a generation file of either form.
pub(crate) fn decode_generation(bytes: &[u8]) -> Result<StoredGeneration, DecodeError> {
    if check_header(KIND_GENERATION, bytes)? == TRIMMED_GENERATION_VERSION {
        decode_body(bytes).map(StoredGeneration::Trimmed)
    } else {
        decode_body(bytes).map(StoredGeneration::Full)
    }
}

/// The CRC-32 (as in zlib) of a population's encoded state. A trimmed generation keeps it, to
/// notice if computing the generation again gives something else.
pub(crate) fn checksum(state: &body::PopulationState) -> u32 {
    crc32(&rmp_serde::to_vec(state).expect("in-memory encoding cannot fail"))
}

fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut value = i as u32;
            let mut bit = 0;
            while bit < 8 {
                value = (value >> 1) ^ (0xEDB8_8320 * (value & 1));
                bit += 1;
            }
            table[i] = value;
            i += 1;
        }
        table
    };
    !bytes.iter().fold(!0, |crc, &byte| {
        (crc >> 8) ^ TABLE[((crc ^ u32::from(byte)) & 0xFF) as usize]
    })
}

/// Decode a file of the given kind, checking the envelope first.
pub(crate) fn decode<T: DeserializeOwned>(kind: &str, bytes: &[u8]) -> Result<T, DecodeError> {
    check_header(kind, bytes)?;
    // To keep reading an old layout, decode its body type here and convert it.
    decode_body(bytes)
}

/// The format version of a file, which must be of the given kind and readable.
fn check_header(kind: &str, bytes: &[u8]) -> Result<u16, DecodeError> {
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
    if kind == KIND_LINEAGE && header.format_version < LINEAGE_VERSION {
        return Err(DecodeError::Corrupt("its format is too old".into()));
    }
    Ok(header.format_version)
}

fn decode_body<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, DecodeError> {
    let envelope: Envelope<T> =
        rmp_serde::from_slice(bytes).map_err(|e| DecodeError::Corrupt(e.to_string()))?;
    Ok(envelope.body)
}

/// The file bodies.
pub(crate) mod body {
    use super::*;

    /// `lineage.msgpack`: static metadata. The full configuration is stored so that later
    /// changes to the defaults cannot alter an existing lineage.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct LineageFile {
        pub lineage_id: String,
        pub config: LineageConfig,
        /// The settings of earlier generations, oldest first, if the lineage is a fork that
        /// changed them.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub earlier_configs: Vec<EarlierConfig>,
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

    /// A generation that was trimmed: everything but the genomes, the innovation records and
    /// the random generator, which are computed again from an earlier generation when they are
    /// needed.
    ///
    /// Every field is where [`GenerationFile`] and [`PopulationState`] have it, with nil for
    /// what is left out. So what reads only a part of a file ([`GenerationSummaryOnly`],
    /// [`GenerationIds`]) reads both forms.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct TrimmedGenerationFile {
        pub fitness: Vec<f64>,
        pub summary: Summary,
        pub state: TrimmedState,
        /// The [`checksum`] of the state that was in the full file.
        pub checksum: u32,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct TrimmedState {
        pub generation: u64,
        rng: (),
        innovations: (),
        pub next_species_id: u64,
        pub next_individual_id: u64,
        pub best_fitness: Option<f64>,
        pub last_improved_generation: u64,
        pub individuals: Vec<TrimmedIndividual>,
        pub species: Vec<TrimmedSpecies>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct TrimmedIndividual {
        pub id: u64,
        pub parents: Vec<u64>,
        pub species_id: u64,
        genome: (),
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub(crate) struct TrimmedSpecies {
        pub id: u64,
        representative: (),
        pub members: Vec<u64>,
        pub created_generation: u64,
        pub best_fitness: Option<f64>,
        pub last_improved_generation: u64,
    }

    impl From<GenerationFile> for TrimmedGenerationFile {
        fn from(file: GenerationFile) -> TrimmedGenerationFile {
            let checksum = checksum(&file.state);
            let state = file.state;
            TrimmedGenerationFile {
                fitness: file.fitness,
                summary: file.summary,
                state: TrimmedState {
                    generation: state.generation,
                    rng: (),
                    innovations: (),
                    next_species_id: state.next_species_id,
                    next_individual_id: state.next_individual_id,
                    best_fitness: state.best_fitness,
                    last_improved_generation: state.last_improved_generation,
                    individuals: state
                        .individuals
                        .into_iter()
                        .map(|i| TrimmedIndividual {
                            id: i.id,
                            parents: i.parents,
                            species_id: i.species_id,
                            genome: (),
                        })
                        .collect(),
                    species: state
                        .species
                        .into_iter()
                        .map(|s| TrimmedSpecies {
                            id: s.id,
                            representative: (),
                            members: s.members,
                            created_generation: s.created_generation,
                            best_fitness: s.best_fitness,
                            last_improved_generation: s.last_improved_generation,
                        })
                        .collect(),
                },
                checksum,
            }
        }
    }

    /// A generation file read for its summary only: the rest is skipped without being
    /// decoded. Must follow the field order of [`GenerationFile`].
    #[derive(Deserialize)]
    pub(crate) struct GenerationSummaryOnly {
        _fitness: IgnoredAny,
        pub summary: Summary,
        _state: IgnoredAny,
        #[serde(default)]
        _checksum: Option<IgnoredAny>,
    }

    /// A generation file read for its individuals' IDs and parents only (for ancestry).
    /// Must follow the field order of [`GenerationFile`] and [`PopulationState`].
    #[derive(Deserialize)]
    pub(crate) struct GenerationIds {
        _fitness: IgnoredAny,
        _summary: IgnoredAny,
        pub state: StateIds,
        #[serde(default)]
        _checksum: Option<IgnoredAny>,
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
        /// `LineageConfig::target_species` makes it change (F5).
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
    fn lineage_files_from_before_version_4_are_refused() {
        let old = envelope(KIND_LINEAGE, 3, &());
        let bytes = rmp_serde::to_vec_named(&old).unwrap();
        match decode::<()>(KIND_LINEAGE, &bytes) {
            Err(DecodeError::Corrupt(message)) => assert!(message.contains("too old")),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn round_trip_and_version_checks() {
        let lineage = body::LineageFile {
            lineage_id: "000001".into(),
            config: LineageConfig::new(2, 1).seed(7),
            earlier_configs: Vec::new(),
            forked_from: None,
            created_at: None,
            founders: Vec::new(),
        };
        let bytes = encode_lineage(&lineage);
        assert_eq!(
            decode::<body::LineageFile>(KIND_LINEAGE, &bytes).unwrap(),
            lineage
        );
        assert!(matches!(
            decode::<body::LineageFile>(KIND_GENERATION, &bytes),
            Err(DecodeError::Corrupt(_))
        ));
        assert!(matches!(
            decode::<body::LineageFile>(KIND_LINEAGE, &bytes[..bytes.len() / 2]),
            Err(DecodeError::Corrupt(_))
        ));

        let future = envelope(KIND_LINEAGE, format_version(KIND_LINEAGE) + 1, &lineage);
        let bytes = rmp_serde::to_vec_named(&future).unwrap();
        assert!(matches!(
            decode::<body::LineageFile>(KIND_LINEAGE, &bytes),
            Err(DecodeError::UnsupportedVersion(5))
        ));
    }

    #[test]
    fn crc32_is_the_one_of_zlib() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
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
