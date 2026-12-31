// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The wire protocol: messages, errors and framing (`docs/INTERFACES.md` §3).
//!
//! # Framing
//!
//! Every message is one frame: a 4-byte big-endian length, then that many bytes of
//! MessagePack. Structs are encoded as maps with field names, and enums the way `serde`
//! does by default: a variant with data is a map with one entry (`{"Request": {...}}`),
//! and a variant without data is just its name (`"Done"`). `Result` is
//! `{"Ok": ...}` or `{"Err": ...}`. So a request to activate looks like this, as JSON:
//!
//! ```text
//! {"Request": {"id": 7, "op": {"ActivateAll": {"inputs": [0.0, 1.0, ...]}}}}
//! ```
//!
//! # A session
//!
//! 1. The client sends `Hello`; the server answers `Welcome` (or a `version_mismatch`
//!    error, and closes the connection).
//! 2. The client sends `Request`s one at a time; each gets exactly one `Response` with
//!    the same `id`. Messages that cannot be understood get a response with `id` 0.
//!
//! Each connection is a session with at most one open lineage. When the connection
//! drops, the lineage is closed, and the session's temporary project, if any, is deleted.

use std::collections::BTreeMap;
use std::io::{self, Read, Write};

use serde::de::{DeserializeOwned, IgnoredAny};
use serde::{Deserialize, Serialize};
use tyrosine::{
    Ancestry, GenerationSummary, GenomeView, IndividualId, IndividualView, LineageConfig,
    LineageSummary, SpeciesView, TyrosineError,
};

/// The protocol version. The server only talks to clients that send the same number.
pub const PROTOCOL_VERSION: u32 = 5;

/// The largest frame, in bytes, that either side accepts.
pub const MAX_FRAME_BYTES: u32 = 256 * 1024 * 1024;

/// A message from a client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(
    clippy::large_enum_variant,
    reason = "messages are short-lived, and these exact types are the interface"
)]
pub enum ClientMessage {
    /// The first message of every connection.
    Hello {
        /// The protocol version the client speaks.
        protocol_version: u32,
        /// A name for logs and diagnostics.
        client_name: String,
    },
    /// An operation. The reply carries the same `id`.
    Request {
        /// Chosen by the client; echoed in the response.
        id: u64,
        /// What to do.
        op: Op,
    },
}

/// A message from the server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(
    clippy::large_enum_variant,
    reason = "messages are short-lived, and these exact types are the interface"
)]
pub enum ServerMessage {
    /// The answer to a successful `Hello`.
    Welcome {
        /// The protocol version of the server.
        protocol_version: u32,
        /// The version of `tyrosine-server`.
        server_version: String,
    },
    /// The answer to a request.
    Response {
        /// The `id` of the request, or 0 if the request could not be understood.
        id: u64,
        /// The outcome.
        result: Result<Reply, ErrorPayload>,
    },
}

/// Which lineage a read operation is about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LineageRef {
    /// The lineage open in this session (`no_open_lineage` if there is none).
    Open,
    /// Any saved lineage, read without locking it, like a
    /// [`LineageHistory`](tyrosine::LineageHistory).
    Saved {
        /// The project's name.
        project: String,
        /// The lineage's ID.
        lineage: String,
    },
}

/// What a client can ask for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Op {
    // --- Projects ---
    /// The names of all projects, sorted. → `Reply::Projects`
    ListProjects,
    /// The lineages of a project. → `Reply::Lineages`
    ListLineages {
        /// The project's name.
        project: String,
    },
    /// Whether a project has a lineage with this ID. `false` if there is no such project.
    /// → `Reply::Exists`
    LineageExists {
        /// The project's name.
        project: String,
        /// The lineage's ID.
        lineage: String,
    },
    /// Delete a saved lineage for good. `lineage_busy` if it is open in any session or
    /// program, including this session. → `Reply::Done`
    DeleteLineage {
        /// The project's name.
        project: String,
        /// The lineage's ID.
        lineage: String,
    },
    /// The default configuration, for 1 input and 1 output. → `Reply::Config`
    DefaultConfig,

    // --- Session: at most one open lineage; opening one closes the previous one ---
    /// Create a lineage in a project, and open it. The project is created if there is
    /// none. `lineage_exists` if there is one with this ID. → `Reply::Done`
    CreateLineage {
        /// The project's name: 1 to 64 ASCII letters, digits, `-` or `_`.
        project: String,
        /// The ID of the new lineage: 1 to 64 ASCII letters, digits, `-` or `_`.
        lineage: String,
        /// The configuration of the lineage.
        config: LineageConfig,
    },
    /// Create a lineage in this session's temporary project, and open it. The project
    /// is deleted when the connection closes. → `Reply::Done`
    CreateTemporaryLineage {
        /// The ID of the new lineage, unique in this session.
        lineage: String,
        /// The configuration of the lineage.
        config: LineageConfig,
    },
    /// Open a saved lineage to continue it. → `Reply::Done`
    OpenLineage {
        /// The project's name.
        project: String,
        /// The lineage's ID.
        lineage: String,
    },
    /// Start a new lineage from an evaluated generation of another, and open it. The
    /// fork is made in the source's project. → `Reply::Done`
    ForkLineage {
        /// The lineage to fork.
        source: LineageRef,
        /// The last generation to copy; the fork's current generation is the next one.
        generation: u64,
        /// The ID of the fork.
        lineage: String,
        /// The settings to change from there on, by name. May be left out.
        #[serde(default)]
        changes: Changes,
    },
    /// Close the open lineage. Does nothing if none is open. → `Reply::Done`
    CloseLineage,

    // --- The open lineage ---
    /// The current generation, not yet evaluated. → `Reply::Generation`
    Current,
    /// Activate one network of the current generation. → `Reply::Outputs` with one row
    Activate {
        /// The individual's position in the population.
        position: u64,
        /// `num_inputs` values.
        inputs: Vec<f64>,
    },
    /// Activate every network of the current generation once. `inputs` is row-major,
    /// one row of `num_inputs` values per individual. → `Reply::Outputs` with
    /// `population_size` rows
    ActivateAll {
        /// `population_size × num_inputs` values.
        inputs: Vec<f64>,
    },
    /// Save the fitness of the current generation and evolve the next. → `Reply::Summary`
    Evolve {
        /// One finite value per individual.
        fitness: Vec<f64>,
    },

    // --- Reading the open lineage or a saved one ---
    /// → `Reply::Lineage`
    Info {
        /// Which lineage.
        lineage: LineageRef,
    },
    /// An evaluated generation. → `Reply::Generation`
    Generation {
        /// Which lineage.
        lineage: LineageRef,
        /// The generation number.
        generation: u64,
    },
    /// One genome of an evaluated generation, or of the current generation of the open
    /// lineage. → `Reply::Genome`
    Genome {
        /// Which lineage.
        lineage: LineageRef,
        /// The generation number.
        generation: u64,
        /// The population position.
        position: u64,
    },
    /// The ancestors of an individual. → `Reply::Ancestry`
    Ancestry {
        /// Which lineage.
        lineage: LineageRef,
        /// The individual's ID.
        individual: IndividualId,
        /// Only ancestors alive in this many generations before the individual's first;
        /// all of them if absent.
        #[serde(default)]
        generations_back: Option<u64>,
    },
    /// The descendants of an individual, in order of first appearance.
    /// → `Reply::Descendants`
    Descendants {
        /// Which lineage.
        lineage: LineageRef,
        /// The individual's ID.
        individual: IndividualId,
    },
}

/// The successful answers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(
    clippy::large_enum_variant,
    reason = "messages are short-lived, and these exact types are the interface"
)]
pub enum Reply {
    /// The operation succeeded and has nothing to return.
    Done,
    /// Whether it exists.
    Exists(bool),
    /// The names of the projects.
    Projects(Vec<String>),
    /// The lineages of a project.
    Lineages(Vec<LineageSummary>),
    /// One lineage.
    Lineage(LineageSummary),
    /// The configuration of a lineage.
    Config(LineageConfig),
    /// Activation results, flat and row-major.
    Outputs {
        /// The number of rows.
        rows: u64,
        /// `rows × num_outputs` values.
        values: Vec<f64>,
    },
    /// One generation.
    Generation(GenerationInfo),
    /// What evaluating a generation showed.
    Summary(SummaryInfo),
    /// One genome.
    Genome(GenomeView),
    /// The ancestry of an individual.
    Ancestry(Ancestry),
    /// The descendants of an individual.
    Descendants(Vec<IndividualId>),
}

/// A [`GenerationSummary`] without the network: no network is ever sent, and a client
/// that wants the best genome asks for it with `Genome`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SummaryInfo {
    /// The generation number.
    pub generation: u64,
    /// The highest fitness.
    pub best_fitness: f64,
    /// The mean fitness.
    pub mean_fitness: f64,
    /// The number of species.
    pub num_species: u64,
    /// The species with the highest share; on a tie, the oldest.
    pub best_species: u64,
    /// The individual with the highest fitness; on a tie, the one at the lowest position.
    pub best_id: IndividualId,
    /// Its position.
    pub best_position: u64,
}

impl From<&GenerationSummary> for SummaryInfo {
    fn from(s: &GenerationSummary) -> SummaryInfo {
        SummaryInfo {
            generation: s.generation,
            best_fitness: s.best_fitness,
            mean_fitness: s.mean_fitness,
            num_species: s.num_species as u64,
            best_species: s.best_species,
            best_id: s.best_id,
            best_position: s.best_position as u64,
        }
    }
}

/// The wire form of [`tyrosine::GenerationInfo`]: the summary is a [`SummaryInfo`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationInfo {
    /// The generation number.
    pub number: u64,
    /// `None` for the current generation.
    pub summary: Option<SummaryInfo>,
    /// In position order.
    pub individuals: Vec<IndividualView>,
    /// Oldest first.
    pub species: Vec<SpeciesView>,
}

impl From<tyrosine::GenerationInfo> for GenerationInfo {
    fn from(info: tyrosine::GenerationInfo) -> GenerationInfo {
        GenerationInfo {
            number: info.number,
            summary: info.summary.as_ref().map(SummaryInfo::from),
            individuals: info.individuals,
            species: info.species,
        }
    }
}

/// Where an error came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorLayer {
    /// The connection or framing failed.
    Transport,
    /// The message was invalid or out of place: a bad frame, no `Hello`, an unknown
    /// protocol version, or an operation that needs an open lineage when none is open.
    Protocol,
    /// The library returned an error ([`TyrosineError`]).
    Application,
}

/// A failed request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorPayload {
    /// Where the error came from.
    pub layer: ErrorLayer,
    /// A stable `snake_case` code, such as `fitness_length`, `lineage_busy` or
    /// `no_open_lineage`. Match on this, not on the message.
    pub code: String,
    /// A description for people.
    pub message: String,
}

impl ErrorPayload {
    pub(crate) fn protocol(code: &str, message: impl Into<String>) -> ErrorPayload {
        ErrorPayload {
            layer: ErrorLayer::Protocol,
            code: code.to_owned(),
            message: message.into(),
        }
    }

    pub(crate) fn no_open_lineage() -> ErrorPayload {
        ErrorPayload::protocol("no_open_lineage", "this operation needs an open lineage")
    }
}

impl From<TyrosineError> for ErrorPayload {
    fn from(error: TyrosineError) -> ErrorPayload {
        ErrorPayload {
            layer: ErrorLayer::Application,
            code: error.code().to_owned(),
            message: error.to_string(),
        }
    }
}

/// Why a frame could not be read.
#[derive(Debug)]
pub enum FrameError {
    /// The connection failed, or closed in the middle of a frame.
    Io(io::Error),
    /// The frame announces more than [`MAX_FRAME_BYTES`].
    TooLarge(u32),
}

impl From<io::Error> for FrameError {
    fn from(e: io::Error) -> FrameError {
        FrameError::Io(e)
    }
}

/// Read one frame. `Ok(None)` means the other side closed the connection cleanly,
/// between frames.
pub fn read_frame<R: Read>(reader: &mut R) -> Result<Option<Vec<u8>>, FrameError> {
    let mut header = [0u8; 4];
    let mut filled = 0;
    while filled < header.len() {
        match reader.read(&mut header[filled..]) {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into()),
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    let length = u32::from_be_bytes(header);
    if length > MAX_FRAME_BYTES {
        return Err(FrameError::TooLarge(length));
    }
    // Read through `take` so memory is only used for bytes that actually arrive, not for
    // whatever length the sender claims.
    let mut payload = Vec::new();
    let read = reader
        .by_ref()
        .take(u64::from(length))
        .read_to_end(&mut payload)?;
    if read != length as usize {
        return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
    }
    Ok(Some(payload))
}

/// Write one frame and flush it.
pub fn write_frame<W: Write>(writer: &mut W, payload: &[u8]) -> io::Result<()> {
    let length = u32::try_from(payload.len())
        .ok()
        .filter(|&l| l <= MAX_FRAME_BYTES)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "frame too large"))?;
    // One write, so a frame is not split into a tiny header packet and the rest.
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&length.to_be_bytes());
    frame.extend_from_slice(payload);
    writer.write_all(&frame)?;
    writer.flush()
}

/// Encode a message the way the protocol requires (MessagePack with field names).
pub fn encode<T: Serialize>(message: &T) -> Result<Vec<u8>, rmp_serde::encode::Error> {
    rmp_serde::to_vec_named(message)
}

/// Decode a message.
pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, rmp_serde::decode::Error> {
    rmp_serde::from_slice(bytes)
}

/// The error for a name that is not a setting, if there is one. The known names come from the
/// type itself, so they cannot drift.
fn check_names<V>(names: &BTreeMap<String, V>) -> Result<(), TyrosineError> {
    let bytes = encode(&LineageConfig::new(1, 1)).expect("a configuration can be encoded");
    let known: BTreeMap<String, IgnoredAny> = decode(&bytes).expect("it is a map");
    match names.keys().find(|name| !known.contains_key(*name)) {
        Some(name) => Err(TyrosineError::InvalidConfig(format!(
            "unknown setting `{name}`"
        ))),
        None => Ok(()),
    }
}

/// The error for an encoded request that creates a lineage with an unknown setting in its
/// `config`.
///
/// Decoding ignores names it does not know, so without this check a misspelled setting
/// would silently keep its default.
pub(crate) fn unknown_setting(request: &[u8]) -> Option<TyrosineError> {
    type Names = BTreeMap<String, IgnoredAny>;
    #[derive(Deserialize)]
    enum Message {
        Request { op: HasConfig },
    }
    #[derive(Deserialize)]
    enum HasConfig {
        CreateLineage { config: Names },
        CreateTemporaryLineage { config: Names },
    }
    let Message::Request { op } = decode(request).ok()?;
    let (HasConfig::CreateLineage { config } | HasConfig::CreateTemporaryLineage { config }) = op;
    check_names(&config).err()
}

/// Some of the settings of a [`LineageConfig`], by name.
pub type Changes = BTreeMap<String, Setting>;

/// The value of any setting, as it is sent. `Off` is null.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[allow(missing_docs, reason = "the names say it all")]
pub enum Setting {
    Flag(bool),
    Whole(u64),
    Number(f64),
    Text(String),
    Map(BTreeMap<String, f64>),
    Off,
}

/// `config` with some settings changed. The error is for the client.
pub(crate) fn changed(
    config: &LineageConfig,
    changes: Changes,
) -> Result<LineageConfig, TyrosineError> {
    check_names(&changes)?;
    let invalid = |e: rmp_serde::decode::Error| {
        TyrosineError::InvalidConfig(format!("a changed setting has the wrong type: {e}"))
    };
    let all = encode(config).expect("a configuration can be encoded");
    let mut settings: Changes = decode(&all).map_err(invalid)?;
    settings.extend(changes);
    decode(&encode(&settings).expect("settings can be encoded")).map_err(invalid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_errors_keep_their_code() {
        let payload = ErrorPayload::from(TyrosineError::LineageBusy { id: "a".into() });
        assert_eq!(payload.layer, ErrorLayer::Application);
        assert_eq!(payload.code, "lineage_busy");
        let back: ErrorPayload = decode(&encode(&payload).unwrap()).unwrap();
        assert_eq!(back, payload);
        assert_eq!(ErrorPayload::no_open_lineage().code, "no_open_lineage");
    }

    #[test]
    fn settings_can_be_changed_by_name() {
        let config = LineageConfig::new(2, 1)
            .seed(u64::MAX)
            .initial_connectivity(tyrosine::InitialConnectivity::Partial(0.5));
        let change = |name: &str, value| changed(&config, [(name.to_owned(), value)].into());
        assert_eq!(changed(&config, Changes::new()).unwrap(), config);
        assert_eq!(
            change("weight_limit", Setting::Off).unwrap(),
            config.clone().weight_limit(None)
        );
        assert_eq!(
            change("weight_limit", Setting::Whole(2)).unwrap(),
            config.clone().weight_limit(Some(2.0))
        );
        assert_eq!(
            change("trim_history", Setting::Flag(true)).unwrap(),
            config.clone().trim_history(true)
        );
        for (name, value) in [
            ("trim_history", Setting::Whole(1)),
            ("weight_limits", Setting::Off),
            ("seed", Setting::Off),
            ("target_species", Setting::Number(0.5)),
            ("add_node_rate", Setting::Text("high".into())),
        ] {
            let error = change(name, value).unwrap_err();
            assert!(matches!(error, TyrosineError::InvalidConfig(_)), "{error}");
        }
    }

    #[test]
    fn generations_go_on_the_wire_without_networks() {
        let project = tyrosine::Project::temporary().unwrap();
        let mut lineage = project
            .create_lineage("000001", LineageConfig::new(2, 1).population_size(10))
            .unwrap();
        let summary = lineage.evolve(&[1.0; 10]).unwrap();
        let info = GenerationInfo::from(lineage.generation(0).unwrap().info());
        assert_eq!(info.summary, Some(SummaryInfo::from(&summary)));
        assert_eq!(info.individuals.len(), 10);
        let current = GenerationInfo::from(lineage.current().info());
        assert_eq!((current.number, current.summary), (1, None));
    }

    #[test]
    fn frames_round_trip() {
        let mut wire = Vec::new();
        write_frame(&mut wire, b"hello").unwrap();
        write_frame(&mut wire, b"").unwrap();
        assert_eq!(&wire[..4], &[0, 0, 0, 5]);
        let mut reader = &wire[..];
        assert_eq!(read_frame(&mut reader).unwrap().unwrap(), b"hello");
        assert_eq!(read_frame(&mut reader).unwrap().unwrap(), b"");
        assert!(read_frame(&mut reader).unwrap().is_none(), "clean end");
    }

    #[test]
    fn truncated_frames_are_errors() {
        // Header cut short.
        assert!(matches!(
            read_frame(&mut &[0u8, 0][..]),
            Err(FrameError::Io(_))
        ));
        // Payload cut short.
        let wire = [0u8, 0, 0, 9, 1, 2, 3];
        assert!(matches!(read_frame(&mut &wire[..]), Err(FrameError::Io(_))));
    }

    #[test]
    fn oversized_frames_are_refused_before_reading_them() {
        let wire = (MAX_FRAME_BYTES + 1).to_be_bytes();
        assert!(matches!(
            read_frame(&mut &wire[..]),
            Err(FrameError::TooLarge(n)) if n == MAX_FRAME_BYTES + 1
        ));
        // The limit itself is allowed (the payload is simply missing here).
        let wire = MAX_FRAME_BYTES.to_be_bytes();
        assert!(matches!(read_frame(&mut &wire[..]), Err(FrameError::Io(_))));
    }

    #[test]
    fn messages_use_named_fields() {
        let message = ClientMessage::Request {
            id: 7,
            op: Op::Genome {
                lineage: LineageRef::Saved {
                    project: "xor".into(),
                    lineage: "000001".into(),
                },
                generation: 2,
                position: 3,
            },
        };
        let bytes = encode(&message).unwrap();
        // The field names are in the bytes, so other languages can read the map.
        for name in [
            "Request", "id", "op", "Genome", "Saved", "lineage", "position",
        ] {
            assert!(
                bytes.windows(name.len()).any(|w| w == name.as_bytes()),
                "{name} missing"
            );
        }
        assert_eq!(decode::<ClientMessage>(&bytes).unwrap(), message);
        assert!(decode::<ClientMessage>(b"\xc1garbage").is_err());
    }
}
