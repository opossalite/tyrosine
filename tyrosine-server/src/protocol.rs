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
//! {"Request": {"id": 7, "op": {"Activate": {"inputs": [0.0, 1.0, ...]}}}}
//! ```
//!
//! # A session
//!
//! 1. The client sends `Hello`; the server answers `Welcome` (or a `version_mismatch`
//!    error, and closes the connection).
//! 2. The client sends `Request`s one at a time; each gets exactly one `Response` with
//!    the same `id`. Messages that cannot be understood get a response with `id` 0.
//!
//! Each connection is a session with at most one open run. When the connection drops,
//! the run is closed, not finalized.

use std::io::{self, Read, Write};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tyrosine::{
    GenerationRecord, GenomeView, IndividualView, Lineage, RunConfig, RunInfo, RunSummary,
    SpeciesView, TyrosineError,
};

/// The protocol version. The server only talks to clients that send the same number.
pub const PROTOCOL_VERSION: u32 = 1;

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

/// What a client can ask for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Op {
    // --- Projects (no open run needed) ---
    /// Create a project: a named folder of runs in the server's root. Fails with
    /// `project_exists` if there already is one. → `Reply::Done`
    CreateProject {
        /// 1 to 64 ASCII letters, digits, `-` or `_`.
        name: String,
    },
    /// The names of all projects, sorted. → `Reply::Projects`
    ListProjects,

    // --- Session ---
    /// Create a run in a project, and open it. Every evaluated generation is saved.
    /// → `Reply::RunId`
    CreateRun {
        /// The project's name. It must exist (see `CreateProject`).
        project: String,
        /// The configuration of the run.
        config: RunConfig,
    },
    /// Create a run that is never saved, and open it. It ends with the session; its ID is
    /// `memory`. → `Reply::RunId`
    CreateRunInMemory {
        /// The configuration of the run.
        config: RunConfig,
    },
    /// Open a saved run to continue it. → `Reply::Done`
    OpenRun {
        /// The project's name.
        project: String,
        /// The run's ID.
        id: String,
    },
    /// Start a new run in the same project from a saved generation of a run, and open
    /// it. → `Reply::RunId`
    ForkRun {
        /// The project's name.
        project: String,
        /// The run to fork.
        run: String,
        /// The generation to start from.
        generation: u64,
    },
    /// Close the open run without finalizing it. Does nothing if no run is open.
    /// → `Reply::Done`
    CloseRun,

    // --- Primary workflow (needs an open run) ---
    /// Activate every individual once. `inputs` is row-major, one row of `num_inputs`
    /// values per individual. → `Reply::Outputs`
    Activate {
        /// `population_size × num_inputs` values.
        inputs: Vec<f64>,
    },
    /// Activate some individuals: row `j` of `inputs` goes to the individual at
    /// `positions[j]`. → `Reply::Outputs`
    ActivateSubset {
        /// The population positions to activate.
        positions: Vec<u64>,
        /// `positions.len() × num_inputs` values, row-major.
        inputs: Vec<f64>,
    },
    /// Record the fitness of the current generation and evolve the next. → `Reply::Done`
    Evolve {
        /// One finite value per individual.
        fitness: Vec<f64>,
    },
    /// Record the fitness of the current generation without evolving, and close the
    /// run. It can be opened again later. → `Reply::Done`
    FinalizeGeneration {
        /// One finite value per individual.
        fitness: Vec<f64>,
    },

    // --- Live inspection (needs an open run) ---
    /// → `Reply::Info`
    Info,
    /// → `Reply::Individuals`
    Individuals,
    /// → `Reply::Individual`
    Individual {
        /// The population position.
        position: u64,
    },
    /// → `Reply::Genome`
    Genome {
        /// The population position.
        position: u64,
    },
    /// → `Reply::Species`
    Species,

    // --- Saved runs (no open run needed) ---
    /// The runs of a project. → `Reply::Runs`
    ListRuns {
        /// The project's name.
        project: String,
    },
    /// The saved generation numbers of a run. → `Reply::Generations`
    ListGenerations {
        /// The project's name.
        project: String,
        /// The run's ID.
        run: String,
    },
    /// Everything saved about one generation of a run. → `Reply::Generation`
    Generation {
        /// The project's name.
        project: String,
        /// The run's ID.
        run: String,
        /// The generation number.
        generation: u64,
    },
    /// The ancestors and descendants of an individual. → `Reply::Lineage`
    Lineage {
        /// The project's name.
        project: String,
        /// The run's ID.
        run: String,
        /// The individual's ID.
        individual: u64,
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
    /// The ID of a run.
    RunId(String),
    /// Activation results, flat and row-major.
    Outputs {
        /// The number of rows.
        rows: u64,
        /// `rows × num_outputs` values.
        values: Vec<f64>,
    },
    /// A summary of the open run.
    Info(RunInfo),
    /// Every individual of the current generation.
    Individuals(Vec<IndividualView>),
    /// One individual.
    Individual(IndividualView),
    /// One genome.
    Genome(GenomeView),
    /// The species of the current generation.
    Species(Vec<SpeciesView>),
    /// The names of the projects.
    Projects(Vec<String>),
    /// The runs of a project.
    Runs(Vec<RunSummary>),
    /// The recorded generation numbers of a run.
    Generations(Vec<u64>),
    /// One recorded generation.
    Generation(GenerationRecord),
    /// The ancestry of an individual.
    Lineage(Lineage),
}

/// Where an error came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorLayer {
    /// The connection or framing failed.
    Transport,
    /// The message was invalid or out of place: a bad frame, no `Hello`, an unknown
    /// protocol version, or an operation that needs an open run when none is open.
    Protocol,
    /// The library returned an error ([`TyrosineError`]).
    Application,
}

/// A failed request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorPayload {
    /// Where the error came from.
    pub layer: ErrorLayer,
    /// A stable `snake_case` code, such as `fitness_length`, `run_busy` or
    /// `no_open_run`. Match on this, not on the message.
    pub code: String,
    /// A description for people.
    pub message: String,
    /// Only for `persistence` errors: whether the operation took effect anyway.
    ///
    /// `Some(true)` means the operation completed (for `Evolve`, the new generation is
    /// saved and current), and only a later, non-essential write failed: do **not**
    /// resubmit. `Some(false)` means nothing changed and the request may be retried.
    /// Absent (`None`) for every other error. Not sent when absent, and a payload without
    /// it decodes as `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub committed: Option<bool>,
}

impl ErrorPayload {
    pub(crate) fn protocol(code: &str, message: impl Into<String>) -> ErrorPayload {
        ErrorPayload {
            layer: ErrorLayer::Protocol,
            code: code.to_owned(),
            message: message.into(),
            committed: None,
        }
    }

    pub(crate) fn no_open_run() -> ErrorPayload {
        ErrorPayload::protocol("no_open_run", "this operation needs an open run")
    }
}

impl From<TyrosineError> for ErrorPayload {
    fn from(error: TyrosineError) -> ErrorPayload {
        let committed = match &error {
            TyrosineError::Persistence { committed, .. } => Some(*committed),
            _ => None,
        };
        ErrorPayload {
            layer: ErrorLayer::Application,
            code: error.code().to_owned(),
            message: error.to_string(),
            committed,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistence_errors_say_whether_they_committed() {
        for committed in [true, false] {
            let payload = ErrorPayload::from(TyrosineError::Persistence {
                committed,
                path: "runs/a/working.msgpack".into(),
                message: "disk full".into(),
            });
            assert_eq!(payload.code, "persistence");
            assert_eq!(payload.committed, Some(committed));
            let back: ErrorPayload = decode(&encode(&payload).unwrap()).unwrap();
            assert_eq!(back, payload);
        }

        // Other errors carry no flag, and send no key for it.
        let payload = ErrorPayload::from(TyrosineError::RunBusy { id: "a".into() });
        assert_eq!(payload.committed, None);
        assert_eq!(ErrorPayload::no_open_run().committed, None);
        let bytes = encode(&payload).unwrap();
        let as_map: std::collections::BTreeMap<String, rmp_serde::Raw> =
            rmp_serde::from_slice(&bytes).unwrap();
        assert!(!as_map.contains_key("committed"));

        // A payload from before the field existed still decodes.
        #[derive(Serialize)]
        struct Old {
            layer: ErrorLayer,
            code: String,
            message: String,
        }
        let old = Old {
            layer: ErrorLayer::Application,
            code: "run_busy".into(),
            message: "busy".into(),
        };
        let back: ErrorPayload = decode(&rmp_serde::to_vec_named(&old).unwrap()).unwrap();
        assert_eq!(back.committed, None);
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
            op: Op::Individual { position: 3 },
        };
        let bytes = encode(&message).unwrap();
        // The field names are in the bytes, so other languages can read the map.
        for name in ["Request", "id", "op", "Individual", "position"] {
            assert!(
                bytes.windows(name.len()).any(|w| w == name.as_bytes()),
                "{name} missing"
            );
        }
        assert_eq!(decode::<ClientMessage>(&bytes).unwrap(), message);
        assert!(decode::<ClientMessage>(b"\xc1garbage").is_err());
    }
}
