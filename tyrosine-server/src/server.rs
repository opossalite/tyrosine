// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The server: one session per connection, each with at most one open run.
//!
//! The server holds no NEAT logic. It decodes requests, calls the `tyrosine` library, and
//! encodes the results. Clients never choose paths: everything lives under the server's
//! root, and run IDs are validated by the library.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use interprocess::local_socket::Listener;
use interprocess::local_socket::traits::Listener as _;
use tyrosine::{Project, Run, TyrosineError};

use crate::protocol::{
    ClientMessage, ErrorPayload, FrameError, MAX_FRAME_BYTES, Op, PROTOCOL_VERSION, Reply,
    ServerMessage, decode, encode, read_frame, write_frame,
};

/// A server for one Tyrosine root: a folder of named projects, `root/projects/<name>`.
pub struct Server {
    root: PathBuf,
}

impl Server {
    /// A server that keeps its projects under `root`, creating the directory if needed.
    pub fn new(root: impl Into<PathBuf>) -> Result<Server, TyrosineError> {
        let root = root.into();
        std::fs::create_dir_all(&root).map_err(|e| TyrosineError::Persistence {
            committed: false,
            path: root.display().to_string(),
            message: e.to_string(),
        })?;
        Ok(Server { root })
    }

    /// The existing project called `name`. Names are checked, so clients cannot reach
    /// anything outside the root.
    fn project(&self, name: &str) -> Result<Project, TyrosineError> {
        Project::open(Project::path_in_root(&self.root, name)?)
    }

    /// The root folder.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Accept connections forever, one thread per connection. Returns only if accepting
    /// fails for good.
    pub fn serve(self: Arc<Self>, listener: Listener) -> io::Result<()> {
        loop {
            match listener.accept() {
                Ok(stream) => {
                    let server = Arc::clone(&self);
                    std::thread::Builder::new()
                        .name("tyrosine-session".into())
                        .spawn(move || server.serve_connection(stream))?;
                }
                Err(e) if is_transient(&e) => {}
                Err(e) => return Err(e),
            }
        }
    }

    /// Run one session on a connection until it ends. When this returns the session's
    /// run, if any, has been closed (not finalized) and released.
    pub fn serve_connection<S: Read + Write>(&self, mut stream: S) {
        // A failed write only means the client is gone, which ends the session anyway.
        let _ = self.session(&mut stream);
    }

    fn session<S: Read + Write>(&self, stream: &mut S) -> io::Result<()> {
        // --- Handshake ---
        let hello = match read_message(stream)? {
            Incoming::Closed => return Ok(()),
            Incoming::Message(m) => m,
            Incoming::Rejected(error) => return respond(stream, 0, Err(error)),
        };
        match hello {
            ClientMessage::Hello {
                protocol_version, ..
            } if protocol_version == PROTOCOL_VERSION => {
                send(
                    stream,
                    &ServerMessage::Welcome {
                        protocol_version: PROTOCOL_VERSION,
                        server_version: env!("CARGO_PKG_VERSION").to_owned(),
                    },
                )?;
            }
            ClientMessage::Hello {
                protocol_version, ..
            } => {
                let error = ErrorPayload::protocol(
                    "version_mismatch",
                    format!(
                        "the server speaks protocol version {PROTOCOL_VERSION}, \
                         the client sent {protocol_version}"
                    ),
                );
                return respond(stream, 0, Err(error));
            }
            ClientMessage::Request { id, .. } => {
                let error = ErrorPayload::protocol(
                    "expected_hello",
                    "the first message of a connection must be Hello",
                );
                return respond(stream, id, Err(error));
            }
        }

        // --- Requests, one at a time ---
        let mut session = Session {
            server: self,
            run: None,
        };
        loop {
            match read_message(stream)? {
                Incoming::Closed => return Ok(()),
                Incoming::Rejected(error) if error.code == "frame_too_large" => {
                    return respond(stream, 0, Err(error));
                }
                Incoming::Rejected(error) => respond(stream, 0, Err(error))?,
                Incoming::Message(ClientMessage::Hello { .. }) => {
                    let error = ErrorPayload::protocol("unexpected_hello", "already greeted");
                    respond(stream, 0, Err(error))?;
                }
                Incoming::Message(ClientMessage::Request { id, op }) => {
                    respond(stream, id, session.handle(op))?;
                }
            }
        }
    }
}

/// Errors from `accept` that do not mean the listener is broken.
fn is_transient(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::Interrupted
            | io::ErrorKind::WouldBlock
    )
}

/// What arrived on the connection.
#[allow(
    clippy::large_enum_variant,
    reason = "one value per message, matched at once; boxing would only add an allocation"
)]
enum Incoming {
    /// The client closed the connection between messages.
    Closed,
    Message(ClientMessage),
    /// The frame was read but is not a valid message (or is too large).
    Rejected(ErrorPayload),
}

/// Read the next message. `Err` means the connection itself failed.
fn read_message<R: Read>(reader: &mut R) -> io::Result<Incoming> {
    match read_frame(reader) {
        Ok(None) => Ok(Incoming::Closed),
        Ok(Some(bytes)) => Ok(match decode::<ClientMessage>(&bytes) {
            Ok(message) => Incoming::Message(message),
            Err(e) => Incoming::Rejected(ErrorPayload::protocol(
                "bad_message",
                format!("could not decode the message: {e}"),
            )),
        }),
        Err(FrameError::TooLarge(length)) => Ok(Incoming::Rejected(ErrorPayload::protocol(
            "frame_too_large",
            format!("a frame of {length} bytes exceeds the limit of {MAX_FRAME_BYTES}"),
        ))),
        Err(FrameError::Io(e)) => Err(e),
    }
}

fn send<W: Write>(writer: &mut W, message: &ServerMessage) -> io::Result<()> {
    let bytes = encode(message).map_err(io::Error::other)?;
    write_frame(writer, &bytes)
}

/// Send a response. A result too large for one frame is replaced by an error, so the
/// client always gets an answer.
fn respond<W: Write>(
    writer: &mut W,
    id: u64,
    result: Result<Reply, ErrorPayload>,
) -> io::Result<()> {
    let message = ServerMessage::Response { id, result };
    let bytes = encode(&message).map_err(io::Error::other)?;
    if bytes.len() > MAX_FRAME_BYTES as usize {
        let error = ErrorPayload::protocol(
            "reply_too_large",
            format!("the reply of {} bytes exceeds the frame limit", bytes.len()),
        );
        return send(
            writer,
            &ServerMessage::Response {
                id,
                result: Err(error),
            },
        );
    }
    write_frame(writer, &bytes)
}

/// The state of one connection.
struct Session<'a> {
    server: &'a Server,
    /// Dropping the run closes it without finalizing, and releases its lock.
    run: Option<Run>,
}

impl Session<'_> {
    fn handle(&mut self, op: Op) -> Result<Reply, ErrorPayload> {
        match op {
            // --- Projects ---
            Op::CreateProject { name } => {
                Project::create(Project::path_in_root(&self.server.root, &name)?)?;
                Ok(Reply::Done)
            }
            Op::ListProjects => Ok(Reply::Projects(Project::list_in_root(&self.server.root)?)),

            // --- Session ---
            Op::CreateRun { project, config } => {
                self.require_no_run()?;
                let run = self.server.project(&project)?.create_run(config)?;
                let id = run.id().to_owned();
                self.run = Some(run);
                Ok(Reply::RunId(id))
            }
            Op::CreateRunInMemory { config } => {
                self.require_no_run()?;
                let run = Run::create_in_memory(config)?;
                let id = run.id().to_owned();
                self.run = Some(run);
                Ok(Reply::RunId(id))
            }
            Op::OpenRun { project, id } => {
                self.require_no_run()?;
                self.run = Some(self.server.project(&project)?.open_run(&id)?);
                Ok(Reply::Done)
            }
            Op::ForkRun {
                project,
                run,
                generation,
            } => {
                self.require_no_run()?;
                let fork = self.server.project(&project)?.fork_run(&run, generation)?;
                let id = fork.id().to_owned();
                self.run = Some(fork);
                Ok(Reply::RunId(id))
            }
            Op::CloseRun => {
                self.run = None;
                Ok(Reply::Done)
            }

            // --- Primary workflow ---
            Op::Activate { inputs } => {
                let run = self.run()?;
                let config = run.info().config;
                let mut values = vec![0.0; config.population_size * config.num_outputs];
                run.activate_flat(&inputs, &mut values)?;
                Ok(Reply::Outputs {
                    rows: config.population_size as u64,
                    values,
                })
            }
            Op::ActivateSubset { positions, inputs } => {
                let run = self.run()?;
                let num_inputs = run.info().config.num_inputs;
                let expected = positions.len().saturating_mul(num_inputs);
                if inputs.len() != expected {
                    return Err(TyrosineError::BatchLength {
                        expected,
                        actual: inputs.len(),
                    }
                    .into());
                }
                let rows: Vec<Vec<f64>> = (0..positions.len())
                    .map(|r| inputs[r * num_inputs..(r + 1) * num_inputs].to_vec())
                    .collect();
                let positions: Vec<usize> = positions.iter().map(|&p| position(p)).collect();
                let outputs = run.activate_subset(&positions, &rows)?;
                Ok(Reply::Outputs {
                    rows: outputs.len() as u64,
                    values: outputs.into_iter().flatten().collect(),
                })
            }
            Op::Evolve { fitness } => {
                self.run_mut()?.evolve(&fitness)?;
                Ok(Reply::Done)
            }
            Op::FinalizeGeneration { fitness } => {
                let run = self.run_mut()?;
                let result = run.finalize_generation(&fitness);
                // Even if only a trailing write failed, the generation is recorded and
                // the session is over: the run is closed either way.
                if run.info().finalized {
                    self.run = None;
                }
                result?;
                Ok(Reply::Done)
            }

            // --- Live inspection ---
            Op::Info => Ok(Reply::Info(self.run()?.info())),
            Op::Individuals => Ok(Reply::Individuals(self.run()?.individuals())),
            Op::Individual { position: p } => {
                Ok(Reply::Individual(self.run()?.individual(position(p))?))
            }
            Op::Genome { position: p } => Ok(Reply::Genome(self.run()?.genome(position(p))?)),
            Op::Species => Ok(Reply::Species(self.run()?.species())),

            // --- Saved runs ---
            Op::ListRuns { project } => Ok(Reply::Runs(self.server.project(&project)?.runs()?)),
            Op::ListGenerations { project, run } => Ok(Reply::Generations(
                self.server.project(&project)?.generations(&run)?,
            )),
            Op::Generation {
                project,
                run,
                generation,
            } => Ok(Reply::Generation(
                self.server
                    .project(&project)?
                    .generation(&run, generation)?,
            )),
            Op::Lineage {
                project,
                run,
                individual,
            } => Ok(Reply::Lineage(
                self.server.project(&project)?.lineage(&run, individual)?,
            )),
        }
    }

    fn require_no_run(&self) -> Result<(), ErrorPayload> {
        match &self.run {
            None => Ok(()),
            Some(run) => Err(ErrorPayload::protocol(
                "run_already_open",
                format!("run {} is open; close it first", run.id()),
            )),
        }
    }

    fn run(&self) -> Result<&Run, ErrorPayload> {
        self.run.as_ref().ok_or_else(ErrorPayload::no_open_run)
    }

    fn run_mut(&mut self) -> Result<&mut Run, ErrorPayload> {
        self.run.as_mut().ok_or_else(ErrorPayload::no_open_run)
    }
}

/// A position from the wire. Values that do not fit are out of range for any population.
fn position(p: u64) -> usize {
    usize::try_from(p).unwrap_or(usize::MAX)
}
