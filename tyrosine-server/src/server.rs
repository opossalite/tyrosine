// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The server: one session per connection, each with at most one open lineage.
//!
//! The server holds no NEAT logic. It decodes requests, calls the `tyrosine` library, and
//! encodes the results. Clients never choose paths: everything lives under the server's
//! root, and lineage IDs are validated by the library.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use interprocess::local_socket::Listener;
use interprocess::local_socket::traits::Listener as _;
use tyrosine::{Generation, Lineage, LineageConfig, LineageHistory, Pick, Project, TyrosineError};

use crate::protocol::{
    Bytes, ClientMessage, ErrorPayload, FrameError, GenerationInfo, LineageRef, MAX_FRAME_BYTES,
    Op, PROTOCOL_VERSION, PickRef, Reply, ServerMessage, SummaryInfo, decode, encode, read_frame,
    unknown_setting, write_frame,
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
            path: root.display().to_string(),
            message: e.to_string(),
        })?;
        Ok(Server { root })
    }

    /// The project called `name`, created if missing. Names are checked, so clients
    /// cannot reach anything outside the root.
    fn project(&self, name: &str) -> Result<Project, TyrosineError> {
        Project::open(Project::path_in_root(&self.root, name)?)
    }

    /// The existing project called `name`: for reading, which never creates anything.
    fn existing_project(&self, name: &str) -> Result<Project, TyrosineError> {
        let path = Project::path_in_root(&self.root, name)?;
        if !Project::list_in_root(&self.root)?.iter().any(|p| p == name) {
            return Err(TyrosineError::ProjectNotFound {
                path: path.display().to_string(),
            });
        }
        Project::open(path)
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
    /// lineage, if any, has been closed and released, and its temporary project deleted.
    pub fn serve_connection<S: Read + Write>(&self, mut stream: S) {
        // A failed write only means the client is gone, which ends the session anyway.
        let _ = self.session(&mut stream);
    }

    fn session<S: Read + Write>(&self, stream: &mut S) -> io::Result<()> {
        // --- Handshake ---
        let hello = match read_message(stream)? {
            Incoming::Closed => return Ok(()),
            Incoming::Message(m) => m,
            Incoming::Invalid { id, .. } => return expected_hello(stream, id),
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
            ClientMessage::Request { id, .. } => return expected_hello(stream, id),
        }

        // --- Requests, one at a time ---
        let mut session = Session {
            server: self,
            lineage: None,
            temporary: None,
        };
        loop {
            match read_message(stream)? {
                Incoming::Closed => return Ok(()),
                Incoming::Rejected(error) if error.code == "frame_too_large" => {
                    return respond(stream, 0, Err(error));
                }
                Incoming::Rejected(error) => respond(stream, 0, Err(error))?,
                Incoming::Invalid { id, error } => respond(stream, id, Err(error))?,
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

fn expected_hello<W: Write>(writer: &mut W, id: u64) -> io::Result<()> {
    let error = ErrorPayload::protocol(
        "expected_hello",
        "the first message of a connection must be Hello",
    );
    respond(writer, id, Err(error))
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
    /// A valid request, refused before it is handled.
    Invalid {
        id: u64,
        error: ErrorPayload,
    },
    /// The frame was read but is not a valid message (or is too large).
    Rejected(ErrorPayload),
}

/// Read the next message. `Err` means the connection itself failed.
fn read_message<R: Read>(reader: &mut R) -> io::Result<Incoming> {
    match read_frame(reader) {
        Ok(None) => Ok(Incoming::Closed),
        Ok(Some(bytes)) => Ok(match decode::<ClientMessage>(&bytes) {
            Ok(ClientMessage::Request {
                id,
                op:
                    op @ (Op::CreateLineage { .. }
                    | Op::CreateTemporaryLineage { .. }
                    | Op::CreateLineageFrom { .. }
                    | Op::Import {
                        config: Some(_), ..
                    }),
            }) => match unknown_setting(&bytes) {
                Some(name) => Incoming::Invalid {
                    id,
                    error: TyrosineError::InvalidConfig(format!("unknown setting `{name}`")).into(),
                },
                None => Incoming::Message(ClientMessage::Request { id, op }),
            },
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
    /// Dropping the lineage closes it and releases its lock.
    lineage: Option<Lineage>,
    /// The session's temporary project, made by the first `CreateTemporaryLineage`.
    /// Deleted when the session ends and no lineage of it is open.
    temporary: Option<Project>,
}

/// A lineage to read: the open one, or a saved one read without locking it.
#[allow(
    clippy::large_enum_variant,
    reason = "one value per request, used at once; boxing would only add an allocation"
)]
enum Source<'s> {
    Open(&'s Lineage),
    Saved(LineageHistory),
}

/// Call the same read method on either kind of source.
macro_rules! read {
    ($source:expr, $method:ident($($arg:expr),*)) => {
        match $source {
            Source::Open(lineage) => lineage.$method($($arg),*),
            Source::Saved(history) => history.$method($($arg),*),
        }
    };
}

impl Session<'_> {
    fn handle(&mut self, op: Op) -> Result<Reply, ErrorPayload> {
        match op {
            // --- Projects ---
            Op::ListProjects => Ok(Reply::Projects(Project::list_in_root(&self.server.root)?)),
            Op::ListLineages { project } => Ok(Reply::Lineages(
                self.server.existing_project(&project)?.lineages()?,
            )),

            Op::DeleteLineage { project, lineage } => {
                self.server
                    .existing_project(&project)?
                    .delete_lineage(&lineage)?;
                Ok(Reply::Done)
            }
            Op::SetLabel {
                project,
                lineage,
                name,
                notes,
            } => {
                self.server
                    .existing_project(&project)?
                    .set_label(&lineage, &name, &notes)?;
                Ok(Reply::Done)
            }
            Op::DefaultConfig => Ok(Reply::Config(LineageConfig::new(1, 1))),
            Op::SuggestConfig { picks } => {
                let sources = self.sources(&picks)?;
                Ok(Reply::Config(LineageConfig::for_picks(&library_picks(
                    &picks, &sources,
                ))?))
            }
            Op::SharedConfig { data } => Ok(Reply::Config(LineageConfig::from_shared(&data.0)?)),

            // --- Session ---
            Op::CreateLineage { project, config } => {
                self.lineage = None;
                let lineage = self.server.project(&project)?.create_lineage(config)?;
                Ok(self.open(lineage))
            }
            Op::CreateTemporaryLineage { config } => {
                self.lineage = None;
                let project = match self.temporary.take() {
                    Some(project) => project,
                    None => Project::temporary()?,
                };
                let lineage = project.create_lineage(config);
                // A project made for a request that failed, and so still empty, is
                // deleted here rather than kept for the rest of the session.
                if lineage.is_ok() || !project.lineages()?.is_empty() {
                    self.temporary = Some(project);
                }
                Ok(self.open(lineage?))
            }
            Op::CreateLineageFrom {
                project,
                config,
                picks,
            } => {
                self.lineage = None;
                let sources = self.sources(&picks)?;
                let lineage = self
                    .server
                    .project(&project)?
                    .create_lineage_from(config, &library_picks(&picks, &sources))?;
                Ok(self.open(lineage))
            }
            Op::Import {
                project,
                data,
                config,
            } => {
                self.lineage = None;
                let project = self.server.project(&project)?;
                let lineage = match config {
                    Some(config) => project.import_with(&data.0, config)?,
                    None => project.import(&data.0)?,
                };
                Ok(self.open(lineage))
            }
            Op::OpenLineage { project, lineage } => {
                self.lineage = None;
                self.lineage = Some(self.server.project(&project)?.lineage(&lineage)?);
                Ok(Reply::Done)
            }
            Op::ForkLineage { source, generation } => {
                let fork = read!(self.source(&source)?, fork_from(generation))?;
                Ok(self.open(fork))
            }
            Op::CloseLineage => {
                self.lineage = None;
                Ok(Reply::Done)
            }

            // --- The open lineage ---
            Op::Current => Ok(Reply::Generation(
                self.open_lineage()?.current().info().into(),
            )),
            Op::Activate {
                position: p,
                inputs,
            } => {
                let current = self.open_lineage()?.current();
                let network = network_at(current, p)?;
                Ok(Reply::Outputs {
                    rows: 1,
                    values: network.try_activate(&inputs)?,
                })
            }
            Op::ActivateAll { inputs } => {
                let lineage = self.open_lineage()?;
                let size = lineage.population_size();
                let mut values = vec![0.0; size * lineage.num_outputs()];
                lineage.activate_all_flat(&inputs, &mut values)?;
                Ok(Reply::Outputs {
                    rows: size as u64,
                    values,
                })
            }
            Op::Evolve { fitness } => {
                let lineage = self
                    .lineage
                    .as_mut()
                    .ok_or_else(ErrorPayload::no_open_lineage)?;
                Ok(Reply::Summary(SummaryInfo::from(
                    &lineage.evolve(&fitness)?,
                )))
            }

            // --- Reading ---
            Op::Info { lineage } => Ok(Reply::Lineage(read!(self.source(&lineage)?, summary())?)),
            Op::Generation {
                lineage,
                generation,
            } => {
                let generation = read!(self.source(&lineage)?, generation(generation))?;
                Ok(Reply::Generation(GenerationInfo::from(generation.info())))
            }
            Op::Genome {
                lineage,
                generation,
                position: p,
            } => {
                let source = self.source(&lineage)?;
                let genome = match source {
                    Source::Open(open) if open.current().number() == generation => {
                        individual_genome(open.current(), p)?
                    }
                    _ => individual_genome(&read!(source, generation(generation))?, p)?,
                };
                Ok(Reply::Genome(genome))
            }
            Op::Ancestry {
                lineage,
                individual,
                generations_back,
            } => {
                let source = self.source(&lineage)?;
                let ancestry = match generations_back {
                    None => read!(source, ancestry(individual))?,
                    Some(back) => read!(source, ancestry_within(individual, back))?,
                };
                Ok(Reply::Ancestry(ancestry))
            }
            Op::Share {
                lineage,
                generation,
                individual,
            } => {
                let source = self.source(&lineage)?;
                let data = match individual {
                    None => read!(source, share_generation(generation))?,
                    Some(id) => read!(source, share_individual(generation, id))?,
                };
                Ok(Reply::Shared(Bytes(data)))
            }
            Op::Descendants {
                lineage,
                individual,
            } => Ok(Reply::Descendants(read!(
                self.source(&lineage)?,
                descendants(individual)
            )?)),
        }
    }

    /// Make `lineage` the open one, and reply with its ID.
    fn open(&mut self, lineage: Lineage) -> Reply {
        let id = lineage.id().clone();
        self.lineage = Some(lineage);
        Reply::LineageId(id)
    }

    fn open_lineage(&self) -> Result<&Lineage, ErrorPayload> {
        self.lineage
            .as_ref()
            .ok_or_else(ErrorPayload::no_open_lineage)
    }

    /// The lineage of each pick.
    fn sources(&self, picks: &[PickRef]) -> Result<Vec<LineageHistory>, ErrorPayload> {
        picks
            .iter()
            .map(|p| {
                let project = self.server.existing_project(&p.project)?;
                Ok(project.inspect_lineage(&p.lineage)?)
            })
            .collect()
    }

    fn source(&self, lineage: &LineageRef) -> Result<Source<'_>, ErrorPayload> {
        Ok(match lineage {
            LineageRef::Open => Source::Open(self.open_lineage()?),
            LineageRef::Saved { project, lineage } => Source::Saved(
                self.server
                    .existing_project(project)?
                    .inspect_lineage(lineage)?,
            ),
        })
    }
}

/// The picks for the library; `sources` holds the lineage of each.
fn library_picks<'a>(picks: &[PickRef], sources: &'a [LineageHistory]) -> Vec<Pick<'a>> {
    picks
        .iter()
        .zip(sources)
        .map(|(p, source)| Pick {
            source,
            generation: p.generation,
            individual: p.individual,
        })
        .collect()
}

/// The network at a position from the wire.
fn network_at(generation: &Generation, p: u64) -> Result<&tyrosine::Network, TyrosineError> {
    generation
        .network(position(p))
        .ok_or_else(|| out_of_range(generation, p))
}

fn individual_genome(
    generation: &Generation,
    p: u64,
) -> Result<tyrosine::GenomeView, TyrosineError> {
    generation
        .individual(position(p))
        .map(|i| i.genome())
        .ok_or_else(|| out_of_range(generation, p))
}

fn out_of_range(generation: &Generation, p: u64) -> TyrosineError {
    TyrosineError::PositionOutOfRange {
        position: position(p),
        size: generation.len(),
    }
}

/// A position from the wire. Values that do not fit are out of range for any population.
fn position(p: u64) -> usize {
    usize::try_from(p).unwrap_or(usize::MAX)
}
