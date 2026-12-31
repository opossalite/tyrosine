// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Evolve a network that computes XOR from a separate Rust program, through a running
//! tyrosine-server.
//!
//! ```text
//! tyrosine-server &                          start the server (once)
//! cargo run --release                        connect on the default socket
//! cargo run --release -- --socket <path>     or on another one
//! ```
//!
//! Why talk to a server from Rust, when the library is right there? When the program
//! that evaluates the networks is not the one that should own the lineages: several
//! evaluators sharing one machine's store of lineages, an evaluator embedded in a game
//! engine or another process, or a lineage that must outlive the program that drives it.

use std::io::{Read, Write};
use std::process::ExitCode;

use tyrosine::LineageConfig;
use tyrosine_server::protocol::{
    ClientMessage, ErrorPayload, FrameError, LineageRef, Op, PROTOCOL_VERSION, Reply,
    ServerMessage, decode, encode, read_frame, write_frame,
};
use tyrosine_server::socket;

const POPULATION: usize = 150;
/// The project (a named folder of lineages on the server) this example keeps its lineages in.
const PROJECT: &str = "xor-example";
/// The lineage to evolve, created the first time.
const LINEAGE: &str = "xor";
const XOR: [([f64; 2], f64); 4] = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
];

/// Why a call failed.
#[derive(Debug)]
enum ClientError {
    /// The connection failed or the server sent something unreadable.
    Connection(String),
    /// The server refused the request. `code` is stable: match on it.
    Server(ErrorPayload),
}

impl std::fmt::Display for ClientError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClientError::Connection(message) => write!(f, "connection: {message}"),
            ClientError::Server(e) => write!(f, "{:?}/{}: {}", e.layer, e.code, e.message),
        }
    }
}

/// One connection to the server: send a request, wait for its response. Generic over the
/// stream, so it works with whatever `socket::connect` returns on each operating system.
struct Client<S> {
    stream: S,
    next_id: u64,
}

impl Client<()> {
    fn connect(socket_name: &str) -> Result<Client<impl Read + Write>, ClientError> {
        let stream = socket::connect(socket_name).map_err(|e| {
            ClientError::Connection(format!(
                "cannot connect to {socket_name} ({e}); is tyrosine-server running?"
            ))
        })?;
        let mut client = Client { stream, next_id: 1 };
        client.send(&ClientMessage::Hello {
            protocol_version: PROTOCOL_VERSION,
            client_name: "rust-example".into(),
        })?;
        match client.receive()? {
            ServerMessage::Welcome { server_version, .. } => {
                println!("connected to tyrosine-server {server_version}");
                Ok(client)
            }
            ServerMessage::Response { result, .. } => Err(match result {
                Err(e) => ClientError::Server(e),
                Ok(_) => ClientError::Connection("expected a welcome".into()),
            }),
        }
    }
}

impl<S: Read + Write> Client<S> {
    fn call(&mut self, op: Op) -> Result<Reply, ClientError> {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&ClientMessage::Request { id, op })?;
        match self.receive()? {
            ServerMessage::Response { result, .. } => result.map_err(ClientError::Server),
            ServerMessage::Welcome { .. } => {
                Err(ClientError::Connection("unexpected welcome".into()))
            }
        }
    }

    fn send(&mut self, message: &ClientMessage) -> Result<(), ClientError> {
        let bytes = encode(message).map_err(|e| ClientError::Connection(e.to_string()))?;
        write_frame(&mut self.stream, &bytes).map_err(|e| ClientError::Connection(e.to_string()))
    }

    fn receive(&mut self) -> Result<ServerMessage, ClientError> {
        match read_frame(&mut self.stream) {
            Ok(Some(bytes)) => decode(&bytes).map_err(|e| ClientError::Connection(e.to_string())),
            Ok(None) => Err(ClientError::Connection(
                "the server closed the connection".into(),
            )),
            Err(FrameError::Io(e)) => Err(ClientError::Connection(e.to_string())),
            Err(e) => Err(ClientError::Connection(format!("{e:?}"))),
        }
    }
}

fn solve_xor(client: &mut Client<impl Read + Write>) -> Result<bool, ClientError> {
    // Lineages live in projects; the server creates ours with its first lineage.
    let (project, lineage) = (PROJECT.to_owned(), LINEAGE.to_owned());
    let exists = client.call(Op::LineageExists {
        project: project.clone(),
        lineage: lineage.clone(),
    })?;
    if exists == Reply::Exists(true) {
        println!("continuing lineage {LINEAGE} in project {PROJECT}");
        client.call(Op::OpenLineage { project, lineage })?;
    } else {
        println!("creating lineage {LINEAGE} in project {PROJECT}");
        client.call(Op::CreateLineage {
            project,
            lineage,
            config: LineageConfig::new(2, 1).population_size(POPULATION).seed(1),
        })?;
    }

    for _ in 0..300 {
        let mut error = vec![0.0; POPULATION];
        let mut correct = [true; POPULATION];
        for (inputs, target) in XOR {
            // One row per individual, flattened (row-major).
            let flat: Vec<f64> = inputs.repeat(POPULATION);
            let Reply::Outputs { values, .. } = client.call(Op::ActivateAll { inputs: flat })?
            else {
                unreachable!("ActivateAll answers with Outputs")
            };
            for (i, out) in values.iter().enumerate() {
                error[i] += (out - target).abs();
                correct[i] &= (*out > 0.5) == (target > 0.5);
            }
        }
        let fitness: Vec<f64> = error.iter().map(|e| (4.0 - e).max(0.0).powi(2)).collect();
        // Evolve saves this generation with its fitness, and summarizes it.
        let Reply::Summary(summary) = client.call(Op::Evolve { fitness })? else {
            unreachable!("Evolve answers with Summary")
        };
        if let Some(winner) = correct.iter().position(|&c| c) {
            println!(
                "XOR solved in generation {} by the individual at position {winner}",
                summary.generation
            );
            client.call(Op::CloseLineage)?;
            show_history(client, LINEAGE, summary.generation)?;
            return Ok(true);
        }
    }
    println!("XOR was not solved within 300 generations");
    Ok(false)
}

/// Saved lineages can be read by any client, without opening them.
fn show_history(
    client: &mut Client<impl Read + Write>,
    id: &str,
    last: u64,
) -> Result<(), ClientError> {
    let lineage = LineageRef::Saved {
        project: PROJECT.into(),
        lineage: id.to_owned(),
    };
    let Reply::Lineage(summary) = client.call(Op::Info {
        lineage: lineage.clone(),
    })?
    else {
        unreachable!("Info answers with Lineage")
    };
    println!(
        "{} generations saved; best fitness every 10:",
        summary.num_evaluated
    );
    for generation in (0..=last).step_by(10) {
        let Reply::Generation(info) = client.call(Op::Generation {
            lineage: lineage.clone(),
            generation,
        })?
        else {
            unreachable!("Generation answers with Generation")
        };
        let s = info.summary.expect("evaluated generations have a summary");
        println!(
            "  generation {generation:3}: best {:6.3}, mean {:6.3}, {} species",
            s.best_fitness, s.mean_fitness, s.num_species
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let socket_name = match &args[..] {
        [] => socket::default_socket(),
        [flag, path] if flag == "--socket" => path.clone(),
        _ => {
            eprintln!("usage: tyrosine-example-server-client [--socket <path>]");
            return ExitCode::from(2);
        }
    };
    match Client::connect(&socket_name).and_then(|mut client| solve_xor(&mut client)) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
