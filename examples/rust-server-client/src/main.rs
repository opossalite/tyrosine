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
//! that evaluates the networks is not the one that should own the runs: several
//! evaluators sharing one machine's run store, an evaluator embedded in a game engine
//! or another process, or a run that must outlive the program that drives it.

use std::io::{Read, Write};
use std::process::ExitCode;

use tyrosine::{NeatConfig, RunConfig};
use tyrosine_server::protocol::{
    ClientMessage, ErrorPayload, FrameError, Op, PROTOCOL_VERSION, Reply, ServerMessage, decode,
    encode, read_frame, write_frame,
};
use tyrosine_server::socket;

const POPULATION: usize = 150;
/// The project (a named folder of runs on the server) this example keeps its runs in.
const PROJECT: &str = "xor-example";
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
    /// The server refused the request. `code` is stable; `committed` is set for
    /// persistence errors (see the user guide).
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
    let config = RunConfig {
        num_inputs: 2,
        num_outputs: 1,
        population_size: POPULATION,
        seed: 1,
        neat: NeatConfig::default(),
    };
    // Runs live in projects. Create ours the first time; afterwards it already exists.
    match client.call(Op::CreateProject {
        name: PROJECT.into(),
    }) {
        Ok(_) => println!("created project {PROJECT}"),
        Err(ClientError::Server(e)) if e.code == "project_exists" => {}
        Err(e) => return Err(e),
    }
    let Reply::RunId(run_id) = client.call(Op::CreateRun {
        project: PROJECT.into(),
        config,
    })?
    else {
        unreachable!("CreateRun answers with RunId")
    };
    // The ID is how this run is resumed later: `Op::OpenRun { project, id }`.
    println!("created run {run_id} in project {PROJECT}");

    for _ in 0..300 {
        let mut error = vec![0.0; POPULATION];
        let mut correct = [true; POPULATION];
        for (inputs, target) in XOR {
            // One row per individual, flattened (row-major).
            let flat: Vec<f64> = inputs.repeat(POPULATION);
            let Reply::Outputs { values, .. } = client.call(Op::Activate { inputs: flat })? else {
                unreachable!("Activate answers with Outputs")
            };
            for (i, out) in values.iter().enumerate() {
                error[i] += (out - target).abs();
                correct[i] &= (*out > 0.5) == (target > 0.5);
            }
        }
        let fitness: Vec<f64> = error.iter().map(|e| (4.0 - e) * (4.0 - e)).collect();
        let Reply::Info(info) = client.call(Op::Info)? else {
            unreachable!("Info answers with Info")
        };
        if correct.contains(&true) {
            // Save this last generation and close the run; it can be reopened later.
            client.call(Op::FinalizeGeneration { fitness })?;
            println!("XOR solved in generation {}", info.generation);
            show_history(client, &run_id)?;
            return Ok(true);
        }
        client.call(Op::Evolve { fitness })?;
    }
    println!("XOR was not solved within 300 generations");
    Ok(false)
}

/// The saved history is available to any client, even without an open run.
fn show_history(client: &mut Client<impl Read + Write>, run_id: &str) -> Result<(), ClientError> {
    let Reply::Generations(generations) = client.call(Op::ListGenerations {
        project: PROJECT.into(),
        run: run_id.to_owned(),
    })?
    else {
        unreachable!("ListGenerations answers with Generations")
    };
    println!(
        "{} generations saved; best fitness every 10:",
        generations.len()
    );
    for &generation in generations.iter().step_by(10) {
        let Reply::Generation(record) = client.call(Op::Generation {
            project: PROJECT.into(),
            run: run_id.to_owned(),
            generation,
        })?
        else {
            unreachable!("Generation answers with Generation")
        };
        println!(
            "  generation {generation:3}: best {:6.3}, mean {:6.3}, {} species",
            record.summary.best_fitness, record.summary.mean_fitness, record.summary.num_species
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
