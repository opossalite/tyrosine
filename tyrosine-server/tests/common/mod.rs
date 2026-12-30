// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A test server on a unique socket, and a minimal client.

#![allow(dead_code)]

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use interprocess::local_socket::Stream;
use tyrosine::LineageConfig;
use tyrosine_server::protocol::{
    ClientMessage, ErrorLayer, ErrorPayload, FrameError, Op, PROTOCOL_VERSION, Reply,
    ServerMessage, decode, encode, read_frame, write_frame,
};
use tyrosine_server::{Server, socket};

/// A scratch directory that is deleted when dropped.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(tag: &str) -> Scratch {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("tysrv-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        Scratch(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The project every test server starts with.
pub const PROJECT: &str = "test";

/// A server listening on its own socket, with its own root, holding the project
/// [`PROJECT`].
pub struct TestServer {
    pub socket: String,
    pub root: PathBuf,
    _scratch: Scratch,
}

impl TestServer {
    pub fn start() -> TestServer {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let scratch = Scratch::new("server");
        let root = scratch.0.join("root");
        let socket = if cfg!(windows) {
            format!("tyrosine-test-{}-{n}", std::process::id())
        } else {
            std::fs::create_dir_all(&scratch.0).unwrap();
            scratch.0.join("s").to_string_lossy().into_owned()
        };
        let server = Arc::new(Server::new(&root).unwrap());
        tyrosine::Project::open(tyrosine::Project::path_in_root(&root, PROJECT).unwrap()).unwrap();
        let listener = socket::bind(&socket).unwrap();
        std::thread::spawn(move || {
            let _ = server.serve(listener);
        });
        TestServer {
            socket,
            root,
            _scratch: scratch,
        }
    }

    /// A connected client that has completed the handshake.
    pub fn client(&self) -> Client {
        let mut client = Client::connect(&self.socket);
        client.send(&ClientMessage::Hello {
            protocol_version: PROTOCOL_VERSION,
            client_name: "tests".into(),
        });
        match client.read() {
            Some(ServerMessage::Welcome {
                protocol_version, ..
            }) => assert_eq!(protocol_version, PROTOCOL_VERSION),
            other => panic!("expected Welcome, got {other:?}"),
        }
        client
    }
}

pub struct Client {
    pub stream: Stream,
    next_id: u64,
}

impl Client {
    /// Connect without saying hello.
    pub fn connect(socket_name: &str) -> Client {
        Client {
            stream: socket::connect(socket_name).unwrap(),
            next_id: 1,
        }
    }

    pub fn send(&mut self, message: &ClientMessage) {
        write_frame(&mut self.stream, &encode(message).unwrap()).unwrap();
    }

    /// The next message, or `None` once the server has closed the connection.
    pub fn read(&mut self) -> Option<ServerMessage> {
        match read_frame(&mut self.stream) {
            Ok(Some(bytes)) => Some(decode(&bytes).expect("a valid server message")),
            Ok(None) => None,
            Err(FrameError::Io(e))
                if matches!(
                    e.kind(),
                    io::ErrorKind::ConnectionReset
                        | io::ErrorKind::BrokenPipe
                        | io::ErrorKind::UnexpectedEof
                ) =>
            {
                None
            }
            Err(e) => panic!("reading from the server failed: {e:?}"),
        }
    }

    /// Send a request and wait for its response.
    pub fn call(&mut self, op: Op) -> Result<Reply, ErrorPayload> {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&ClientMessage::Request { id, op });
        match self.read() {
            Some(ServerMessage::Response {
                id: reply_id,
                result,
            }) => {
                assert_eq!(reply_id, id, "the response must echo the request id");
                result
            }
            other => panic!("expected a response, got {other:?}"),
        }
    }

    pub fn write_raw(&mut self, bytes: &[u8]) {
        self.stream.write_all(bytes).unwrap();
        self.stream.flush().unwrap();
    }

    /// Assert that the server has closed the connection.
    pub fn assert_closed(&mut self) {
        assert!(self.read().is_none(), "the connection should be closed");
    }
}

pub fn assert_error(
    result: Result<Reply, ErrorPayload>,
    layer: ErrorLayer,
    code: &str,
) -> ErrorPayload {
    match result {
        Err(e) => {
            assert_eq!((e.layer, e.code.as_str()), (layer, code), "{}", e.message);
            e
        }
        Ok(reply) => panic!("expected {code}, got {reply:?}"),
    }
}

pub fn config(seed: u64) -> LineageConfig {
    LineageConfig::new(3, 2).population_size(24).seed(seed)
}

/// Row-major inputs for the whole population.
pub fn inputs(config: &LineageConfig, salt: f64) -> Vec<f64> {
    (0..config.population_size * config.num_inputs)
        .map(|i| (i as f64 * 0.37 + salt).sin())
        .collect()
}

/// A fitness that depends on the outputs, so it differs between generations.
pub fn fitness_of(outputs: &[f64], num_outputs: usize) -> Vec<f64> {
    outputs
        .chunks(num_outputs)
        .enumerate()
        .map(|(i, o)| o[0] * 5.0 - o[1] * 3.0 + (i % 4) as f64)
        .collect()
}

pub fn outputs(reply: Result<Reply, ErrorPayload>) -> (u64, Vec<f64>) {
    match reply {
        Ok(Reply::Outputs { rows, values }) => (rows, values),
        other => panic!("expected outputs, got {other:?}"),
    }
}

pub fn lineage_id(reply: Result<Reply, ErrorPayload>) -> String {
    match reply {
        Ok(Reply::LineageId(id)) => id,
        other => panic!("expected a lineage ID, got {other:?}"),
    }
}
