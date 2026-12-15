// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The `tyrosine-server` program.

use std::process::ExitCode;
use std::sync::Arc;

use tyrosine_server::{Server, socket};

const USAGE: &str = "\
Usage: tyrosine-server --root <dir> [--socket <name>]

Serves the Tyrosine NEAT library to other programs over a local socket.

Options:
  --root <dir>      Directory where runs are stored (created if missing). Required.
  --socket <name>   Unix: path of the socket file. Windows: name of the pipe.
                    Default: $XDG_RUNTIME_DIR/tyrosine.sock (or the temp directory)
                    on Unix, \\\\.\\pipe\\tyrosine on Windows.
  -h, --help        Show this help.
  -V, --version     Show the version.
";

fn main() -> ExitCode {
    let mut root = None;
    let mut socket_name = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            "-V" | "--version" => {
                println!("tyrosine-server {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "--root" | "--socket" => {
                let Some(value) = args.next() else {
                    return usage_error(&format!("{arg} needs a value"));
                };
                if arg == "--root" {
                    root = Some(value);
                } else {
                    socket_name = Some(value);
                }
            }
            other => return usage_error(&format!("unknown argument `{other}`")),
        }
    }
    let Some(root) = root else {
        return usage_error("--root is required");
    };
    let socket_name = socket_name.unwrap_or_else(socket::default_socket);

    let server = match Server::new(&root) {
        Ok(server) => Arc::new(server),
        Err(e) => return failure(&format!("cannot use root {root}: {e}")),
    };
    let listener = match socket::bind(&socket_name) {
        Ok(listener) => listener,
        Err(e) => return failure(&format!("cannot listen on {socket_name}: {e}")),
    };
    eprintln!(
        "tyrosine-server {} serving {root} on {socket_name}",
        env!("CARGO_PKG_VERSION")
    );
    match server.serve(listener) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => failure(&format!("stopped accepting connections: {e}")),
    }
}

fn usage_error(message: &str) -> ExitCode {
    eprintln!("tyrosine-server: {message}\n\n{USAGE}");
    ExitCode::from(2)
}

fn failure(message: &str) -> ExitCode {
    eprintln!("tyrosine-server: {message}");
    ExitCode::FAILURE
}
