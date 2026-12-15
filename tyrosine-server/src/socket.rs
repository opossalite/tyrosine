// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Local sockets: a Unix domain socket on Unix, a named pipe on Windows.

use std::io;

use interprocess::local_socket::traits::Stream as _;
#[cfg(unix)]
use interprocess::local_socket::{GenericFilePath, ToFsName};
#[cfg(windows)]
use interprocess::local_socket::{GenericNamespaced, ToNsName};
use interprocess::local_socket::{Listener, ListenerOptions, Name, Stream};
#[cfg(any(target_os = "linux", target_os = "android"))]
use interprocess::os::unix::local_socket::ListenerOptionsExt;

/// The socket the server listens on, and clients connect to, unless told otherwise.
///
/// Unix: `tyrosine.sock` in `$XDG_RUNTIME_DIR`, or the temporary directory if that is
/// not set. Windows: the pipe `\\.\pipe\tyrosine`.
pub fn default_socket() -> String {
    #[cfg(unix)]
    {
        let dir = std::env::var_os("XDG_RUNTIME_DIR")
            .filter(|d| !d.is_empty())
            .map_or_else(std::env::temp_dir, std::path::PathBuf::from);
        dir.join("tyrosine.sock").to_string_lossy().into_owned()
    }
    #[cfg(windows)]
    {
        "tyrosine".to_owned()
    }
}

/// Turn the user-facing name into a socket name: a file path on Unix, a pipe name on
/// Windows.
fn name(socket: &str) -> io::Result<Name<'static>> {
    #[cfg(unix)]
    {
        socket.to_owned().to_fs_name::<GenericFilePath>()
    }
    #[cfg(windows)]
    {
        socket.to_owned().to_ns_name::<GenericNamespaced>()
    }
}

/// Connect to a server.
pub fn connect(socket: &str) -> io::Result<Stream> {
    Stream::connect(name(socket)?)
}

/// Start listening.
///
/// On Unix the socket file is made readable and writable by its owner only, so other
/// users on the machine cannot control the server. On Linux it is created that way; other
/// Unix systems (macOS, the BSDs) cannot set a socket's mode while creating it, so it is
/// set right after, and until then the directory's permissions are what protect it (the
/// default directories, `$XDG_RUNTIME_DIR` and macOS's per-user temporary directory, are
/// private to their owner). A socket file left behind by a server that crashed is
/// replaced; one that belongs to a running server is not.
pub fn bind(socket: &str) -> io::Result<Listener> {
    let create = |overwrite: bool| -> io::Result<Listener> {
        let options = ListenerOptions::new()
            .name(name(socket)?)
            .try_overwrite(overwrite);
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let options = options.mode(0o600);
        let listener = options.create_sync()?;
        #[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(listener)
    };
    match create(false) {
        Err(e) if cfg!(unix) && e.kind() == io::ErrorKind::AddrInUse => {
            if connect(socket).is_ok() {
                Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    format!("another server is already listening on {socket}"),
                ))
            } else {
                create(true) // nobody answers: the file is a leftover
            }
        }
        other => other,
    }
}
