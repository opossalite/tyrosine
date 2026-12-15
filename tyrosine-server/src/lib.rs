// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A local server that lets programs in any language use the Tyrosine NEAT library.
//!
//! The server listens on a local socket (a Unix domain socket, or a named pipe on
//! Windows), speaks length-prefixed MessagePack, and calls the `tyrosine` library. It has
//! no NEAT logic of its own. See [`protocol`] for the messages, and
//! `examples/python-server-client/` and `examples/rust-server-client/` in the repository
//! for complete clients. The user guide (`docs/USER_GUIDE.md`) describes the protocol.

#![warn(missing_docs)]

pub mod protocol;
mod server;
pub mod socket;

pub use server::Server;
