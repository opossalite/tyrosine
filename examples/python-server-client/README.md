# Tyrosine from Python, through the server

Evolves a network that computes XOR from Python, with `tyrosine-server` doing the
evolution.

- [`tyrosine_client.py`](tyrosine_client.py): a small client with one method per server
  operation. Copy it into your own project. Its only dependency is `msgpack`.
- [`xor.py`](xor.py): the XOR program that uses it.

## Run it

1. Install the server (needs Rust from [rustup.rs](https://rustup.rs)):
   `cargo install tyrosine-server`
2. Install the Python dependency: `pip install msgpack` (or `pip install .` in this
   folder).
3. Either start a server and connect to it:

   ```sh
   tyrosine-server --root ~/tyrosine-data &
   python xor.py
   ```

   or let the example start a private, temporary server by itself:

   ```sh
   python xor.py --server tyrosine-server
   ```

Runs started against your own server are saved under its `--root`. Use `--in-memory` to
not save them. The [user guide](../../docs/USER_GUIDE.md) covers the server, where runs
are kept, and the protocol.
