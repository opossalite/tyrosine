# Tyrosine from Python, through the server

Evolves a network that computes XOR from Python, with `tyrosine-server` doing the
evolution.

- [`tyrosine_client.py`](tyrosine_client.py): a small client shaped like the Rust
  library (`Project`, `Lineage`, `LineageHistory`, `Generation`). Copy it into your own
  project. Its only dependency is `msgpack`.
- [`xor.py`](xor.py): the XOR program that uses it.

## Run it

1. Install the server (needs Rust from [rustup.rs](https://rustup.rs)):
   `cargo install tyrosine-server`
2. Install the Python dependency: `pip install msgpack` (or `pip install .` in this
   folder).
3. Either start a server and connect to it:

   ```sh
   tyrosine-server &
   python xor.py
   ```

   or let the example start a private, temporary server by itself:

   ```sh
   python xor.py --server tyrosine-server
   ```

Running it again with the same `--seed` continues its lineage. Lineages are saved in the server's project `xor-example`, created the first time: the
folder `projects/xor-example/` in the server's root (by default your system's
application-data folder; see the guide). Use `--temporary` to not keep them. The
[user guide](../../docs/USER_GUIDE.md) covers the server, where lineages are kept, and
the protocol.
