# Example projects

Three small, complete projects, each evolving a network that computes XOR. Copy one as
the starting point of your own project. The [user guide](../docs/USER_GUIDE.md) explains
everything they use.

| Project | Shows |
|---|---|
| [`rust-library`](rust-library/) | Tyrosine as a Rust library: settings from a TOML file, lineages saved in a project folder, resuming, forking, exporting the winning network, ancestry. |
| [`python-server-client`](python-server-client/) | Python talking to `tyrosine-server`, with a reusable client module (`tyrosine_client.py`) to copy into your project. |
| [`rust-server-client`](rust-server-client/) | A separate Rust program talking to `tyrosine-server`. |

All three solve XOR with seed 1 in generation 53: the library and the server give the
same results, whatever language drives them.

Each project is built on its own (they are not part of the repository's Cargo
workspace). Inside this repository they use the local copy of Tyrosine; the comments in
their `Cargo.toml` say what to write in your own project.
