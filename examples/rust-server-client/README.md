# Tyrosine from Rust, through the server

Evolves a network that computes XOR in a separate Rust program, with `tyrosine-server`
doing the evolution and keeping the lineages.

Most Rust programs should use the library directly (see
[`rust-library`](../rust-library/)). Use the server from Rust when lineages should
outlive your program, when several programs share one store of lineages, or when the
evaluating code runs in another process, such as a game engine.

```sh
cargo install tyrosine-server             # once (or use a build from this repository)
tyrosine-server &                         # start the server
cargo run --release                       # connect on the default socket
cargo run --release -- --socket <path>    # or on another one
```

Its lineage, `xor`, is saved in the server's project `xor-example`, which it creates the first
time. Running it again continues the same one.

The client in [`src/main.rs`](src/main.rs) uses the message types, framing and socket
naming from the `tyrosine-server` crate, so it does not define the protocol again. To
use it in your own project, depend on `tyrosine-server = "0.13"` and
`tyrosine = "0.13"`.
