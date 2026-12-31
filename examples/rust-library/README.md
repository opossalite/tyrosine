# Tyrosine as a Rust library

Evolves a network that computes XOR, using the `tyrosine` crate directly.

```sh
cargo run --release -- new walker              # start a lineage called "walker", with the settings in src/main.rs
cargo run --release -- list                    # list saved lineages
cargo run --release -- resume walker           # continue a saved lineage
cargo run --release -- fork walker 20 walker-2 # "walker-2", from generation 20 of "walker"
```

- Settings are in `config()` in [`src/main.rs`](src/main.rs). Every lineage keeps its own
  copy, so changing them only affects new lineages.
- Lineages are saved in the project folder `xor-project/`, each in
  `lineages/<lineage id>/`. You can stop the program at any time and resume later. To use Tyrosine's default location
  instead (shared with `tyrosine-server`), use `Project::named` as the comment on
  `PROJECT` says. See the
  [user guide](../../docs/USER_GUIDE.md)
  for what is in there and how to manage it.
- When XOR is solved, it prints what the winning network answers. To see the network, open
  `xor-project/` in [`tyrosine-manager`](../../tyrosine-manager/).

To use this as the start of your own project, copy the folder and change the dependency
in `Cargo.toml` to `tyrosine = "0.13"`.
