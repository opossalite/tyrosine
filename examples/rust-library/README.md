# Tyrosine as a Rust library

Evolves a network that computes XOR, using the `tyrosine` crate directly.

```sh
cargo run --release -- new               # start a lineage with the settings in tyrosine.toml
cargo run --release -- list              # list saved lineages
cargo run --release -- resume 000001     # continue a saved lineage
cargo run --release -- fork 000001 20    # a new lineage from generation 20 of 000001
```

- Settings come from [`tyrosine.toml`](tyrosine.toml). Every lineage keeps its own copy,
  so editing the file only affects new lineages.
- Lineages are saved in the project folder `xor-project/`, each in
  `lineages/<lineage id>/`. You can stop the program at any time and resume later. To use Tyrosine's default location
  instead (shared with `tyrosine-server`), use `Project::named` as the comment on
  `PROJECT` says. See the
  [user guide](../../docs/USER_GUIDE.md)
  for what is in there and how to manage it.
- When XOR is solved, the winning network is written to `winner.dot`. With
  [Graphviz](https://graphviz.org) installed, `dot -Tpng winner.dot -o winner.png`
  draws it.

To use this as the start of your own project, copy the folder and change the dependency
in `Cargo.toml` to `tyrosine = "0.10"`.
