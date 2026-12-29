# Tyrosine
![Tyrosine Mascot](https://raw.githubusercontent.com/opossalite/tyrosine/master/assets/mascot.png)
Mascot by [@Nauxe](https://github.com/nauxe)

## Overview
[![CI](https://github.com/opossalite/tyrosine/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/opossalite/tyrosine/actions/workflows/ci.yml)

NEAT machine learning library for Rust.

NeuroEvolution of Augmenting Topologies (NEAT) is a genetic algorithm which
evolves a population of neural networks. The population is split into
several genetically-distinct species. NEAT aims to find an optimal set of
weights in addition to an optimal neural network structure. Tyrosine is fully
deterministic, so the same seed with the same configuration and fitness evaluation will produce
the exact same results, on any operating system.

Link to original paper <a href="https://nn.cs.utexas.edu/downloads/papers/stanley.cec02.pdf" target="_blank">here</a>.

## Usage
Tyrosine can be used two ways:

- **From Rust**, as a library: `cargo add tyrosine`.
- **From any other language** through `tyrosine-server`, a program that
  runs as a server on your machine: `cargo install tyrosine-server`,
  then `tyrosine-server`.

Check out the **[user guide](https://github.com/opossalite/tyrosine/blob/master/docs/USER_GUIDE.md)** to get started.
To browse, manage and share saved lineages in a window, there is
[`tyrosine-manager`](https://github.com/opossalite/tyrosine/tree/master/tyrosine-manager).

Tyrosine only handles the networks and evolution, but not fitness calculation. An example program:

```rust
use tyrosine::{GenerationSummary, Lineage, LineageConfig, Network, Project, TyrosineError};

fn main() -> Result<(), TyrosineError> {
    // A project is the folder where your lineages are saved (created if missing).
    let project: Project = Project::open("my-project")?;

    // What to evolve: networks with 2 inputs and 1 output, 150 of them, from seed 42.
    let config: LineageConfig = LineageConfig::new(2, 1).population(150).seed(42);

    // Create a new lineage. Tyrosine gives it an ID ("000001" for the first one);
    // keep the ID, because it is how you continue the lineage later.
    let mut lineage: Lineage = project.create_lineage(config)?;
    let id: String = lineage.id().clone();

    for _ in 0..10 {
        // Score every network (higher is better). Tyrosine saves the generation,
        // then breeds the next one from the best networks.
        let summary: GenerationSummary = lineage.evolve_with(|network: &Network| {
            let outputs: Vec<f64> = network.activate(&[1.0, 0.0]);
            outputs[0] // here: the closer the output is to 1, the better
        })?;
        println!("generation {}: best {:.3}", summary.generation, summary.best_fitness);
    }
    drop(lineage); // done for now (or the program ends, or even crashes)

    // Later, even from another program: continue it from the same project, by its ID.
    let lineage: Lineage = project.lineage(&id)?;
    println!("lineage {id} continues at generation {}", lineage.current().number()); // 10
    Ok(())
}
```

To keep a variety of networks instead of letting one kind take over, tell Tyrosine how many
species to aim for (`use tyrosine::NeatConfig;`):

```rust
let config = LineageConfig::new(2, 1).population(150).seed(42).neat(NeatConfig {
    target_species: Some(10), // adjusts itself every generation to keep about 10 species
    ..NeatConfig::default()
});
```

**Example projects** ([`examples/`](https://github.com/opossalite/tyrosine/blob/master/examples)), each a complete program to copy:
[Rust using the library](https://github.com/opossalite/tyrosine/blob/master/examples/rust-library),
[Python through the server](https://github.com/opossalite/tyrosine/blob/master/examples/python-server-client),
[Elixir through the server](https://github.com/opossalite/tyrosine/blob/master/examples/elixir-server-client) and
[Rust through the server](https://github.com/opossalite/tyrosine/blob/master/examples/rust-server-client).

## Implementation Specifics

The original paper doesn't specify every implementation detail; here are some choices we made:
- A bias node is included in the inputs.
- Networks are feed-forward: cyclic (recurrent) connections are not created.

## Trivia
Tyrosine is an amino acid. The word comes from the Greek "tyros", which means
cheese.

## License
Tyrosine is licensed under the [Mozilla Public License 2.0](LICENSE). You
can use Tyrosine in any project, open or closed source, under any license. If you
distribute modified versions of Tyrosine's own files, those files must stay under the
MPL and their source must be available. The mascot is not covered by the MPL.

