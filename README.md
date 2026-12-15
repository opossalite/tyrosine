# Tyrosine
![Tyrosine Mascot](https://raw.githubusercontent.com/opossalite/tyrosine/master/assets/mascot.png)
Mascot by [@Nauxe](https://github.com/nauxe)

## Overview
NEAT machine learning library for Rust.

NeuroEvolution of Augmenting Topologies (NEAT) is a genetic algorithm which
evolves a population of neural networks. The population is split into
several genetically-distinct species. NEAT aims to find an optimal set of
weights in addition to an optimal neural network structure.

Link to original paper <a href="https://nn.cs.utexas.edu/downloads/papers/stanley.cec02.pdf" target="_blank">here</a>.

## Usage
Tyrosine can be used two ways:

- **From Rust**, as a library: `cargo add tyrosine`.
- **From any other language** (Python, …), through `tyrosine-server`, a program that
  runs on your machine and does the evolution for you: `cargo install tyrosine-server`,
  then `tyrosine-server`. It keeps projects in your system's application-data folder,
  or wherever `--root <dir>` says.

The **[user guide](https://github.com/opossalite/tyrosine/blob/master/docs/USER_GUIDE.md)** explains both from the start: installing,
the evolution loop, settings, projects and saving and resuming runs, where the files are kept and how
to manage them, and the server protocol for writing a client.

A taste of the Rust library. You activate the networks and score them; Tyrosine breeds
the next generation:

```rust
use tyrosine::{NeatConfig, Project, Run, RunConfig, TyrosineError};

fn main() -> Result<(), TyrosineError> {
    // A project is the folder where your runs are saved (created if missing).
    let project: Project = Project::open_or_create("my-project")?;

    // What this run is: the networks' shape, the population size and the seed.
    let config: RunConfig = RunConfig {
        num_inputs: 2,
        num_outputs: 1,
        population_size: 150,
        seed: 42,
        // How evolution behaves (mutation rates, species, ...): the defaults are a good start.
        neat: NeatConfig::default(),
    };

    // Create a new run in the project. Tyrosine gives it an ID ("000001" for the first
    // run); keep the ID, because it is how you resume the run later.
    let mut run: Run = project.create_run(config)?;
    let id: String = run.id().to_owned();

    let inputs: Vec<Vec<f64>> = vec![vec![1.0, 0.0]; 150]; // one row per individual
    let outputs: Vec<Vec<f64>> = run.activate(&inputs)?;
    let fitness: Vec<f64> = outputs.iter().map(|row: &Vec<f64>| row[0]).collect();
    run.evolve(&fitness)?; // saves this generation and breeds the next
    drop(run); // done for now (or the program ends, or even crashes)

    // Later, even from another program: resume the run from the same project, by its ID.
    let run: Run = project.open_run(&id)?;
    println!("run {id} continues at generation {}", run.generation()); // generation 1
    Ok(())
}
```

**Example projects** ([`examples/`](https://github.com/opossalite/tyrosine/blob/master/examples)), each a complete program to copy:
[Rust using the library](https://github.com/opossalite/tyrosine/blob/master/examples/rust-library),
[Python through the server](https://github.com/opossalite/tyrosine/blob/master/examples/python-server-client) and
[Rust through the server](https://github.com/opossalite/tyrosine/blob/master/examples/rust-server-client).

## Implementation Specifics
There are several instances where specific features are up to the implementer's choice.
Here are some choices we made:
- A bias node is included in the inputs.
- Networks are feed-forward: cyclic (recurrent) connections are not created.
- Evolution is fully deterministic: the same seed, configuration and fitness values
  always produce the same populations, on every operating system.
- Fitness values may be any finite number, including negative ones; selection between
  species is rank-based.

## Trivia
Tyrosine is an amino acid. The word comes from the Greek "tyros", which means
cheese.

## License
Tyrosine is licensed under the [Mozilla Public License 2.0](LICENSE). In short: you
can use Tyrosine in any project, open or closed source, under any license. If you
distribute modified versions of Tyrosine's own files, those files must stay under the
MPL and their source must be available.

The mascot image (`assets/mascot.png`) is artwork by [@Nauxe](https://github.com/nauxe)
and is not covered by the MPL.
