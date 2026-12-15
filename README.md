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
**From Rust**, add the `tyrosine` crate. You activate the networks and compute their
fitness yourself; Tyrosine evolves the next generation:

```rust
use tyrosine::{NeatConfig, Persistence, Run, RunConfig};

let config = RunConfig {
    num_inputs: 2,
    num_outputs: 1,
    population_size: 150,
    seed: 42,
    neat: NeatConfig::default(),
};
// `Persistence::Directory(path)` also keeps every generation on disk, so a run can be
// resumed, forked from any generation, and inspected later with `History`.
let mut run = Run::create(config, Persistence::InMemory).unwrap();
let inputs = vec![vec![1.0, 0.0]; 150]; // one row per individual
let outputs = run.activate(&inputs).unwrap();
let fitness: Vec<f64> = outputs.iter().map(|row| row[0]).collect();
run.evolve(&fitness).unwrap();
```

**From any other language**, run `tyrosine-server --root <directory>` and talk to it over
a local socket with length-prefixed MessagePack. `tyrosine-server/examples/python_client.py`
evolves XOR from Python and documents the protocol.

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
