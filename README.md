# Tyrosine
![Tyrosine Mascot](https://raw.githubusercontent.com/opossalite/tyrosine/master/assets/mascot.png)
Mascot by [@Nauxe](https://github.com/nauxe)

## Overview
[![CI](https://github.com/opossalite/tyrosine/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/opossalite/tyrosine/actions/workflows/ci.yml)

NEAT machine learning library for Rust and Python.

NeuroEvolution of Augmenting Topologies (NEAT) is a genetic algorithm which
evolves a population of neural networks. The population is split into
several genetically-distinct species. NEAT aims to find an optimal set of
weights in addition to an optimal neural network structure. Tyrosine is fully
deterministic, so the same seed with the same configuration and fitness evaluation will produce
the exact same results, on any operating system.

Link to original paper <a href="https://nn.cs.utexas.edu/downloads/papers/stanley.cec02.pdf" target="_blank">here</a>.

## Usage
Tyrosine can be used three ways:

- **From Rust**, as a library: `cargo add tyrosine`.
- **From Python**, as a package: `pip install tyrosine`
  ([example](https://github.com/opossalite/tyrosine/tree/master/tyrosine-python)).
- **From any other language** through `tyrosine-server`, a program that
  runs as a server on your machine: `cargo install tyrosine-server`,
  then `tyrosine-server`.

Check out the **[user guide](https://github.com/opossalite/tyrosine/blob/master/docs/USER_GUIDE.md)** to get started.
To browse, manage and share saved lineages in a window, there is
[`tyrosine-manager`](https://github.com/opossalite/tyrosine/tree/master/tyrosine-manager):
`pipx install tyrosine-manager`.

Tyrosine only handles the networks and evolution, but not fitness calculation. An example program:

```rust
use tyrosine::{GenerationSummary, Lineage, LineageConfig, Network, Project, TyrosineError};

fn main() -> Result<(), TyrosineError> {
    // A project is where your lineages are saved (created if missing). A named one is in
    // Tyrosine's default folder, which `tyrosine-server` uses too. To choose the folder
    // yourself, use its path instead: `Project::open("path/to/my-project")?`.
    let project: Project = Project::named("my-project")?;

    // What to evolve: networks with 2 inputs and 1 output, 150 of them, from seed 42.
    let config: LineageConfig = LineageConfig::new(2, 1).population_size(150).seed(42);

    // Create a new lineage. You choose its ID, which must not be taken yet
    // (`project.lineage_exists("walker")` tells); it is how you continue the lineage later.
    let mut lineage: Lineage = project.create_lineage("walker", config)?;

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
    let lineage: Lineage = project.lineage("walker")?;
    println!("lineage {id} continues at generation {}", lineage.current().number()); // 10
    Ok(())
}
```

To keep a variety of networks instead of letting one kind take over, tell Tyrosine how many
species to aim for:

```rust
let config = LineageConfig::new(2, 1)
    .population_size(150)
    .seed(42)
    .target_species(Some(10)); // adjusts itself every generation to keep about 10 species
```

**Example projects** ([`examples/`](https://github.com/opossalite/tyrosine/blob/master/examples)), each a complete program to copy:
[Rust using the library](https://github.com/opossalite/tyrosine/blob/master/examples/rust-library),
[Python using the package](https://github.com/opossalite/tyrosine/blob/master/examples/python-library),
[Python through the server](https://github.com/opossalite/tyrosine/blob/master/examples/python-server-client),
[Elixir through the server](https://github.com/opossalite/tyrosine/blob/master/examples/elixir-server-client) and
[Rust through the server](https://github.com/opossalite/tyrosine/blob/master/examples/rust-server-client).

## Settings

Every setting of `LineageConfig` (in Python, arguments of `create_lineage`). Only the number of inputs and outputs must be given:
`LineageConfig::new(num_inputs, num_outputs)`. Change any other by chaining
(`.seed(7)`), in place (`config.set_seed(7)`) or as a field (`config.seed = 7`).
Settings that can be turned off are `Some(value)` when on and `None` when off.

A lineage keeps its settings for good. To continue with others, including another population
size or more inputs and outputs, fork it:
`lineage.fork_from_with("walker-2", 50, |config| config.set_population_size(300))`.

**Lineage**

| Setting | Default | What it does |
|---|---|---|
| `num_inputs` | **required** | Inputs of every network, without the bias, which is added. |
| `num_outputs` | **required** | Outputs of every network. At least 1. |
| `population_size` | 150 | Networks in every generation. |
| `seed` | 0 | The same seed, settings and fitness values always give the same results. |

**Species**

| Setting | Default | What it does |
|---|---|---|
| `species_compatibility_threshold` | 3.0 | How different two networks must be to belong to different species. Lower: more species. |
| `target_species` | `None` | Adjust the threshold every generation to keep about this many species, for example `Some(10)`. |
| `species_weight_coefficient` | 0.4 | How much the average weight difference of shared connections adds to the difference between two networks. Each connection that only one has adds 1. |
| `species_normalize_min_connections` | `Some(20)` | When two networks are compared, the number of connections that only one has is divided by the larger network's size if that has at least this many connections. `None`: never divide. `Some(1)`: always. |

**First generation**

| Setting | Default | What it does |
|---|---|---|
| `initial_connectivity` | `Full` | `Full`: every input connects to every output. `Partial(p)`: each connection exists with chance `p`. `None`: no connections. |
| `weight_init_range` | 2.0 | New weights are between minus this and this. |

**Mutation**

| Setting | Default | What it does |
|---|---|---|
| `weight_mutation_rate` | 0.8 | Chance per network that its weights are changed. |
| `weight_perturb_rate` | 0.9 | When they are, the chance per weight that it is shifted; otherwise it is replaced. |
| `weight_perturb_range` | 3.0 | A weight shifts by at most this much. |
| `weight_limit` | `Some(5.0)` | Weights stay between minus this and this. `None`: no limit. |
| `add_node_rate` | 0.03 | Chance per network of gaining a node. |
| `add_connection_rate` | 0.05 | Chance per network of gaining a connection. |
| `connection_toggle_rate` | 0.0 | Chance per connection that it is switched off, or on again. |

**Reproduction**

| Setting | Default | What it does |
|---|---|---|
| `disable_inherit_rate` | 0.75 | Chance that a connection switched off in either parent is off in the child. |
| `mutate_only_rate` | 0.25 | Chance that a child is a mutated copy of one parent. |
| `interspecies_mating_rate` | 0.001 | Chance that the second parent comes from another species. |
| `species_stagnation_limit` | `Some(15)` | Generations without improvement before a species stops reproducing. The species with the best network always reproduces. `None`: never. |
| `population_stagnation_limit` | `None` | Generations without any improvement before only the two best species reproduce, for one generation. `None`: never. The NEAT papers use `Some(20)`. |
| `survival_rate` | 0.2 | Part of each species, best first, that may reproduce. |
| `elitism_min_species_size` | `Some(6)` | Species with at least this many members keep their best network unchanged. `None`: none do. |

**History**

| Setting | Default | What it does |
|---|---|---|
| `trim_history` | `true` | Save disk space: most generations are saved without their networks, which are computed again when you read them ([more](docs/USER_GUIDE.md#trimming-a-long-lineage)). Never changes how the lineage evolves. |

## Implementation Specifics

The original paper doesn't specify every implementation detail; here are some choices we made:
- A bias node is included in the inputs.
- Networks are feed-forward: cyclic (recurrent) connections are not created.

To compare with the original, see [this C++ version of NEAT](https://github.com/f3270/NEAT), a
tidied-up copy of the original code.

## Trivia
Tyrosine is an amino acid. The word comes from the Greek "tyros", which means
cheese.

## License
Tyrosine is licensed under the [Mozilla Public License 2.0](LICENSE). You
can use Tyrosine in any project, open or closed source, under any license. If you
distribute modified versions of Tyrosine's own files, those files must stay under the
MPL and their source must be available. The mascot is not covered by the MPL.

