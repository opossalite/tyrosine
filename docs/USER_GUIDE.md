# Tyrosine user guide

Tyrosine evolves neural networks with NEAT (NeuroEvolution of Augmenting Topologies).
You give it a task by scoring networks; it breeds better networks, growing their
structure as needed.

There are three ways to use it:

| | Use it when |
|---|---|
| **The Rust library** (`tyrosine`) | your program is written in Rust. |
| **The Python package** (`tyrosine`) | your program is written in Python. It is the Rust library, made usable from Python. |
| **The server** (`tyrosine-server`) | your program is in Elixir or any other language, or several programs should share one store of lineages. The server runs on the same machine and does the evolution; your program talks to it over a local socket. |

All give the same results: the same seed, settings and fitness values produce the same
networks, on every operating system.

Complete, runnable example projects are in [`examples/`](../examples/):
[`rust-library`](../examples/rust-library/),
[`python-library`](../examples/python-library/),
[`python-server-client`](../examples/python-server-client/),
[`elixir-server-client`](../examples/elixir-server-client/) and
[`rust-server-client`](../examples/rust-server-client/).

Contents:

1. [How evolution works in Tyrosine](#1-how-evolution-works-in-tyrosine)
2. [Using the Rust library](#2-using-the-rust-library)
3. [Using the Python package](#3-using-the-python-package)
4. [Using the server](#4-using-the-server)
5. [Where your lineages are saved, and managing them](#5-where-your-lineages-are-saved-and-managing-them)
6. [The server protocol, for writing a client](#6-the-server-protocol-for-writing-a-client)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. How evolution works in Tyrosine

A **lineage** is one evolving population and its whole history: every generation it
has been through. Lineages are kept in **projects**: a project is a folder that holds any
number of lineages, for example every attempt at one task. Each round of a lineage is a
**generation**, and every generation follows the same loop:

1. **Activate**: feed inputs to the networks and read their outputs. You decide what the
   inputs are: a dataset, a game state, a simulation step.
2. **Score**: compute one **fitness** value per network. Higher is better. Any finite
   number works, including negatives; only the order matters.
3. **Evolve**: hand the fitness values to Tyrosine. It saves the generation with its
   fitness (it is now **evaluated**), then breeds the next one from the best networks:
   the new **current generation**.

Repeat until a network is good enough. Tyrosine never runs your task itself: it only
activates networks when you ask, and evolves when you hand it fitness values.

Some terms:

- **Generation numbers**: the first generation is 0. A lineage that has evaluated `n`
  generations (`0..n`) has generation `n` as its current one.
- **Position**: an individual's index in its generation, `0..population_size`. Inputs,
  outputs and fitness values are always in position order. Positions are only valid
  for one generation.
- **Individual ID**: a number that names an individual for good, within its lineage. A
  network that survives unchanged into the next generation (an elite) keeps its ID.
- **Species**: groups of similar networks. NEAT protects new structures by letting
  networks compete mostly within their species.
- **Seed**: the starting point of the random choices. The same seed, settings and
  fitness values always give the same lineage.
- **Inputs and outputs**: every network has `num_inputs` inputs plus one extra *bias*
  input that is always 1 (Tyrosine adds it; don't include it yourself), and
  `num_outputs` outputs. Every hidden and output node applies `tanh` to the weighted sum
  of its inputs, so outputs are between -1 and 1; multiply them if you need a larger
  range. An output that nothing connects to is 0.

Networks are feed-forward: they have no memory between activations. If a task needs
memory (for example, it hides velocities and the network must infer them), give the
network the information as inputs.

---

## 2. Using the Rust library

### 2.1 Install

You need Rust 1.89 or newer ([rustup.rs](https://rustup.rs)). In your project:

```sh
cargo add tyrosine
```

or in `Cargo.toml`:

```toml
[dependencies]
tyrosine = "0.13"
```

### 2.2 A first lineage

```rust
use tyrosine::{GenerationSummary, Lineage, LineageConfig, Network, Project, TyrosineError};

const XOR: [([f64; 2], f64); 4] =
    [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)];

fn main() -> Result<(), TyrosineError> {
    // The project: the folder where lineages are saved (created if missing). See 2.4.
    let project: Project = Project::open("my-project")?;

    // What to evolve: networks with 2 inputs and 1 output, 150 of them, from seed 1.
    // Everything else keeps its default (see 2.3).
    let config: LineageConfig = LineageConfig::new(2, 1).population_size(150).seed(1);

    // A new lineage in the project, called "xor" (see 2.4 to continue it). Every generation is saved as soon as it is evolved.
    let mut lineage: Lineage = project.create_lineage("xor", config)?;

    for _ in 0..300 {
        // Score every network: how close it gets to XOR on the four cases (higher is
        // better). Tyrosine saves the generation, then breeds the next one.
        let summary: GenerationSummary = lineage.evolve_with(|network: &Network| {
            let error: f64 = XOR
                .iter()
                .map(|(inputs, target)| (network.activate(inputs)[0] - target).abs())
                .sum();
            4.0 - error
        })?;
        println!("generation {}: best {:.3}", summary.generation, summary.best_fitness);

        if summary.best_fitness > 3.9 {
            // summary.best is a copy of the best network, ready to use.
            println!("0 xor 1 = {:.3}", summary.best.activate(&[0.0, 1.0])[0]);
            break;
        }
    }
    Ok(())
}
```

`evolve_with` calls your function once per network, in order, then evolves with the
values it returned. It returns the `GenerationSummary` of the generation it scored:

| Field | Meaning |
|---|---|
| `generation` | The generation's number. |
| `best_fitness`, `mean_fitness` | The highest and the mean fitness. |
| `num_species` | The number of species. |
| `best_species` | The species doing best overall: the one fitness sharing rewards most (its `share`, see 2.5). On a tie, the oldest. |
| `best_id`, `best_position` | The individual with the highest fitness (on a tie, the lowest position). |
| `best` | A copy of its network. |

The results are exactly the same as scoring the networks yourself (below).

**Scoring on all cores.** If scoring takes a while (a simulation, many test cases), call
`evolve_with_parallel` instead. It calls your function on
all cores at once, in no particular order, so the function can't change variables outside
itself. The results are the same as with `evolve_with`, as long as the fitness depends only
on the network. For quick scoring of small populations, `evolve_with` is faster.

A `Network` is a standalone value: `network.activate(&inputs)` gives its outputs.
To see what a network looks like, open its lineage in
[`tyrosine-manager`](../tyrosine-manager/README.md). `activate` panics if `inputs` has the wrong
length, like indexing past the end of a slice; `network.try_activate(&inputs)` returns
an error instead. `network.activate_into(&inputs, &mut outputs)` writes into a buffer
you keep, so a loop over many activations allocates nothing.

**Scoring the networks yourself.** When networks can't be scored one at a time (they
play against each other, or a simulation steps them all together), activate them
yourself and hand Tyrosine the fitness values:

- `lineage.current()` is the current generation. Index it for a network
  (`&lineage.current()[position]`, which panics past the end like a slice;
  `.network(position)` returns an `Option`), or iterate it for every network in
  position order.
- `lineage.activate_all(&inputs)`: every network at once, one row of inputs per
  network, in position order. This runs on all cores.
- `lineage.activate_all_flat(&inputs, &mut outputs)`: the same with flat, preallocated
  buffers (`population_size × num_inputs` in, `population_size × num_outputs` out). The
  fastest.
- `lineage.evolve(&fitness)?`: one fitness value per network, in position order. It
  saves the generation, breeds the next, and returns the `GenerationSummary`.

```rust
let inputs: Vec<Vec<f64>> = vec![vec![1.0, 0.0]; 150];   // one row per network
let outputs: Vec<Vec<f64>> = lineage.activate_all(&inputs)?;
let fitness: Vec<f64> = outputs.iter().map(|row| row[0]).collect();
lineage.evolve(&fitness)?;

// Or network by network:
let fitness: Vec<f64> = lineage.current().into_iter()
    .map(|network| network.activate(&[1.0, 0.0])[0])
    .collect();
```

A network borrowed from `current()` can't outlive the next `evolve`; `.clone()` it to
keep it, or to send it to another thread.

### 2.3 Settings

A lineage is described by a `LineageConfig`:

- **What the lineage is:** `num_inputs` and `num_outputs` (the shape of every network, given
  by your task), `population_size` and `seed`.
- **How evolution behaves:** the algorithm's tuning, such as mutation rates, how species
  form and how stagnant species are culled. The defaults follow the NEAT papers and are a
  good start.

A lineage stores its `LineageConfig` and keeps it for good: reopening it always uses the
original. To continue with other settings, make a fork that changes them
([section 2.4](#24-projects-saving-continuing-and-forking-lineages)). Only `trim_history` can be
turned on later, with `tyrosine-manager`.

Only `num_inputs` and `num_outputs` must be given. `LineageConfig::new(num_inputs,
num_outputs)` starts from the defaults for the rest, with a population of 150 and seed 0.
Chain what you want to change:

```rust
let config = LineageConfig::new(2, 1)
    .population_size(300)
    .seed(7)
    .add_node_rate(0.05)
    .target_species(Some(10));
```

Every setting also has a `set_` method that changes it in place, and is a public field:

```rust
let mut config = LineageConfig::new(2, 1);
config.set_population_size(300);
config.set_add_node_rate(0.05);
config.target_species = Some(10);
config.species_stagnation_limit = None;
```

Settings that can be turned off are `Some(value)` when on and `None` when off.

All settings and their defaults are listed in the
[README](../README.md#settings) and documented on
[`LineageConfig`](https://docs.rs/tyrosine/latest/tyrosine/struct.LineageConfig.html). The
ones you are most likely to touch:

| Setting | Default | What it does |
|---|---|---|
| `species_compatibility_threshold` | 3.0 | How different two networks must be to belong to different species. Lower: more species. |
| `target_species` | none | Set it (say, `Some(10)`) to adjust the threshold automatically each generation to keep about that many species. |
| `add_node_rate` | 0.03 | Chance per offspring of gaining a node. |
| `add_connection_rate` | 0.05 | Chance per offspring of gaining a connection. |
| `connection_toggle_rate` | 0 (off) | Chance per connection that it is switched off, or on again. To use it, start with 0.01. |
| `weight_mutation_rate` | 0.8 | Chance per offspring that its weights are changed. |
| `species_stagnation_limit` | `Some(15)` | Generations without improvement before a species stops reproducing (`None`: never). The species with the best fitness of the generation always reproduces. |
| `population_stagnation_limit` | `None` | Generations without improvement in the whole population before only its two best species reproduce (`None`: never). |
| `trim_history` | `true` | Save disk space in a long lineage ([below](#trimming-a-long-lineage)). |

#### Keeping a number of species

Species protect new ideas while they mature, so it helps to have several. How many you get
depends on `species_compatibility_threshold`, and the right value differs from problem to problem.
Instead of searching for it, set how many species you want:

```rust
use tyrosine::LineageConfig;

// Aim for about 10 species.
let config = LineageConfig::new(2, 1).target_species(Some(10));
```

After every generation Tyrosine then moves the threshold a little: up if there are more than
10 species (networks must differ more to be split), down if there are fewer. It is a target,
not a limit. This is the number of species while evolving XOR with 150 networks and seed 1:

| Generation | 5 | 10 | 20 | 30 | 50 | 75 | 100 | 150 | 199 |
|---|---|---|---|---|---|---|---|---|---|
| Without a target | 8 | 11 | 18 | 4 | 3 | 4 | 1 | 1 | 1 |
| `target_species: Some(10)` | 20 | 17 | 10 | 8 | 9 | 11 | 3 | 15 | 13 |

Without it, one species took over. With it, the number swings but variety comes back. A good
start is about 10 species, or one for every 10 to 20 networks. The authors of NEAT used 10
species with 256 networks in
[a later paper](https://www.cs.cmu.edu/afs/cs/project/jair/pub/volume21/stanley04a-html/node9.html). `species_compatibility_threshold` is then only the
starting value; it moves by 0.3 each generation and never goes below 0.3. In Python,
it is `create_lineage("walker", 2, 1, target_species=10)`.

#### Switching connections off and on

`connection_toggle_rate` lets evolution try a network without one of its connections, which can
later be switched on again. It is off by default. To use it, start with 0.01:

```rust
// Each connection has a 1% chance to be switched.
let config = LineageConfig::new(2, 1).connection_toggle_rate(0.01);
```

Whether it helps depends on the task. With 0.01, balancing two poles took 25 generations
instead of 32 (the average of 150 seeds), but networks for a 6-input logic puzzle scored
slightly lower (0.749 instead of 0.760). 0.05 was never better than 0.01.

#### Trimming a long lineage

Keeping every network of every generation adds up: 150 networks with 42 inputs and 7 outputs take
about 0.8 MB per generation. So by default, most generations are saved without their networks. To
keep them all:

```rust
let config = LineageConfig::new(42, 7).trim_history(false);
```

- **Kept in full:** generations 0 to 9, every 10th until 100, every 100th until 1000, then every
  1000th, and always the last 10.
- **Kept of the others:** fitness, summary, species, and who descends from whom. That is about
  4 KB for 150 networks.

| Generations | Everything kept | Trimmed |
|---|---|---|
| 1000 | 722 MB | 31 MB |
| 3000 | 2.3 GB | 42 MB |

Nothing is lost for good, and evolution is exactly the same. When you read a trimmed generation,
Tyrosine computes its networks again by evolving from the last full generation before it. What to
know:

- Reading one can take a while: in the lineage above, about 4 ms for each generation since the
  last full one. So the worst case, just before the next full one, is about 4 seconds. To read many, go from old to new: each one then continues from the one before. Fitness values
  alone also need `generation(n)`, but ancestry and descendants are as fast as ever.
- It needs a version of Tyrosine that evolves in the same way. If one ever evolves differently,
  or a file is damaged, reading such a generation gives the error `Corrupt`, never wrong
  networks. The full generations always stay readable.
- Tyrosine 0.13.1 and older can't read trimmed generations.
- Each `evolve` also trims one old generation. For the networks above, that takes about 12 ms.

Lineages made before 0.13.2 are trimmed too once you continue them, but only the generations that
stop being one of the last 10 from then on. To trim everything they already have, or a lineage
that has the setting off, use **Trim…** in `tyrosine-manager`, or fork it with
`fork_from_with("walker-2", last, |config| config.set_trim_history(true))`, which trims the copies.
The setting applies to a whole lineage, and forks take it over unless you change it. In Python, it
is `create_lineage("walker", 42, 7, trim_history=False)`.

A lineage stores its own copy of its settings, so changing your program or Tyrosine's
defaults never affects an existing lineage.

### 2.4 Projects: saving, continuing and forking lineages

A **project** is a folder of lineages. You choose where it is, in one of three ways:

| Call | Where |
|---|---|
| `Project::open("experiments/xor")?` | Any folder you name. Relative paths are relative to where your program runs. Created if missing. |
| `Project::named("xor")?` | The folder `projects/xor` inside Tyrosine's default location (the table in [section 4.2](#42-start-it)), created if missing. This is where `tyrosine-server` keeps its projects, so a project made this way can also be used through the server, and the other way round. Names are 1 to 64 letters, digits, `-` or `_`. |
| `Project::temporary()?` | A new folder in the system's temporary folder, deleted when the `Project` and every lineage opened from it are gone. For tests and experiments you don't want to keep. If your program is killed first, the folder is deleted by the next program that makes a temporary project (once it is a minute old). |

A folder that already holds other files can become a project: Tyrosine only adds its own
`lineages/` folder.

Inside a project:

- **New lineage**: `project.create_lineage("walker", config)?`. You choose the ID: 1 to 64
  letters, digits, `-` or `_`. It is how you continue the lineage. If the project already has
  a lineage with that ID, this is the error `LineageExists`, so it never replaces one.
- **Stop at any time.** Every generation is saved as soon as you call `evolve`. Even if
  your program crashes or is killed, the lineage is intact. At most the scores of the
  generation you were evaluating are lost; the generation itself is recomputed,
  identically.
- **Continue**: `project.lineage("walker")?` opens it where it stopped, from this
  program or any other. It must exist (`LineageNotFound` otherwise), and it keeps the settings
  it was created with. A program that continues its lineage whenever there is one:

  ```rust
  let mut lineage = if project.lineage_exists("walker") {
      project.lineage("walker")?
  } else {
      project.create_lineage("walker", LineageConfig::new(2, 1).seed(42))?
  };
  ```

  `lineage_exists` is also `true` for a lineage that is damaged; opening it says what is wrong.
- **Fork**: `lineage.fork_from("walker-2", 30)?` starts a new lineage, called `walker-2`,
  whose history is a copy of
  generations 0 to 30; it continues from generation 31, for example to try a different
  fitness function from that point. The original is not changed. Submitting the same
  fitness values as the original reproduces it exactly. The fork is opened and
  returned; `fork.forked_from()` says where it came from.
- **Fork with other settings**: `fork_from_with` also changes settings, from there on:

  ```rust
  let fork = lineage.fork_from_with("walker-3", 30, |config| {
      config.set_species_stagnation_limit(None);
      config.set_add_node_rate(0.1);
  })?;
  ```

  Generation 31 is the first one made with them.

  - `population_size` can go up or down.
  - `num_inputs` and `num_outputs` can go up, not down. The new ones come after the existing
    ones, so input 1 must still mean the same. They start unconnected: every network ignores
    its new inputs, and its new outputs are 0, until evolution connects them.
  - `seed` and `initial_connectivity` can't change: they only affect generation 0.

  Generations 0 to 30 keep their size and their networks. If you change
  `species_compatibility_threshold`, a threshold that `target_species` has moved starts again
  from your value. `config_at(n)` gives the settings used for the offspring of generation
  `n`, and `summary()` lists the earlier ones in `earlier_configs`.
- **Comments**: say what each lineage is in `lineage_comments.txt`, in the project folder.
  Write it by hand or in `tyrosine-manager`; Tyrosine itself never reads or changes it:

  ```text
  walker: fast walker
      Learned to walk on flat ground.
  walker-2: jumper
  ```

  The first line is the lineage's ID and name; the indented lines are notes. IDs can be used
  again, so remove a lineage's comment if your own program deletes it (the manager does).
- **Delete**: `project.delete_lineage("walker")?` deletes it for good, unless it is open.
- A lineage can be open in only one place at a time. Opening it twice (in one program
  or two) gives the error `LineageBusy`. Reading it does not open it (below).

#### Starting from evolved networks

[`tyrosine-manager`](../tyrosine-manager/README.md) can start a new lineage from individuals
that you choose, of any lineages, also in different projects, and let them compete. Open it
like any other lineage, and evolve it: `project.lineage("000005")?`.

- Generation 0 is the individuals you picked, unchanged, with the IDs 0, 1, ..., and mutated
  copies of them to fill the population. Each pick starts its own species. Nobody is scored
  yet: your program scores them all in the same way, whatever their fitness was before.
- The new lineage has at least as many inputs and outputs as the largest pick. Input 1 must
  mean the same thing to every pick, and so on. A smaller pick uses the first inputs and
  outputs; the others are not connected to it until evolution connects them.
- `summary()?.founders` says where the picks came from. The lineages they came from are
  not changed, and can be deleted.

The manager can also turn an individual, or a whole generation, into one file that someone
else starts a lineage from.

### 2.5 Looking at lineages

A `Lineage` (open, to evolve) and a `LineageHistory` (read-only) have the same methods
for looking at the past. Get a `LineageHistory` with `project.inspect_lineage(id)?`: it
never locks or writes anything, so it works while another program is evolving the
lineage, and it sees each new generation as soon as it is saved.

```rust
for summary in project.lineages()? {                      // every lineage in the project
    println!("{}: {} generations, best {:?}",
             summary.id, summary.num_evaluated, summary.best_fitness);
}

let history = project.inspect_lineage("xor")?;
let n: u64 = history.num_evaluated()?;              // generations 0..n are evaluated
let generation = history.generation(10)?;           // everything about generation 10
println!("best fitness {}", generation.summary().unwrap().best_fitness);
let best = generation.best().unwrap();              // the individual with the best fitness
println!("{} in species {}, fitness {:?}", best.id(), best.species(), best.fitness());
let top5 = generation.champions(5).unwrap();        // the 5 fittest, best first
let all = generation.ranked().unwrap();             // everyone, best first
let genome = best.genome();                         // its nodes and connections
let fork = history.fork_from("xor-2", 10)?;         // a history can be forked too
```

What there is to look at:

- **Lineage**: `id()`, `config()`, `num_inputs()`, `num_outputs()`,
  `population_size()`, `forked_from()`, `num_evaluated()` (a `Result` on a history, which
  reads it from disk), and `summary()` (what
  `project.lineages()` lists: also `best_fitness` and `best_species` of the newest
  evaluated generation).
- **Generation** (`lineage.current()`, `generation(n)` for an evaluated one, or `latest()` for
  the newest evaluated one, `None` before the first):
  `number()`, `len()`, `networks()`, `individuals()` and `individual(position)`,
  `species()` and `species_by_id(id)`, and for an evaluated generation `summary()`,
  `best()`, `ranked()` (every individual, highest fitness first; ties by position) and
  `champions(count)` (the first `count` of `ranked()`). `info()` gives all of it as plain data (without networks).
- **Individual**: `id()`, `position()`, `parents()` (`Parents::None` in generation 0,
  `One(id)` or `Two(a, b)`), `species()`, `fitness()` (`None` in the current
  generation), `network()`, and `genome()`: its nodes and connections, made on request.
- **Species**: `id`, `members` (positions), `created_generation`, `best_fitness` (ever)
  and `last_improved_generation`; for an evaluated generation also `mean_fitness`,
  `share` (its mean rank score: what fitness sharing uses to split the next
  generation, before the penalty for stagnant species) and `offspring` (how many
  individuals of the next generation it was given).

**Ancestry.** `lineage.ancestry(id)?` follows an evaluated individual's parents back to
generation 0. Every ancestor appears once, with its parents and the generations it was
alive in (an elite lives in several):

```rust
let ancestry = history.ancestry(best.id())?;
println!("{} ancestors", ancestry.ancestors.len());
for (generation, ids) in ancestry.by_generation() {     // newest first
    println!("generation {generation}: {ids:?}");
}
let mut walker = ancestry.root();                       // the individual itself
while let Some(parent) = walker.parents().next() {      // follow the first parent
    walker = parent;
}
```

`ancestry_within(id, generations_back)` only goes back that many generations, reading
only those generations' files: much faster in a long lineage. `descendants(id)` lists
every evaluated individual that descends from `id`, in order of first appearance.

`Project::list_in_root(root)` lists the named projects in a root folder, for example
`Project::list_in_root(Project::default_root().unwrap())` for the default location.

### 2.6 Errors

Every fallible call returns `Result<_, TyrosineError>`. Mistakes in your input (wrong
number of inputs or fitness values, a NaN fitness, a bad setting) are errors, never
panics, and leave the lineage unchanged. (Indexing a generation past its end and
`Network::activate` with the wrong number of inputs panic, like a slice; their `try_`
and `Option` forms don't.) `error.code()` gives a stable name such as
`"fitness_length"`, handy for logs.

---

## 3. Using the Python package

### 3.1 Install

You need Python 3.11 or newer, and nothing else:

```sh
pip install tyrosine
```

### 3.2 A first lineage

```python
import tyrosine

CASES = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]   # XOR

def score(network):    # higher is better
    return 4 - sum(abs(network.activate(inputs)[0] - target) for inputs, target in CASES)

project = tyrosine.Project.named("my-project")   # or Project.open("path/to/folder")
with project.create_lineage("xor", num_inputs=2, num_outputs=1, seed=1) as lineage:
    for _ in range(300):
        summary = lineage.evolve_with(score)     # scores every network, saves, breeds
        print(summary.generation, summary.best_fitness)
        if summary.best_fitness > 3.9:
            break

print(summary.best.activate([1, 0]))             # the best network, ready to use

# Later, from any program: continue it by its ID.
with project.lineage("xor") as lineage:
    print(lineage.current().number)
```

Every generation is saved as it is evolved. A lineage is open in one place at a time: the
`with` block closes it, and so does `lineage.close()`. Reading never needs that:
`project.inspect_lineage(id)` works while the lineage is evolved elsewhere.

You choose the ID of a new lineage. Creating one that exists fails with the code
`lineage_exists`, and opening one that does not with `lineage_not_found`;
`project.lineage_exists("xor")` tells which to do.

### 3.3 Settings

Give any setting of [section 2.3](#23-settings) by name to `create_lineage`. Where Rust has
`Some(10)` and `None`, Python has `10` and `None`:

```python
lineage = project.create_lineage("walker", 2, 1, population_size=300, target_species=10,
                                 species_stagnation_limit=None)
```

`initial_connectivity` is `"Full"`, `"None"` or `{"Partial": 0.5}`. `lineage.config` has all
settings as a dict, and `tyrosine.default_config()` the defaults. To continue a lineage with
other settings, fork it: `lineage.fork_from("walker-2", 50, population_size=300)`.

### 3.4 Scoring faster

Python runs `score` for one network at a time. If it is slow, there are two ways to use all
your cores:

- **Several processes**: networks can be sent to other processes. Define `score` at the top
  of your file:

  ```python
  from multiprocessing import Pool

  if __name__ == "__main__":
      with Pool() as pool:
          for _ in range(300):
              fitness = pool.map(score, lineage.current())
              summary = lineage.evolve(fitness)
  ```

- **All networks at once**: `lineage.activate_all(rows)` gives row `i` to the network at
  position `i`, and returns all outputs. Good for a simulation that moves every network
  forward together. Then call `lineage.evolve(fitness)`.

Rows and fitness can be lists or NumPy arrays; outputs are lists.

### 3.5 Looking at lineages

```python
history = project.inspect_lineage("xor")
generation = history.generation(10)              # an evaluated one; history.latest() is the newest
best = generation.best()
print(best.id, best.fitness, best.species, best.parents)
print(best.network.activate([1, 0]))
print(best.genome().connections)                 # source, target, weight, enabled...

for individual in generation.champions(5):       # the five best
    print(individual.id, individual.fitness)
print(len(history.ancestry(best.id).ancestors), history.descendants(best.id))
```

`generation[i]` is the network at position `i`, and looping over a generation gives every
network. `generation.individuals` and `generation.species` have the details.
`project.lineages()` lists the lineages, and `project.delete_lineage(id)` deletes one.

### 3.6 Errors

Failures raise `tyrosine.TyrosineError`, whose `code` names the problem, such as
`"lineage_busy"` or `"fitness_length"` (see [section 6.5](#65-errors)). The lineage is then
unchanged. Using a closed lineage is a `ValueError`.

---

## 4. Using the server

### 4.1 Install

You need Rust 1.89 or newer to build the server: install it from
[rustup.rs](https://rustup.rs). Then:

```sh
cargo install tyrosine-server
```

This builds the `tyrosine-server` program and puts it in `~/.cargo/bin` (on Windows,
`%USERPROFILE%\.cargo\bin`), which rustup adds to your `PATH`. To install the newest
development version instead:

```sh
cargo install --git https://github.com/opossalite/tyrosine tyrosine-server
```

Check that it works with `tyrosine-server --version`. To update later, run the same
install command again; to remove it, `cargo uninstall tyrosine-server`.

### 4.2 Start it

```sh
tyrosine-server
```

It prints where it keeps projects and where it listens, then waits for programs to
connect:

```text
tyrosine-server 0.13.2 serving /home/you/.local/share/tyrosine on /run/user/1000/tyrosine.sock
```

Clients work in **projects**, named folders of lineages (see [section 2.4](#24-projects-saving-continuing-and-forking-lineages)).
The server keeps each project in `projects/<name>/` inside its root folder. By default,
the root is Tyrosine's default location, your system's folder for application data:

| System | Default root |
|---|---|
| Linux | `~/.local/share/tyrosine` (or `$XDG_DATA_HOME/tyrosine` if that is set) |
| macOS | `~/Library/Application Support/tyrosine` |
| Windows | `%LOCALAPPDATA%\tyrosine`, usually `C:\Users\<you>\AppData\Local\tyrosine` |

To keep them somewhere else, for example on a bigger disk, pass `--root`:
`tyrosine-server --root ~/experiments/tyrosine`. Use the same folder every time to see
the same projects. Rust programs that use the library with `Project::named` see
the same projects as a server started without `--root`.

| Option | Meaning |
|---|---|
| `--root <dir>` | Where projects are saved, each in `projects/<name>/` (created if missing). Default: the folder in the table above. See [section 5](#5-where-your-lineages-are-saved-and-managing-them). |
| `--socket <name>` | Where to listen. Default: `$XDG_RUNTIME_DIR/tyrosine.sock` on Linux, `tyrosine.sock` in the temporary directory on macOS, and the named pipe `\\.\pipe\tyrosine` on Windows (give just the name, e.g. `--socket tyrosine2`). Clients use the same default, so you only need this to run several servers. |
| `-h`, `--help` / `-V`, `--version` | Help and version. |

Stop it with Ctrl-C (or by ending the process). That is safe at any moment: every
evaluated generation is already saved, and a client that was connected can reopen its
lineage from a new server. If the server ends abnormally, it may leave its socket file
behind; the next server replaces it automatically. Temporary lineages of sessions that
were still connected stay in the system's temporary folder (named `tyrosine-temp-...`)
until the next program that makes a temporary project, such as the next server, deletes
them.

Only the user who started the server can connect to it (on Linux and macOS the socket
file is private to its owner). It accepts no network connections: clients must be on
the same machine.

**Keeping it running (Linux, optional).** To start it with your session, save this as
`~/.config/systemd/user/tyrosine.service`:

```ini
[Unit]
Description=Tyrosine NEAT server

[Service]
ExecStart=%h/.cargo/bin/tyrosine-server
Restart=on-failure

[Install]
WantedBy=default.target
```

and run `systemctl --user enable --now tyrosine`. `journalctl --user -u tyrosine` shows
its output.

### 4.3 Connect from Python

Most Python programs are better off with the [Python package](#3-using-the-python-package),
which needs no server. Use the server when several programs share it.

Copy [`tyrosine_client.py`](../examples/python-server-client/tyrosine_client.py) into
your project and install its only dependency:

```sh
pip install msgpack
```

The client is shaped like the Rust library:

```python
from tyrosine_client import Client

with Client() as tyrosine:                    # connects on the default socket
    project = tyrosine.project("my-project")  # created with its first lineage
    # Any other setting is optional, by name: population_size=300, add_node_rate=0.05...
    lineage = project.create_lineage("xor", 2, 1, seed=1)
    cases = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]   # XOR

    def score(outputs):         # one network: outputs[k] is its answer to cases[k]
        return 4 - sum(abs(out[0] - target) for out, (_, target) in zip(outputs, cases))

    for _ in range(300):
        summary = lineage.evolve_with([inputs for inputs, _ in cases], score)
        print(summary["generation"], summary["best_fitness"])
        if summary["best_fitness"] > 3.9:
            break

# Later, from any program: continue it, or just read it.
with Client() as tyrosine:
    project = tyrosine.project("my-project")
    history = project.inspect_lineage("xor")   # read-only; works while it evolves
    best = history.generation(10).best()
    print(best.id, best.fitness, best.genome()["connections"])
    lineage = project.lineage("xor")           # open it to evolve further
```

`evolve_with(inputs, score)` tries every network on each row of `inputs` (one server
call per row, so it stays fast), calls `score` once per network with its outputs, and
evolves. It returns the generation's summary as a dict (`generation`, `best_fitness`,
`mean_fitness`, `num_species`, `best_species`, `best_id`, `best_position`) plus
`best_outputs`, the best network's outputs for `inputs`. When every network needs
different inputs, use `activate_all(rows)` (one row per network) or
`activate(position, row)` (one network), then `evolve(fitness)`.

What the client offers:

- `Client`: `projects()`, `project(name)`, `temporary_lineage(id, ...)` (deleted when the
  connection closes), `default_config()`.
- `Project`: `lineages()`, `lineage_exists(id)`, `create_lineage(id, ...)`, `lineage(id)` (open it),
  `inspect_lineage(id)` (read only), `delete_lineage(id)`.
- `Lineage` (open) and `LineageHistory` (read only) both have `info()`,
  `num_evaluated()`, `generation(n)`, `latest()`, `ancestry(id, generations_back=None)`,
  `descendants(id)` and `fork_from(new_id, n, **changes)` (which opens the fork; name settings to
  change them: `fork_from("b", 30, species_stagnation_limit=None)`). A `Lineage` also has
  `current()`, `activate`, `activate_all`, `evolve`, `evolve_with` and `close()`.
- `Generation`: `number`, `summary`, `individuals`, `species`, `best()`, `ranked()`,
  `champions(count)` (as in Rust; `None` for the current generation), and `g[i]`,
  the `Individual` at position `i`, with `id`, `position`, `parents`, `species`,
  `fitness` and `genome()`. Networks stay on the server.

A session has one open lineage, so opening another one (or forking) makes the previous
`Lineage` object unusable; it raises an error if you try. Failures raise `ServerError`,
whose `code` names the problem (see [section 6.5](#65-errors)).

The complete example, [`examples/python-server-client`](../examples/python-server-client/),
evolves XOR. `python xor.py --server tyrosine-server` even starts a private server for
you, so it runs with no setup.

### 4.4 Connect from Rust

A Rust program can use the server too, for example when lineages should outlive the
program, or several programs share one store of lineages. Depend on `tyrosine-server`
(for the message types, framing and socket name) and `tyrosine` (for the types inside
the messages). See [`examples/rust-server-client`](../examples/rust-server-client/) for
a complete client.

### 4.5 Connect from Elixir

Copy [`tyrosine_client.ex`](../examples/elixir-server-client/lib/tyrosine_client.ex)
into your project's `lib/` and add its only dependency, `{:msgpax, "~> 2.4"}`, to
`mix.exs`. It needs Elixir 1.14 or newer, on Linux or macOS (Erlang cannot connect to
the named pipe the server uses on Windows).

```elixir
client = TyrosineClient.connect()             # connects on the default socket
# Any other setting is optional, by name: population_size: 300, add_node_rate: 0.05...
lineage = TyrosineClient.create_lineage(client, "my-project", "xor", 2, 1, seed: 1)

inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]     # XOR
targets = [0, 1, 1, 0]

score = fn outputs ->                         # one network's outputs, one list per input
  4 - Enum.sum(Enum.zip_with(outputs, targets, fn [out], target -> abs(out - target) end))
end

for _ <- 1..100 do
  summary = TyrosineClient.evolve_with(lineage, inputs, score)
  IO.puts("#{summary["generation"]} #{summary["best_fitness"]}")
end

# Read a saved lineage without opening it.
history = TyrosineClient.inspect_lineage(client, "my-project", lineage.id)
best = history |> TyrosineClient.generation(10) |> TyrosineClient.best()
TyrosineClient.genome(history, 10, best["position"])
```

It offers the same operations as the Python client, as functions of one module. Replies
are maps with string keys, named as in [section 6.4](#64-requests). Failures raise
`TyrosineClient.Error`, whose `code` names the problem (see [section 6.5](#65-errors)).

The complete example, [`examples/elixir-server-client`](../examples/elixir-server-client/),
evolves XOR; its README has the steps to install Elixir and run it.

### 4.6 Sessions

Each connection is a **session**:

- A session has at most one open lineage. `CreateLineage`, `CreateTemporaryLineage`,
  `OpenLineage` and `ForkLineage` open one, closing the previous one; `CloseLineage`
  closes it. Listing projects and reading saved lineages work with or without an open
  lineage.
- A lineage can be open in only one session at a time; others get `lineage_busy`. Any
  session can read any saved lineage at any time.
- When a client disconnects, its lineage is closed and can be reopened later. The
  session's temporary lineages are deleted.
- Many sessions can run at the same time, each on its own lineage.

---

## 5. Where your lineages are saved, and managing them

Lineages are saved in their **project** folder. With the library, that is the folder
you give to `Project::open`. Named projects, including every project of the server, are
in `projects/<name>/` of a root folder: the server's `--root`, or Tyrosine's default
location ([section 4.2](#42-start-it)). Temporary projects are in the system's temporary
folder and are deleted when done. Nothing is saved anywhere else. The library and the
server use the same format, so a lineage made with one can be opened with the other.

To browse and manage lineages in a window, use
[`tyrosine-manager`](../tyrosine-manager/README.md): it shows networks and their families,
and can create, name, fork, trim, delete, mix and share lineages.

```text
<root>/                               only for named projects
└── projects/
    └── <name>/                       a project (with the library: any folder you choose)
```

```text
<project>/
├── lineage_comments.txt              what each lineage is, if you wrote it down
└── lineages/
    ├── walker/                       one folder per lineage, named by its ID
    │   ├── lineage.msgpack           its settings, seed and origin
    │   ├── lineage.lock              marks the lineage as open (empty file)
    │   └── generations/
    │       ├── generation-000000.msgpack   generation 0 with its fitness values
    │       ├── generation-000001.msgpack
    │       └── ...
    └── walker-2/
```

- Every evaluated generation is kept: every species and the fitness you gave, and every network
  or, in most older generations, what is needed to compute the networks again
  ([trimming](#trimming-a-long-lineage)). This is what makes continuing, forking and ancestry work. The
  current generation is never stored: it is always recomputed from the newest
  evaluated one, which gives the same networks every time.
- Size: a generation file holds the whole population, so it grows with the population
  size and the networks' size. As a guide, 150 small XOR networks take about 30 KB per
  generation; 10 000 generations of that would be about 300 MB. Trimming makes long lineages
  much smaller.
- Files are [MessagePack](https://msgpack.org). To read them from your own code, use
  `Project` (Rust) or the server's read operations rather than parsing the files: their
  layout is internal and may gain fields.
- Files named like `.generation-000004.msgpack.tmp-1234-5` are half-written files from
  an interrupted save. They are ignored, and removed the next time the lineage is
  opened.

### What you can safely do

- **Back up or copy a lineage**: copy its whole folder (`lineages/walker/`), ideally
  while no program has it open. Put it under `lineages/` of any project to use it
  there; it keeps its ID, so make sure that ID is not already taken.
- **Delete a lineage**: with `delete_lineage` (Rust, Python), `DeleteLineage` (the server)
  or the manager, which refuse while a program has it open. Or delete its whole folder,
  while no program has it open. Its ID can then be used again. Forks of it keep working: they have
  their own copy of the history they share. So do lineages made from its individuals.
- **Move, copy or rename a project**: move the whole project folder while nothing uses
  it, and open it at its new path. A named project's name is its folder's name.
- **Delete a project**: delete its whole folder while nothing uses it.
- **Move the root**: move the whole root folder while nothing uses it, and pass the new
  path (`--root`) next time.
- **Delete `manifest.msgpack`** if a project has one: Tyrosine no longer uses it (since
  0.12.0).
- **Leftover `lineage.lock` files** are harmless: the lock is held by the operating
  system, not by the file, so a crashed program never leaves a lineage locked.

### What not to do

- Don't edit, rename or delete files *inside* a lineage folder, and don't rename
  lineage folders. To go back to an earlier generation, **fork** from it instead: the
  original stays intact.
- Don't copy a lineage folder while a program is writing to it; the copy might miss the
  newest generation (it would still open, one generation earlier).

---

## 6. The server protocol, for writing a client

Use this section to write a client in a language other than Python, Elixir or Rust.
[`tyrosine_client.py`](../examples/python-server-client/tyrosine_client.py) is a
complete reference implementation in about 350 lines.

### 6.1 Connection and framing

- Unix (Linux, macOS): a Unix domain socket at the socket path. Windows: the named pipe
  `\\.\pipe\<name>`.
- Every message, in both directions, is one **frame**: a 4-byte big-endian unsigned
  length, then that many bytes of [MessagePack](https://msgpack.org). Frames larger
  than 256 MiB are refused.

### 6.2 Encoding

- Structs are MessagePack maps with the field names as keys. The one map with other
  keys is an ancestry's `ancestors`, keyed by individual ID (an unsigned integer); some
  MessagePack libraries need an option to accept that (Python's `msgpack`:
  `strict_map_key=False`).
- An enum variant **with** data is a map with one entry: the variant name and its data,
  `{"Request": {...}}`, `{"Exists": true}`. A variant **without** data is just
  its name as a string: `"Current"`, `"Done"`, `"Open"`.
- `Result` values are `{"Ok": value}` or `{"Err": error}`.
- Numbers: inputs, outputs and fitness are 64-bit floats; IDs, positions and generation
  numbers are unsigned integers.

### 6.3 Handshake

The first message must be:

```text
{"Hello": {"protocol_version": 5, "client_name": "my-client"}}
```

The server answers `{"Welcome": {"protocol_version": 5, "server_version": "0.13.2"}}`,
or an error and closes the connection (for example `version_mismatch`).

### 6.4 Requests

After the handshake, send requests one at a time and wait for each response:

```text
→ {"Request": {"id": 7, "op": <operation>}}
← {"Response": {"id": 7, "result": {"Ok": <reply>} | {"Err": <error>}}}
```

`id` is any number you choose; the response repeats it.

Operations that read a lineage take a `lineage` field saying which one:
`"Open"` (the lineage open in this session) or
`{"Saved": {"project": name, "lineage": id}}` (any saved lineage, read without opening
it, even while another session evolves it).

| Operation | Fields | Reply |
|---|---|---|
| `ListProjects` | none | `{"Projects": [name, ...]}` |
| `ListLineages` | `project` | `{"Lineages": [lineage summary, ...]}` |
| `LineageExists` | `project`, `lineage` (an ID) | `{"Exists": true or false}`; `false` if there is no such project |
| `CreateLineage` | `project`, `lineage` (the new ID), `config` (see below) | `"Done"`; opens it |
| `CreateTemporaryLineage` | `lineage` (the new ID), `config` | `"Done"`; opens it. Deleted when the connection closes. |
| `OpenLineage` | `project`, `lineage` (an ID) | `"Done"`; opens it |
| `ForkLineage` | `source` (`"Open"` or `{"Saved": ...}`), `generation`, `lineage` (the new ID), `changes` (optional: a map of the settings to change) | `"Done"`; opens the fork, in the source's project |
| `CloseLineage` | none | `"Done"` |
| `DeleteLineage` | `project`, `lineage` (an ID) | `"Done"` |
| `DefaultConfig` | none | `{"Config": config}`, for 1 input and 1 output |
| `Current` | none | `{"Generation": generation}`, the current one (not evaluated) |
| `Activate` | `position`, `inputs`: `num_inputs` values | `{"Outputs": {"rows": 1, "values"}}` |
| `ActivateAll` | `inputs`: flat, `population_size × num_inputs` | `{"Outputs": {"rows", "values"}}` |
| `Evolve` | `fitness`: one per individual | `{"Summary": summary}` |
| `Info` | `lineage` | `{"Lineage": lineage summary}` |
| `Generation` | `lineage`, `generation` | `{"Generation": generation}`, an evaluated one |
| `Genome` | `lineage`, `generation`, `position` | `{"Genome": {"nodes", "connections"}}` |
| `Ancestry` | `lineage`, `individual` (an ID), `generations_back` (`null` for all) | `{"Ancestry": ancestry}` |
| `Descendants` | `lineage`, `individual` | `{"Descendants": [id, ...]}` |

Opening a lineage (any of the four operations that do) closes the one that was open.
`Current`, `Activate`, `ActivateAll`, `Evolve` and anything with `"Open"` need an open
lineage (`no_open_lineage` otherwise). `Genome` accepts the current generation's number
for `"Open"`, to look at a network before it is evaluated.

A `project` is a project's name (1 to 64 ASCII letters, digits, `-` or `_`).
A new lineage's ID has the same form (`invalid_lineage_id` otherwise), and must not be taken
(`lineage_exists`). `CreateLineage` and `OpenLineage` create the project if there is none; the
other operations never do (`project_not_found`).

Inputs and outputs are flat and row-major: row `i` is the individual at position `i`.
`Outputs.values` has `rows × num_outputs` numbers. Networks are never sent: activation
always happens on the server, so results are the same whatever language the client is
written in.

A `config` is a map of settings by name (as in [section 2.3](#23-settings)). It must have
`num_inputs` and `num_outputs`; any other that is missing gets its default. `null` turns off a
setting that can be off, such as `species_stagnation_limit`. In replies, it has
all of them.

The shapes inside replies use these field names:

- Lineage summary: `id`, `config`, `earlier_configs` (a list of `{"config", "before"}`, oldest
  first: what a fork changed, and the first generation each was no longer used for),
  `num_evaluated` (also the current generation's
  number), `forked_from` (`null` or `{"lineage", "generation"}`), `best_fitness` and
  `best_species` (of the newest evaluated generation; `null` before the first),
  `created_at` (seconds since 1970, UTC; `null` if not known), and
  `founders`: a list of `{"project", "lineage", "generation", "individual", "fitness"}`,
  empty unless the lineage was started from evolved individuals.
- Summary: `generation`, `best_fitness`, `mean_fitness`, `num_species`,
  `best_species`, `best_id`, `best_position` (as in [section 2.2](#22-a-first-lineage)).
- Generation: `number`, `summary` (a summary, or `null` for the current generation),
  `individuals`, `species`.
- Individual: `id`, `position`, `parents`, `species`, `fitness` (`null` until
  evaluated). `parents` is `"None"` (generation 0), `{"One": id}` or
  `{"Two": [id, id]}`.
- Species: `id`, `members` (positions), `created_generation`, `best_fitness`,
  `last_improved_generation`, and `mean_fitness`, `share`, `offspring` (`null` in the
  current generation; see [section 2.5](#25-looking-at-lineages)).
- Genome: `nodes` (each `id`, `kind`) and `connections` (each `innovation`, `source`,
  `target`, `weight`, `enabled`). `kind` is `"Bias"`, `"Input"`, `"Output"` or
  `"Hidden"`. Node 0 is the bias, then come the inputs, then the outputs.
- Ancestry: `individual`, `parents`, `first_generation`, `last_generation` (the
  generations it was alive in), and `ancestors`: a map from ID to
  `{"parents", "first_generation", "last_generation"}`.

### 6.5 Errors

An error is `{"layer", "code", "message"}`. Match on `code`; `message` is for people.

`layer` is `"Protocol"` (the request was malformed or out of place) or `"Application"`
(Tyrosine refused it; the codes are the library's `TyrosineError::code()`).

| Code | Layer | Meaning |
|---|---|---|
| `expected_hello` | Protocol | The first message was not `Hello`. The connection is closed. |
| `version_mismatch` | Protocol | The client speaks another protocol version. The connection is closed. |
| `bad_message` | Protocol | Not a valid message (the response `id` is 0). The session continues. |
| `frame_too_large` | Protocol | A frame over 256 MiB. The connection is closed. |
| `unexpected_hello` | Protocol | A second `Hello`; ignored. |
| `reply_too_large` | Protocol | The reply would exceed 256 MiB; ask for less. |
| `no_open_lineage` | Protocol | The operation needs an open lineage. |
| `invalid_config` | Application | A setting is out of range or unknown. |
| `input_length` | Application | An input row has the wrong length. |
| `batch_length` | Application | The number of rows does not match. |
| `fitness_length` | Application | Not one fitness value per individual. |
| `non_finite_fitness` | Application | A fitness value is NaN or infinite. |
| `position_out_of_range` | Application | No individual at that position. |
| `project_not_found` | Application | No project with that name. |
| `invalid_project_name` | Application | Not a usable project name. |
| `lineage_not_found` | Application | No lineage with that ID. |
| `lineage_exists` | Application | There already is a lineage with the ID for a new one. |
| `invalid_lineage_id` | Application | Not a usable ID for a new lineage. |
| `lineage_busy` | Application | The lineage is open elsewhere. |
| `generation_not_found` | Application | That generation is not evaluated yet. |
| `individual_not_found` | Application | No individual with that ID in an evaluated generation. |
| `corrupt` | Application | A saved file is damaged. |
| `unsupported_format` | Application | A saved file is from a newer Tyrosine. |
| `persistence` | Application | Saving or reading failed (disk full, permissions). See below. |

A failed `Evolve` never changes anything: after any error, including `persistence`, the
lineage is still at the same generation, and you may send the same fitness again.

---

## 7. Troubleshooting

**"cannot connect" / connection refused.** Is the server running, as the same user, with
the same `--socket`? Without `--socket`, the server and the clients must agree on the
default: on Linux it depends on `$XDG_RUNTIME_DIR`, so a client started from a different
kind of session (cron, ssh, a service) may look elsewhere. Pass the socket path
explicitly in that case.

**"another server is already listening".** A server is already running on that socket.
Use it, stop it, or start the new one with another `--socket`.

**`lineage_busy`.** The lineage is open in another program or session. Close it there.
If that program has just crashed, the lineage is free again within moments. To only
look at it, read it instead (`inspect_lineage`, or `"Saved"` on the server): that works
while it is open elsewhere.

**`invalid_config: unknown setting ...`.** A setting name is misspelled. The names are
the field names of `LineageConfig`.

**Evolution is not making progress.** Check that fitness really rewards what you want
(higher is better) and that the inputs are scaled to roughly -1..1. Try a few seeds:
results vary between seeds. If there is only one species, or very many, set
`target_species`.
