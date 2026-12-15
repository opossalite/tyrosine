# Tyrosine — Project Specification

> Audience: engineers and AI agents taking over this codebase.
> Companion document: [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) (bugs, paper deviations, roadmap).
> Snapshot date: 2026-12-12, commit `7caa210`, crate version `0.9.0`.
>
> **Historical document.** This describes the code before the rewrite on branch
> `core-phases-0-3` (SQLite persistence, no determinism, untyped nodes, and so on). It is
> kept for its paper references (§1, §4). For the current design, read the module
> documentation in `tyrosine/src/` and [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md).

---

## 1. Purpose

Tyrosine is a Rust library implementing **NEAT** (NeuroEvolution of Augmenting
Topologies), the genetic algorithm that evolves both the *weights* and the
*topology* of neural networks, as described in:

- **[P1]** K. O. Stanley & R. Miikkulainen, *Efficient Evolution of Neural Network
  Topologies*, CEC 2002. <https://nn.cs.utexas.edu/downloads/papers/stanley.cec02.pdf>.
  This is the paper linked from the README and the primary reference.
- **[P2]** K. O. Stanley & R. Miikkulainen, *Evolving Neural Networks through Augmenting
  Topologies*, Evolutionary Computation 10(2), 2002. This is the extended journal version.
  P1 omits several operational details (crossover re-enable rate, stagnation, elitism,
  activation function), and P2 is the canonical source for them. Values attributed to P2
  in these docs come from that paper as it is commonly cited. Check them against the
  original before treating them as authoritative.

Scope (per `notes.txt`): **Rust-only** for now. Python bindings (pyo3) and a
`tyrosine-common` split existed historically and may return after the crate stabilizes.

License: dual GPL-2.0 OR GPL-3.0 at the time of this snapshot (now MPL-2.0, see `LICENSE`).

---

## 2. Repository layout

```
tyrosine/                     (git root)
├── README.md                 project overview + paper link
├── notes.txt                 maintainer notes (scope decision above)
├── assets/mascot.png
├── LICENSE-GPL2, LICENSE-GPL3
├── docs/                     ← this documentation
└── tyrosine/                 the Cargo crate (edition 2024)
    ├── Cargo.toml
    └── src/
        ├── lib.rs            module declarations + tests (+ leftover `add` template fn)
        ├── genome.rs         genotype: NodeGene, ConnectionGene, Genome, GlobalInnovator,
        │                     crossover, mutation operators
        ├── phenotype.rs      Phenotype: genome + topological order; validity (acyclic) check;
        │                     forward activation
        ├── species.rs        Species, SpeciesCounter, speciation, compatibility distance,
        │                     per-species reproduction
        └── population.rs     Population: top-level API, generation loop (`evolve`),
                              index cache, (stub) SQLite persistence
```

Build/test: `cd tyrosine && cargo build && cargo test`.
Dependencies: `rand 0.9`, `rand_distr 0.5`, `rusqlite 0.39` (links the system libsqlite3,
because the `bundled` feature is not enabled), `serde` (derive), and `tempfile` (a runtime
dependency, used for the default DB location).

**Current status:** the crate compiles with one warning, and **all 5 tests fail**. The
placeholder SQL schema in `population.rs:13-16` (`CREATE TABLE … ( ... )`) is invalid SQL,
so every `Population::new` call panics. See plan item B1.

---

## 3. Domain model

### 3.1 Genotype (`genome.rs`)

| Type | Fields | Notes |
|---|---|---|
| `GlobalInnovator` | `innov: usize` | Monotonic counter. `next()` returns the current value, then increments it. One per `Population`. |
| `NodeGene` | `id: usize` | No node type (sensor/hidden/output) is stored. The type is inferred from the id range (see 3.2). There is no per-node bias or activation. |
| `ConnectionGene` | `in_node, out_node, weight: f64, enabled: bool, innov: usize` | Matches P1 §II.A exactly. |
| `Genome` | `num_inputs` (**includes bias**), `num_outputs`, `node_genes: Vec<NodeGene>`, `connection_genes: Vec<ConnectionGene>` | `connection_genes` is kept sorted by `innov`, and `node_genes` by `id`. |

### 3.2 Node-id convention (an invariant the whole crate relies on)

For a genome created with `Genome::new(n_in, n_out)`:

```
id 0                      → bias node (activation value is always 1.0)
ids 1 ..= n_in            → user inputs        (so num_inputs field = n_in + 1)
ids n_in+1 ..= n_in+n_out → outputs
ids > n_in+n_out          → hidden nodes, appended by add-node mutation
```

`Phenotype::activate` reads outputs as `node_genes[num_inputs .. num_inputs+num_outputs]`.
That only works if `node_genes` is sorted by id and the input and output ids are
contiguous. Keep both true.

### 3.3 Phenotype (`phenotype.rs`)

`Phenotype { genome: Genome, toposorted_nodes: Vec<usize> }`.

- `from_genome(genome) -> Option<Phenotype>` runs Kahn's topological sort over the
  **enabled** connections. It returns `None` if the graph has a cycle. **Only feed-forward
  networks are valid; recurrent connections are rejected.**
- `from_mutation(&genome, …)` clones and mutates the genome repeatedly until
  `from_genome` succeeds. The loop has no retry limit (see plan item B7).
- `activate(&[f64]) -> Vec<f64>`: the input length must equal `num_inputs - 1`. The bias
  is set to 1.0. Nodes are evaluated in topological order as `tanh(Σ w·x)` over the
  incoming enabled connections, and the output-node values are returned. A node that
  cannot be reached evaluates to `tanh(0) = 0`.

### 3.4 Species (`species.rs`)

`Species { type_specimen: Genome, members: Vec<Phenotype>, id: usize, species_fitness: Option<f64> }`

- `compatibility_distance(g1, g2)` computes `δ = C1·E/N + C2·D/N + C3·W̄`, where
  `C1 = 1.0`, `C2 = 1.0`, `C3 = 0.4` and the threshold is `SPECIES_THRESHOLD = 3.0`.
  - Excess and disjoint genes are classified using the other genome's maximum innovation number.
  - `N` is currently the size of the **union** of the two genomes' innovation numbers.
  - `W̄` falls back to `100.0` when there are no matching genes.
- `sort_species(&mut species, phenotypes, counter)` asserts every species is empty, then
  shuffles the phenotypes. Each phenotype is compared with each species' `type_specimen`,
  in a shuffled species order, and joins the first species with `δ < 3.0`. If none match,
  it founds a new species. Empty species are removed.
- `choose_type_specimen()` sets the type specimen to a random member.
- `populate(new_pop, slots, …)`: pushes `members[0]` (the best member) unchanged, then
  fills the remaining slots. A species with one member uses mutation only; otherwise two
  random distinct members are crossed over, the lower index counting as the fitter parent,
  and the child is mutated.

### 3.5 Population (`population.rs`)

```rust
pub struct Population {
    generation_number: usize,
    innovator: GlobalInnovator,
    species_counter: SpeciesCounter,
    index_cache: HashMap<usize, (usize, usize)>, // global idx → (species idx, member idx)
    pub species: Vec<Species>,
    pub population_size: usize,
    database: rusqlite::Connection,
    database_temp_dir: Option<TempDir>,
}
```

Public API (current):

| Method | Behaviour |
|---|---|
| `new(num_inputs, num_outputs, population_size)` | Builds empty genomes (bias, inputs and outputs, **no connections**), mutates each once through `from_mutation`, speciates them, opens a temporary SQLite DB, and builds the index cache. |
| `activate_index(idx, &mut Vec<f64>) -> Vec<f64>` | Runs the individual at the given global index. Global indices are assigned species-major (species 0's members first, and so on). |
| `evolve(&Vec<f64> fitnesses)` | Runs one generation; `fitnesses[i]` belongs to global index `i`. |
| `set_database(path)` / `detach_database()` | Switches between a file-backed DB and a temporary one. |
| `save_generation(&ranking)` | **Stub**: only prints a message. |
| `distribute_evenly(total, buckets)` | Helper that splits `total` across buckets as evenly as possible, giving the remainder to random buckets. |

### 3.6 The generation loop (`Population::evolve`)

1. Map the fitnesses to (species, member) coordinates using `index_cache`.
2. Build a global ranking, used only for `save_generation`.
3. Sort each species' members by fitness, descending. `species_fitness` is the mean raw
   fitness of the species' members.
4. `save_generation` (stub).
5. Allocate offspring slots as `floor(species_fitness / Σ species_fitness × P)`, then share
   the leftover slots out at random with `distribute_evenly`. Species that end with 0 slots
   are dropped.
   - Explicit fitness sharing (P1 eq. 2) gives `N'_j = Σ_i (f_ij/N_j) / f̄`, which reduces to
     the same value, so the *allocation rule* matches the paper.
6. For each surviving species: truncate its members to the top 50% (at least one is kept),
   choose a random survivor as the new type specimen, then `populate`.
7. Assert the new population has exactly `P` members, re-speciate it against the existing
   type specimens, rebuild the cache, and increment `generation_number`.

Innovation numbers: a fresh `(in_node, out_node) → innov` map is created each generation
(and once during `new`), so identical structural mutations within one generation share a
number, as P2 specifies.

### 3.7 Mutation parameters (`genome.rs:58-64`)

| Constant | Value | Meaning |
|---|---|---|
| `CONNECTION_MUTATION_RATE` | 0.15 | Chance per genome of an add-connection mutation |
| `NODE_MUTATION_RATE` | 0.03 | Chance per genome of an add-node mutation |
| `WEIGHT_MUTATION_RATE` | 0.9 | Chance **per connection** that its weight is mutated |
| `PERTUBATION_CHANCE` | 0.96 | Given a weight mutation, chance of a Gaussian nudge rather than a replacement |
| `PERTUBATION_STD` | 0.1 | Standard deviation of the nudge |
| `REPLACEMENT_RANGE` | 5.0 | A replacement weight is drawn uniformly from [-5, 5) |
| `TOGGLE_MUTATION_RATE` | 0.01 | Chance per connection of flipping `enabled` (not in the papers) |

`mutate()` order: weights and toggles first, then possibly add-node, then possibly
add-connection. Both structural mutations can happen in the same call.

---

## 4. NEAT reference behaviour (target semantics)

This section states what a faithful NEAT does. Where the current code differs, the
plan document tracks the difference.

| Aspect | P1 (verified from the linked PDF) | P2 / canonical NEAT |
|---|---|---|
| Genome | Node genes plus connection genes (in, out, weight, enabled, innovation) | Node genes are typed (sensor/hidden/output) |
| Initial population | "uniform population of networks with **no hidden nodes**" (§II.D) | Inputs fully connected to outputs, with random weights |
| Add connection | "a single new connection gene is added connecting two previously unconnected nodes" | New weight is random |
| Add node | "an existing connection is split… The old connection is disabled and two new connections are added" | in→new gets weight **1.0**, new→out gets the **old weight** |
| Innovation numbers | A global counter is incremented for each new gene, and numbers never change | The same structural innovation within one generation gets the same number. For add-node, the key is the *connection being split* |
| Crossover | Matching genes are inherited randomly. Disjoint and excess genes come from the **more fit** parent, or from **both** parents at random when fitness is equal | A gene disabled in either parent has a **75%** chance of staying disabled |
| Distance | `δ = c1·E/N + c2·D/N + c3·W̄`, where **N = number of genes in the larger genome** | N may be set to 1 when both genomes have fewer than 20 genes |
| Speciation | Genomes are tested one at a time against a **random member** of each species and join the **first** species with δ < δt | The representative comes from the *previous* generation |
| Fitness sharing | `f'_i = f_i / N_species`; `N'_j = Σ f'_ij / f̄` | — |
| Selection | "The best-performing r% of each species is randomly mated" | — |
| Population stagnation | If the population's fitness does not improve for **more than 20 generations**, only the **top two species** reproduce (P1 footnote 1) | — |
| Species stagnation | — | A species that has not improved in **15** generations may not reproduce |
| Elitism | — | The champion of each species with **more than 5** members is copied unchanged |
| Reproduction mix | — | **25%** of offspring come from mutation without crossover; the interspecies mating rate is **0.001** |
| Weight mutation | — | 80% chance per genome; then each weight is 90% perturbed (uniform) or 10% replaced |
| Structural rates | Pop. 1000: add node **0.03**, add link **0.3** | Pop. 150: add node 0.03, add link 0.05 |
| Compatibility coefficients | Pop. 1000 (DPNV): c1 = 1.0, c2 = 1.0, c3 = 3.0, δt = 4.0. "an average weight difference of 3.0 [is] about as significant as one disjoint or excess gene" | Pop. 150 (XOR/DPV): c1 = 1.0, c2 = 1.0, c3 = 0.4, δt = 3.0 |
| Activation | — | Steepened sigmoid `1/(1+e^(−4.9x))` |
| Recurrence | Required for the benchmark (pole balancing without velocities) | Recurrent links allowed; the network is activated step by step |
| Ablation population | 150 | — |

Note on P1: in the extracted text, the c3 and δt digits for the 1000-network experiment
came out garbled. The values 3.0 and 4.0 come from P2 and agree with P1's sentence about
3.0.

---

## 5. Invariants and contracts

1. `Σ species[i].members.len() == population_size` after `new` and after every `evolve`
   (asserted in `update_cache`).
2. No species is empty between generations.
3. Every `Phenotype` holds an acyclic genome over its enabled connections.
4. `connection_genes` is sorted by `innov`, and `node_genes` is sorted by `id`. Ids
   `0..num_inputs+num_outputs` are present and contiguous.
5. An innovation number always refers to one `(in_node, out_node)` pair. The reverse is not
   true: the same pair can receive different numbers in different generations.
6. `fitnesses` passed to `evolve` must be in global-index order, as defined by
   `activate_index`.
7. Fitness is assumed to be **non-negative and finite**. This is not checked, and
   violating it causes panics or NaN (plan items B4 and B5).

---

## 6. Conventions for contributors

- Errors are currently handled with `assert!` and `panic!`. The planned direction is a
  `TyrosineError` type (plan item F7).
- Randomness uses `rand::rng()` (thread-local) throughout, so runs cannot be reproduced.
  The plan replaces it with an injectable, seedable RNG.
- Hyper-parameters are `const`s spread across modules. The plan replaces them with a
  single `NeatConfig` struct.
- Comments marked `TODO` or `NOTE` are review notes from the author. Fix them or remove
  them; don't leave them to accumulate.
- Commits are small and topical; the history shows `master` used directly.
- Rust-only scope: do not reintroduce pyo3 until the maintainer decides to (see
  `notes.txt`).

---

## 7. Glossary

- **Innovation number**: the historical marker of a connection gene, used to line up
  genes during crossover and distance calculation.
- **Matching / disjoint / excess**: genes whose innovation number is in both genomes /
  only in one and within the other's range / only in one and beyond the other's maximum.
- **Type specimen**: the representative genome a species uses for speciation (`type_specimen`).
- **Global index**: the flat 0..P index of an individual (species-major order) used by
  `activate_index` and `evolve`.
- **DPV / DPNV**: double pole balancing with / without velocity inputs (the paper's benchmarks).
