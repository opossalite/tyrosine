# Tyrosine — Interfaces for Phase 9 (lineages)

> These are the **fixed interfaces** for Phase 9 in
> [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) §6. Implement them as written. If one
> turns out to be wrong or impossible, stop and raise it with the maintainer rather than
> changing it silently: the Rust API and the IPC protocol must stay equivalent.
>
> Phase 9 replaces the `Run` API of Phases 5–8 (the previous version of this file is in
> git history, before the commit that added this one). Nothing has been released and no
> saved data needs to be kept, so there is **no migration and no compatibility** with
> the old API, files or protocol.
>
> What stays exactly as it is: evolution itself (`Population`, selection, speciation,
> mutation, the RNG). The golden hash in `src/population.rs` must not change in this
> phase.

Contents: §1 concepts · §2 Rust API · §3 files and the commit protocol · §4 server
protocol · §5 Python client · §6 what is removed · §7 lineage manager additions.

---

## 1. Concepts and names

- A **project** is a folder of lineages.
- A **lineage** is one evolving population and its full history: what used to be a
  *run*. The word "run" disappears from the API, the files, the protocol and the error
  codes.
- A lineage has **evaluated generations** `0..num_evaluated`, all saved on disk, and one
  **current generation**, number `num_evaluated`, which is being evaluated. The current
  generation's number always equals the number of evaluated generations, because forks
  copy their source's history (no gaps).
- **Ancestry** is the family graph of one individual (was the `Lineage` struct).
- A **position** is an index into a generation's population, `0..population_size`. An
  **individual id** is unique within a lineage and survives across generations for
  elites. Positions are `usize`; ids are their own types (below).

Ids are plain values. The type aliases only name them in signatures and docs; callers
pass plain numbers and strings:

```rust
pub type LineageId = String;        // chosen by the caller, such as "walker" (§7.7)
pub type IndividualId = u64;
pub type SpeciesId = u64;
```

`Project` methods taking a lineage id accept `&str` or `&String` (`impl AsRef<str>`).

---

## 2. Rust API

### 2.1 Public items

After Phase 9 the crate's public items are exactly:

`Project`, `Lineage`, `LineageHistory`, `LineageConfig`, `LineageSummary`, `LineageId`,
`ForkOrigin`, `Generation`, `Individual`, `Networks`, `GenerationSummary`, `SpeciesView`,
`IndividualView`, `GenerationInfo`, `GenomeView`, `NodeView`, `ConnectionView`,
`Ancestry`, `Ancestor`, `AncestorRef`, `Parents`, `IndividualId`, `SpeciesId`,
`Network`, `NodeId`, `NodeKind`, `Innovation`,
`InitialConnectivity`, `TyrosineError`, and since §7 `Founder`.

All plain-data types (`LineageConfig`, `LineageSummary`, `ForkOrigin`,
`GenerationSummary`, `SpeciesView`, `IndividualView`, `GenerationInfo`, the genome views,
`Ancestry`, `Ancestor`, `Parents`) derive `Debug, Clone, PartialEq, Serialize,
Deserialize`, have public fields, and are `#[non_exhaustive]`.

### 2.2 `Project`

```rust
impl Project {
    /// Open the project at `path`, creating it (and missing parent folders) if needed.
    pub fn open(path: impl Into<PathBuf>) -> Result<Project, TyrosineError>;
    /// Open or create the project `name` in the default folder
    /// (`<default_root>/projects/<name>`). InvalidProjectName unless 1–64 of [A-Za-z0-9_-].
    pub fn named(name: &str) -> Result<Project, TyrosineError>;
    /// A project in a new folder under the system's temp folder, deleted when the
    /// `Project` and every `Lineage`/`LineageHistory` opened from it have been dropped.
    /// Replaces in-memory runs. The owner keeps `temporary.lock` in the folder locked;
    /// the first call in each process deletes `tyrosine-temp-*` folders whose lock is
    /// free and that are at least a minute old (left by killed processes).
    pub fn temporary() -> Result<Project, TyrosineError>;
    pub fn path(&self) -> &Path;

    /// Every lineage, sorted by id.
    pub fn lineages(&self) -> Result<Vec<LineageSummary>, TyrosineError>;
    /// Whether there is a lineage with this id (§7.7).
    pub fn lineage_exists(&self, id: impl AsRef<str>) -> bool;
    /// Create a lineage with this id, and open it. LineageExists if there is one already (§7.7).
    pub fn create_lineage(&self, id: impl AsRef<str>, config: LineageConfig)
        -> Result<Lineage, TyrosineError>;
    /// Open a lineage to evolve it. Holds the lineage's lock for as long as the
    /// `Lineage` lives: LineageBusy if another `Lineage` (any process) has it open.
    pub fn lineage(&self, id: impl AsRef<str>) -> Result<Lineage, TyrosineError>;
    /// Open a lineage read-only. Never locks, so it works while the lineage is being
    /// evolved elsewhere.
    pub fn inspect_lineage(&self, id: impl AsRef<str>) -> Result<LineageHistory, TyrosineError>;
}

/// For tools that manage many projects (unchanged).
impl Project {
    pub fn default_root() -> Option<PathBuf>;
    pub fn default_path(name: &str) -> Result<PathBuf, TyrosineError>;
    pub fn path_in_root(root: impl AsRef<Path>, name: &str) -> Result<PathBuf, TyrosineError>;
    pub fn list_in_root(root: impl AsRef<Path>) -> Result<Vec<String>, TyrosineError>;
}

pub struct LineageSummary {
    pub id: LineageId,
    pub config: LineageConfig,
    pub earlier_configs: Vec<EarlierConfig>,   // §7.6
    pub num_evaluated: u64,
    pub forked_from: Option<ForkOrigin>,
    /// Of the newest evaluated generation; None while num_evaluated == 0.
    pub best_fitness: Option<f64>,
    /// Of the newest evaluated generation (see GenerationSummary); None while num_evaluated == 0.
    pub best_species: Option<SpeciesId>,
}

pub struct ForkOrigin {
    pub lineage: LineageId,
    /// The last evaluated generation copied from the source.
    pub generation: u64,
}
```

`lineages()` reports what is on disk: `best_fitness` and `best_species` come from the newest
generation file's summary.

### 2.3 `LineageConfig`

The only configuration type. In December 2026 the maintainer asked for `NeatConfig` (the
former `neat` field) to be merged into it, breaking the API, files and protocol, and for
setters for every setting:

```rust
pub struct LineageConfig {
    pub num_inputs: usize,
    pub num_outputs: usize,
    pub population_size: usize,
    pub seed: u64,
    pub species_weight_coefficient: f64,
    // ... and every other setting of the algorithm (`src/config.rs`)
}
impl LineageConfig {
    pub fn new(num_inputs: usize, num_outputs: usize) -> LineageConfig; // defaults for the rest
    pub fn validate(&self) -> Result<(), TyrosineError>;                // create_lineage does this too
    // For every field:
    pub fn <field>(self, value: T) -> LineageConfig; // chainable
    pub fn set_<field>(&mut self, value: T);         // in place
}
```

Serialized (in `lineage.msgpack` and the protocol), it is one map with a name for every
field. When it is read, only `num_inputs` and `num_outputs` must be there; any other missing
one gets its default. The settings that can be off are `Option`s, and null when off:
`target_species`, `species_normalize_min_connections`, `weight_limit`, `species_stagnation_limit`,
`population_stagnation_limit` and `elitism_min_species_size`. `trim_history` (§7.8) is a boolean.

The TOML readers (`from_toml_str`, `from_toml_file`) were removed in December 2026 with the
maintainer's approval, to have fewer dependencies.

### 2.4 `Lineage` and `LineageHistory`

Both types have the **read methods** below as plain inherent methods, implemented once
internally (no trait). Only `Lineage` has the **evolving methods**.

```rust
// On both Lineage and LineageHistory:
pub fn id(&self) -> &LineageId;
pub fn config(&self) -> &LineageConfig;
pub fn num_inputs(&self) -> usize;
pub fn num_outputs(&self) -> usize;
pub fn population_size(&self) -> usize;
pub fn forked_from(&self) -> Option<&ForkOrigin>;
/// The number of evaluated generations. On a LineageHistory this is read from disk on
/// every call, so it grows while the lineage is evolved elsewhere; it never shrinks.
pub fn num_evaluated(&self) -> u64;                          // Lineage (since 0.13.1)
pub fn num_evaluated(&self) -> Result<u64, TyrosineError>;   // LineageHistory
pub fn summary(&self) -> Result<LineageSummary, TyrosineError>;
/// An evaluated generation, read from disk. GenerationNotFound unless n < num_evaluated.
pub fn generation(&self, n: u64) -> Result<Generation, TyrosineError>;
/// The newest evaluated generation, read from disk; None if there is none yet (0.13.1).
pub fn latest(&self) -> Result<Option<Generation>, TyrosineError>;
/// The ancestors of an individual, through every evaluated generation.
pub fn ancestry(&self, id: IndividualId) -> Result<Ancestry, TyrosineError>;
/// The same, limited to ancestors alive in the `generations_back` generations before
/// the individual's first generation. Reads only those generation files.
pub fn ancestry_within(&self, id: IndividualId, generations_back: u64)
    -> Result<Ancestry, TyrosineError>;
/// Every evaluated individual descending from `id`, in order of first appearance.
pub fn descendants(&self, id: IndividualId) -> Result<Vec<IndividualId>, TyrosineError>;
/// A new lineage (called `id`, opened and locked) whose history is generations 0..=n of this
/// one, copied. Its current generation is n + 1. GenerationNotFound unless
/// n < num_evaluated. The source is not changed and need not be unlocked.
pub fn fork_from(&self, id: impl AsRef<str>, n: u64) -> Result<Lineage, TyrosineError>;
/// The same, with other settings from there on (§7.6).
pub fn fork_from_with(&self, id: impl AsRef<str>, n: u64,
                      change: impl FnOnce(&mut LineageConfig)) -> Result<Lineage, TyrosineError>;
/// The configuration the offspring of evaluated generation `n` were made with.
pub fn config_at(&self, n: u64) -> Result<&LineageConfig, TyrosineError>;

// Lineage only:
impl Lineage {
    /// The generation being evaluated. Its number is num_evaluated(); fitness is None.
    pub fn current(&self) -> &Generation;
    /// Activate every network of the current generation: inputs[i] goes to position i.
    pub fn activate_all(&self, inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, TyrosineError>;
    /// The same with flat row-major buffers (size × num_inputs in, size × num_outputs out).
    pub fn activate_all_flat(&self, inputs: &[f64], outputs: &mut [f64]) -> Result<(), TyrosineError>;
    /// Record the fitness of the current generation (the commit, §3.2) and evolve the
    /// next one. Returns the summary of the generation that was evaluated.
    pub fn evolve(&mut self, fitness: &[f64]) -> Result<GenerationSummary, TyrosineError>;
    /// Score every network of the current generation with `score` (in position order),
    /// then `evolve`.
    pub fn evolve_with(&mut self, score: impl FnMut(&Network) -> f64)
        -> Result<GenerationSummary, TyrosineError>;
    pub fn evolve_with_parallel(&mut self, score: impl Fn(&Network) -> f64 + Sync)
        -> Result<GenerationSummary, TyrosineError>;
}
```

- Dropping a `Lineage` releases its lock. There is nothing to "finish": every `evolve`
  is already saved, and the current generation is recomputed when the lineage is opened
  again.
- `evolve` errors leave the lineage exactly as it was (no `committed` flag, §3.2).
- `Lineage::generation(num_evaluated - 1)` may be served from memory (the generation just
  evaluated); that is an implementation choice and gives the same result as reading it.
- `evolve_with` always calls `score` in position order on one thread.
  `activate_all*` runs on several threads, and `evolve_with_parallel` calls `score` on
  several threads, in no particular order. (Since 0.12.0, at the maintainer's request;
  before, `activate_all*` did so only with a `parallel` feature, which is gone.)

### 2.5 `Generation` and `Individual`

`current()` and `generation(n)` return the same type. `current()` returns a reference
into the lineage, so `&lineage.current()[3]` lives as long as the borrow of the lineage
(no temporary-value limitation).

```rust
impl Generation {
    pub fn number(&self) -> u64;
    pub fn len(&self) -> usize;                 // population size
    pub fn is_empty(&self) -> bool;             // always false; required by clippy
    pub fn network(&self, position: usize) -> Option<&Network>;
    pub fn networks(&self) -> Networks<'_>;   // ExactSizeIterator<Item = &Network>, position order
    pub fn individual(&self, position: usize) -> Option<Individual<'_>>;
    pub fn individuals(&self) -> impl Iterator<Item = Individual<'_>>; // position order
    /// Oldest first.
    pub fn species(&self) -> &[SpeciesView];
    pub fn species_by_id(&self, id: SpeciesId) -> Option<&SpeciesView>;
    /// None for the current generation.
    pub fn summary(&self) -> Option<&GenerationSummary>;
    /// The individual at summary().best_position. None for the current generation.
    pub fn best(&self) -> Option<Individual<'_>>;
    /// Every individual, fitness descending, lower position first on a tie (so [0] is
    /// best()). None for the current generation.
    pub fn ranked(&self) -> Option<Vec<Individual<'_>>>;
    /// The first `count` of ranked(); all of them if count >= len(). None for the current
    /// generation.
    pub fn champions(&self, count: usize) -> Option<Vec<Individual<'_>>>;
    /// Plain data without networks or genomes (what the server sends).
    pub fn info(&self) -> GenerationInfo;
}
impl Index<usize> for Generation { type Output = Network; }    // panics out of range
impl<'a> IntoIterator for &'a Generation { type Item = &'a Network; }

/// A borrowed handle to one member of a generation. Copy.
impl<'a> Individual<'a> {
    pub fn id(&self) -> IndividualId;
    pub fn position(&self) -> usize;
    pub fn parents(&self) -> Parents;
    pub fn species(&self) -> SpeciesId;
    /// None in the current generation; always Some in an evaluated one.
    pub fn fitness(&self) -> Option<f64>;
    pub fn network(&self) -> &'a Network;
    /// Built on request, not stored as a view.
    pub fn genome(&self) -> GenomeView;
    pub fn info(&self) -> IndividualView;
}

pub enum Parents {
    None,                                   // generation 0
    One(IndividualId),                      // mutated copy of one parent
    Two(IndividualId, IndividualId),        // crossover (fitter parent first), then mutation
}
impl Parents {
    pub fn ids(&self) -> impl Iterator<Item = IndividualId>;
}

pub struct IndividualView {
    pub id: IndividualId,
    pub position: usize,
    pub parents: Parents,
    pub species: SpeciesId,
    pub fitness: Option<f64>,
}

pub struct GenerationInfo {
    pub number: u64,
    pub summary: Option<GenerationSummary>,
    pub individuals: Vec<IndividualView>,
    pub species: Vec<SpeciesView>,
}

pub struct SpeciesView {
    pub id: SpeciesId,
    /// Positions of the members.
    pub members: Vec<usize>,
    pub created_generation: u64,
    /// The best fitness any member has ever had, up to and including this generation if
    /// it is evaluated. None until the species is first evaluated.
    pub best_fitness: Option<f64>,
    pub last_improved_generation: u64,
    /// This generation's mean raw fitness. None in the current generation.
    pub mean_fitness: Option<f64>,
    /// This generation's mean rank score: the value fitness sharing uses to apportion
    /// offspring, before the stagnation penalty. None in the current generation.
    pub share: Option<f64>,
    /// The number of offspring this species was given for the next generation (after
    /// the stagnation penalty). None in the current generation.
    pub offspring: Option<u32>,
}

/// Merges the old GenerationSummary and GenerationReport.
pub struct GenerationSummary {
    pub generation: u64,
    pub best_fitness: f64,
    pub mean_fitness: f64,
    pub num_species: usize,
    /// The species with the highest `share` (ties: the oldest species).
    pub best_species: SpeciesId,
    /// The individual with the highest fitness (ties: the lowest position).
    pub best_id: IndividualId,
    pub best_position: usize,
    /// A copy of that individual's network.
    pub best: Network,
}

// GenomeView, NodeView, ConnectionView: unchanged from Phase 8.
```

`mean_fitness`, `share` and `offspring` are computed from the saved state and fitness,
with the same functions `evolve` uses; they are not stored. Computing them must not touch
the RNG or change evolution: the golden hash stays the same.

### 2.6 `Ancestry`

Each ancestor is stored once (a family graph, not a tree: the same ancestor is reached
by many paths).

```rust
pub struct Ancestry {
    /// The individual this is about.
    pub individual: IndividualId,
    pub parents: Parents,
    pub first_generation: u64,
    pub last_generation: u64,
    /// Every ancestor found, once each.
    pub ancestors: BTreeMap<IndividualId, Ancestor>,
}
pub struct Ancestor {
    pub parents: Parents,
    /// The generation it was born in.
    pub first_generation: u64,
    /// The last generation it was alive in (later than first_generation for elites).
    pub last_generation: u64,
}

impl Ancestry {
    /// The individual itself, as a starting point for walking the graph.
    pub fn root(&self) -> AncestorRef<'_>;
    pub fn get(&self, id: IndividualId) -> Option<AncestorRef<'_>>;
    /// The ancestors alive in generation g, ascending by id.
    pub fn in_generation(&self, g: u64) -> Vec<IndividualId>;
    /// Each generation that has ancestors in it, newest first, with those ancestors.
    pub fn by_generation(&self) -> Vec<(u64, Vec<IndividualId>)>;
}

/// A borrowed handle for walking the graph. Copy.
impl<'a> AncestorRef<'a> {
    pub fn id(&self) -> IndividualId;
    pub fn first_generation(&self) -> u64;
    pub fn last_generation(&self) -> u64;
    pub fn parent_ids(&self) -> Parents;
    /// The parents that are in this Ancestry. With ancestry_within, parents outside the
    /// window are left out (parent_ids still names them).
    pub fn parents(&self) -> impl Iterator<Item = AncestorRef<'a>>;
}
```

`ancestry` of an individual that is in no evaluated generation (including one that
exists only in the current generation) is `IndividualNotFound`.

### 2.7 `Network`

`Network` is only a network: no id, fitness or species.

```rust
impl Network {
    pub fn num_inputs(&self) -> usize;
    pub fn num_outputs(&self) -> usize;
    /// Panics on a wrong input length.
    pub fn activate(&self, inputs: &[f64]) -> Vec<f64>;
    /// Writes into `outputs`; allocates nothing. Panics on wrong lengths.
    pub fn activate_into(&self, inputs: &[f64], outputs: &mut [f64]);
    /// The same two with an InputLength / BatchLength error instead of a panic.
    pub fn try_activate(&self, inputs: &[f64]) -> Result<Vec<f64>, TyrosineError>;
    pub fn try_activate_into(&self, inputs: &[f64], outputs: &mut [f64]) -> Result<(), TyrosineError>;
}
```

The node values used during activation (the *scratch*) live in one buffer per thread,
owned by the library (`thread_local!`), resized as needed and cleared at the start of
every call. `Network` stays `Send + Sync`, activation still never touches the RNG, and
results are unchanged.

### 2.8 Errors

Changes to `TyrosineError` (codes in brackets):

- `RunNotFound` → `LineageNotFound { id }` (`lineage_not_found`).
- `RunBusy` → `LineageBusy { id }` (`lineage_busy`).
- `GenerationNotFound` and `IndividualNotFound`: field `run` → `lineage`.
- `Persistence { path, message }`: the `committed` field is removed. A persistence error
  always means nothing changed.
- Removed: `RunFinalized` (`run_finalized`), `ProjectExists` (`project_exists`).

The exhaustive code test in `error.rs` stays.

---

## 3. Files and the commit protocol

### 3.1 Layout

```text
<project>/lineages/<id>/lineage.msgpack                       static metadata and configuration
<project>/lineages/<id>/lineage.lock                          held while a Lineage is open
<project>/lineages/<id>/generations/generation-NNNNNN.msgpack evaluated generations
```

There is **no working file**. File kinds are `tyrosine.lineage` and
`tyrosine.generation`. The format version is 4 for `tyrosine.lineage` (below). For
`tyrosine.generation` it is 1, or 2 if the generation was trimmed (§7.8). Encoding is
unchanged: `lineage.msgpack` uses named fields, generation files are positional.

- `lineage.msgpack` is the old `RunFile` with `run_id` → `lineage_id` and
  `forked_from: Option<{ lineage, generation }>`, where `generation` is the last copied
  generation (§2.4 `fork_from`).
- A generation file's summary gains `best_species`, `best_id` and `best_position`.
- **Activation function** (maintainer decision, December 2026). Every hidden and output
  node applies `tanh`; it is not a setting. Version 1 of `lineage.msgpack` had it as
  `config.activation`. Version 2 has the same layout without that field; the version
  changed so that an older Tyrosine refuses the file instead of assuming its own default.
  Version 1 is no longer read (`Corrupt`), since 0.12.0.
- **Version 4** (maintainer decision, December 2026): `config` is the whole `LineageConfig`
  (§2.3), instead of the inputs, outputs, population size and seed next to a `config` with
  the rest. Versions 2 and 3 (with founders) are no longer read (`Corrupt`).

### 3.2 Commit protocol

**Every operation has exactly one write that counts, and the current generation is never
stored: it is always computed.**

- **create**: take the lock (which creates the folder), check that there is no
  `lineage.msgpack`, delete generations left over from a crash, write `lineage.msgpack` (the
  commit: the lineage now exists). The current generation is
  generation 0, created from the seed.
- **evolve**: validate the fitness, evolve the next generation in memory, then write
  generation file `k` (the commit). Only after the write succeeds does the `Lineage`
  move to generation `k + 1`. A failed write changes nothing, on disk or in memory.
- **open**: take the lock, remove stale temporary files, then: if the newest generation
  file is `L`, load it and evolve it with its saved fitness to get generation `L + 1`;
  with no generation files, create generation 0 from the seed. Evolution is
  deterministic, so this is exactly the generation that was current before.
- **fork_from(id, n)**: claim the id as in *create*, copy generation files `0..=n`, then
  write `lineage.msgpack` (the commit). Until then the folder is not a lineage and is
  invisible. The current generation is computed as in *open*.
- **Other programs** may create, fork and delete lineages in the same way, with the same
  lock (§3.4). `tyrosine-manager` does.

A crash at any point leaves either the old state or the committed one; reopening needs
no repair beyond removing temporary files.

### 3.3 Manifest

Removed in 0.12.0: `manifest.msgpack` was a cache of what the generation files say. An old one
is ignored.

### 3.4 Locking

Unchanged from Phase 6: an exclusive OS file lock on `lineage.lock` for as long as a
`Lineage` lives (`LineageBusy` if held); `LineageHistory` and `Project::lineages` never
lock.

---

## 4. Server protocol (version 5)

### 4.1 Unchanged

- Transport: local sockets via `interprocess`; `tyrosine.sock` in the runtime folder on
  Unix, `\\.\pipe\tyrosine` on Windows; `--socket <name>` overrides it.
- `--root <dir>`, default `Project::default_root()`; projects live in
  `<root>/projects/<name>/`. Clients only ever name projects (1–64 of `[A-Za-z0-9_-]`),
  never paths.
- Framing: 4-byte big-endian length, then MessagePack (`rmp_serde::to_vec_named`).
  Frames over 256 MiB are a `Protocol` error and close the connection.
- Requests on one connection are handled in order, one at a time.
- `Hello`/`Welcome` handshake, `version_mismatch` on a different version.
- `ErrorLayer`: `Transport`, `Protocol`, `Application`; every `TyrosineError` has one
  fixed code.

### 4.2 Messages

```rust
pub const PROTOCOL_VERSION: u32 = 5; // 5: the client chooses lineage ids (§7.7)

pub enum ClientMessage {
    Hello { protocol_version: u32, client_name: String },
    Request { id: u64, op: Op },
}
pub enum ServerMessage {
    Welcome { protocol_version: u32, server_version: String },
    Response { id: u64, result: Result<Reply, ErrorPayload> },
}

/// Which lineage a read operation is about.
pub enum LineageRef {
    /// The lineage open in this session (no_open_lineage if none).
    Open,
    /// Any saved lineage, read without locking (like LineageHistory).
    Saved { project: String, lineage: String },
}

pub enum Op {
    // Projects
    ListProjects,                                          // → Projects
    ListLineages { project: String },                      // → Lineages; project_not_found if missing
    LineageExists { project: String, lineage: String },    // → Exists; false if the project is missing

    // Session: at most one open lineage per connection. Opening one closes the previous one.
    CreateLineage { project: String, lineage: String, config: LineageConfig },  // → Done; creates the project if needed
    CreateTemporaryLineage { lineage: String, config: LineageConfig },  // → Done; deleted when the connection closes
    OpenLineage { project: String, lineage: String },      // → Done
    /// `changes`: settings to change, by name (§7.6); may be left out.
    ForkLineage { source: LineageRef, generation: u64, lineage: String, changes: Changes },  // → Done; opens the fork
    CloseLineage,                                          // → Done

    // The open lineage
    Current,                                               // → Generation (fitness None)
    Activate { position: u64, inputs: Vec<f64> },          // → Outputs (1 row)
    ActivateAll { inputs: Vec<f64> },                      // flat row-major → Outputs
    Evolve { fitness: Vec<f64> },                          // → Summary

    // Reading (open or saved lineage)
    Info { lineage: LineageRef },                          // → Lineage
    Generation { lineage: LineageRef, generation: u64 },   // → Generation (evaluated only)
    Genome { lineage: LineageRef, generation: u64, position: u64 }, // → Genome; the current
                                                           //   generation's number is allowed for Open
    Ancestry { lineage: LineageRef, individual: u64, generations_back: Option<u64> }, // → Ancestry
    Descendants { lineage: LineageRef, individual: u64 },  // → Descendants
}

pub enum Reply {
    Done,
    Exists(bool),
    Projects(Vec<String>),
    Lineages(Vec<LineageSummary>),
    Lineage(LineageSummary),
    /// Flat, row-major: `rows` rows of num_outputs values.
    Outputs { rows: u64, values: Vec<f64> },
    Generation(GenerationInfo),
    Summary(SummaryInfo),
    Genome(GenomeView),
    Ancestry(Ancestry),
    Descendants(Vec<IndividualId>),
}

/// GenerationSummary without the network (the client fetches the genome if it wants it).
/// Also used inside GenerationInfo on the wire.
pub struct SummaryInfo {
    pub generation: u64,
    pub best_fitness: f64,
    pub mean_fitness: f64,
    pub num_species: u64,
    pub best_species: u64,
    pub best_id: u64,
    pub best_position: u64,
}

pub struct ErrorPayload {
    pub layer: ErrorLayer,
    pub code: String,
    pub message: String,
}
```

Notes:

- On the wire, `GenerationInfo.summary` is a `SummaryInfo` (the protocol module defines
  its own wire form of `GenerationInfo` if needed); no networks are ever sent.
  **Activation stays on the server**: a client activating networks itself could round
  floats differently and break determinism across languages.
- Genomes are only sent by `Genome`, one at a time.
- `ListLineages`, `Info { Saved }`, `Generation`, `Genome`, `Ancestry` and `Descendants`
  on a saved lineage never lock and never create anything; a missing project is
  `project_not_found`.
- `ForkLineage { source: Saved { .. } }` creates the fork in that project.
  `ForkLineage { source: Open }` creates it in the open lineage's project (for a
  temporary lineage, in the same temporary project).
- When a connection drops, its lineage is closed; its temporary project, if any, is
  deleted. A second session opening the same lineage gets `lineage_busy`.
- New protocol error code: `no_open_lineage` (was `no_open_run`).
- `CreateLineage` and `CreateTemporaryLineage` refuse a `config` with a name that is not a
  setting (`invalid_config`).
- A session has one temporary project, made by its first `CreateTemporaryLineage` and
  shared by its later temporary lineages and their forks; it is deleted when the session
  ends. A `CreateTemporaryLineage` that fails leaves no project behind. A server that is
  killed leaves its sessions' temporary projects behind; the next `Project::temporary`
  in any process deletes them (below, §2.2).
- `Ancestry.ancestors` is the one map on the wire with non-string keys (individual IDs,
  unsigned integers). Clients must accept integer map keys (Python's `msgpack`:
  `strict_map_key=False`).

### 4.3 Acceptance

- One test per `Op`, comparing the reply with the same call made on the library.
- Handshake, version mismatch, oversized frame, an operation without `Hello`,
  `lineage_busy`, `no_open_lineage`.
- A client that drops mid-lineage leaves a lineage that `OpenLineage` continues exactly
  (same next generation as if it had stayed connected).
- A temporary lineage's folder is gone after the connection closes.

---

## 5. Python client (`examples/python-server-client/tyrosine_client.py`)

Mirrors the Rust API with objects built on the operations above:

```python
with Client() as c:                                   # Hello / Welcome
    c.projects()                                      # ListProjects
    project = c.project("xor")                        # no request; just a name
    project.lineages()                                # ListLineages → list of summaries

    lineage = project.create_lineage("walker", 2, 1, **settings)  # CreateLineage
    lineage = project.lineage("walker")               # OpenLineage
    lineage = c.temporary_lineage("test", 2, 1)       # CreateTemporaryLineage

    gen = lineage.current()                           # Current
    lineage.activate(3, [1.0, 0.0])                   # Activate
    lineage.activate_all(rows)                        # ActivateAll
    summary = lineage.evolve(fitness)                 # Evolve
    summary = lineage.evolve_with(inputs, score)      # ActivateAll + Evolve
    lineage.close()                                   # CloseLineage

    history = project.inspect_lineage("walker")       # no request; LineageRef.Saved
    history.num_evaluated()                           # Info
    g = history.generation(10)                        # Generation
    best = g.best()                                   # from g.summary.best_position
    g.ranked()                                        # sorted client-side from g.individuals
    g.champions(5)                                    # the first 5 of g.ranked()
    best.genome()                                     # Genome, fetched on request
    history.ancestry(best.id, generations_back=20)    # Ancestry
    history.descendants(best.id)                      # Descendants
    fork = history.fork_from("walker-2", 10)          # ForkLineage; the session now has the fork open
```

A Python `Lineage` and `LineageHistory` share the read methods, as in Rust; the open one
sends `LineageRef.Open`. `Generation` objects hold `GenerationInfo` data; `g[i]` is the
`Individual` at position i (networks do not exist client-side).

---

## 6. Removed

- Types: `Run`, `RunConfig`, `RunId`, `RunInfo`, `RunSummary`, `GenerationRecord`, the
  old `Lineage` struct, `GenerationReport`.
- `Run::new` (in-memory runs: use `Project::temporary`), `Run::finish`,
  `Run::activate(position, …)` (use `lineage.current()[position].activate(…)`),
  `Run::individuals/individual/genome/network/species/info` (use `current()` and
  `summary()`), `Network::activate_into`'s `scratch` parameter.
- `Project::create`, `Project::open_or_create` (`open` creates), `Project::create_run`,
  `open_run`, `fork_run`, `runs`, `generations`, `generation`, `lineage(run, id)`.
- `working.msgpack`, the `finalized` state and manifest field, the `committed` flag.
- Server: `CreateProject`, `CreateRunInMemory`, `Finish`, `Individuals`, `Individual`,
  `Species`, `ListGenerations`, and every `*Run` operation (replaced as in §4.2).

---

## 7. Lineage manager additions

Approved by the maintainer and implemented in December 2026
([`GUI_ROADMAP.md`](GUI_ROADMAP.md) §3 gives the reasons). They add to §2–§5. No existing
operation changed, so the protocol version stayed 2 then. It became 3 in 0.12.0, which
moved names and notes, starting from picks (§7.3) and sharing (§7.5) out of the library and
the server into `tyrosine-manager`.

### 7.1 Deleting a lineage

```rust
impl Project {
    /// Delete a lineage for good. LineageBusy if it is open in a `Lineage` (any process).
    pub fn delete_lineage(&self, id: impl AsRef<str>) -> Result<(), TyrosineError>;
}
```

- Protocol: `DeleteLineage { project, lineage } → Done`.
- Commit protocol: take the lock and delete `lineage.msgpack` (the commit), then delete
  the rest of the folder. *Open* checks that `lineage.msgpack`
  still exists after taking the lock.
- The ID may be used again by a later lineage.

### 7.2 Creation date

```rust
// LineageSummary gains:
pub created_at: Option<u64>,   // seconds since 1970, UTC; None for older files
```

- `lineage.msgpack` gains an optional `created_at`, written by *create* and *fork*. Older
  versions ignore it, so the format version does not change for it. It never affects
  evolution.
- Names and notes are not part of the library: `tyrosine-manager` keeps them in
  `<project>/lineage_comments.txt`. (Until 0.12.0: `set_label`, `SetLabel` and
  `label.msgpack`.)

### 7.3 Lineages with founders

The library opens, evolves and forks them; `tyrosine-manager` creates them. (Until 0.12.0 the
library did: `Pick`, `LineageConfig::for_picks`, `Project::create_lineage_from`, `PickShape`,
and the operations `SuggestConfig` and `CreateLineageFrom`.)

```rust
/// Where a founder came from. Founder `i` is individual `i` of generation 0.
#[non_exhaustive]
pub struct Founder {
    pub project: String,        // the name of the project's folder; "" from a shared file
    pub lineage: LineageId,
    pub generation: u64,
    pub individual: IndividualId,
    pub fitness: f64,           // in its source; not comparable between founders
}

// LineageSummary gains: pub founders: Vec<Founder>   (empty for ordinary lineages)
```

- **File.** `lineage.msgpack` has an optional `founders`: for each founder, its `Founder`
  fields, the index of its `species` in generation 0 (no gaps), and its `genome`, already in
  the numbering of the new lineage. An innovation number must mean the same connection in all
  of them. Every version that reads version 4 knows them.
- **Opening** one with no generation files builds generation 0 from `founders` and the seed:
  the founders, unchanged, then mutated copies of each in turn. The genomes are checked
  (`Corrupt`).
- **Forks** of a founded lineage copy `founders`.

### 7.4 The default configuration

Protocol: `DefaultConfig → Config(LineageConfig)`: 1 input, 1 output, and the defaults of
`LineageConfig::new` for the rest.

### 7.5 Sharing

Only in `tyrosine-manager` since 0.12.0 (`tyrosine_manager/changes.py`). The files are the
same as before, except that `config` is a whole `LineageConfig`: kind `tyrosine.shared`,
version 2, called `*.tyrosine`.

### 7.6 Forks with other settings

Maintainer decision, December 2026.

```rust
#[non_exhaustive]
pub struct EarlierConfig {
    pub config: LineageConfig,
    /// The first generation it was no longer used for: the one forked from.
    pub before: u64,
}
```

- `fork_from_with(n, change)` evolves generation `n` with the changed configuration.
  Generations before `n` keep the one they had.
- **File.** `lineage.msgpack` (version 4) has an optional `earlier_configs`, oldest first. The
  configuration of a generation `g` is the first one there with `g < before`, otherwise
  `config`. A fork at `n` keeps the entries with `before <= n`, then adds the configuration of
  `n` with `before: n`, unless there is one with that `before`. An entry equal to what
  follows it is left out.
- `num_inputs` and `num_outputs` can't go down, and `seed` and `initial_connectivity` can't
  change, because they only affect generation 0 (`InvalidConfig`).
- A generation `g` was *made* with the first entry with `g <= before`, otherwise `config`: that
  gives its population size and the inputs and outputs of its networks. So generation `n`
  itself keeps the old ones, and its species' `offspring` add up to the new population size.
- **More inputs or outputs.** Before generation `n` is evolved, the nodes of all its genomes,
  species representatives and innovation records are renumbered, in the same order: the new
  inputs come after the old inputs, the new outputs after the old outputs, then the hidden
  nodes. Innovation numbers stay the same. The new nodes have no connections.
- If `species_compatibility_threshold` differs from that of the entry with `before: n`,
  evolving generation `n` starts from the new value, not from the threshold saved in it.
- **Server.** `Changes` is a map from setting names to values (null is off). An unknown name
  or a wrong type is `invalid_config`.

### 7.7 Chosen lineage IDs (0.13.1)

Maintainer decision, December 2026. Until 0.13.0 Tyrosine numbered lineages itself (`000001`,
`000002`, …), so a program had to keep the ID to continue its lineage. Now whoever creates or
forks a lineage chooses its ID, and Tyrosine never makes one up.

- An ID is 1–64 of `[A-Za-z0-9_-]`; for a new lineage anything else is `InvalidLineageId`
  (`invalid_lineage_id`). Lineages with numbered IDs stay as they are.
- Creating or forking to an ID that is taken is `LineageExists` (`lineage_exists`), also if that
  lineage is open or damaged. It never replaces anything.
- `lineage(id)` never creates one (`LineageNotFound`), and takes no settings.
- `lineage_exists(id)` never locks. It is `true` for a damaged lineage, and `false` for an
  impossible ID or a folder that can't be read.
- A folder without `lineage.msgpack` (left by a crash) does not take its ID.
- `tyrosine-manager` asks for the ID of the lineages it makes.

### 7.8 Trimming (0.13.2)

Maintainer decision, December 2026.

```rust
// LineageConfig gains (true by default):
pub trim_history: bool,
```

- **Default.** On (maintainer decision). As for any setting, a lineage whose file does not have it
  gets the default, so lineages from before 0.13.2 are trimmed from when they are continued. That
  leaves the generations before the last 10 at that time in full.
- **What is kept.** When `L` is the newest evaluated generation, generation `n` is kept in full if
  `n > L - 10`, or if `n` is a multiple of the largest power of 10 that is not above it, but at
  most 1000 (0 to 9, 10, 20, …, 90, 100, 200, …, 900, 1000, 2000, … without end). The others are
  *trimmed*. Readers don't rely on this schedule, so it can change.
- **File.** A trimmed generation has the same name and kind (`tyrosine.generation`), in version 2.
  Its body has every field where version 1 has it, with nil for `rng`, `innovations`, every
  `genome` and every `representative`, without `compatibility_threshold`, and with one more element
  at the end: `checksum`, the CRC-32 of the encoded `state` of the full file. Full generations stay
  in version 1, so older versions still read lineages with the setting off.
- **Reading.** All read methods and operations give the same as before. For `generation(n)` and
  `Genome`, the networks are computed again: from the last full generation before `n`, every
  generation is evolved with its saved fitness and the configuration of §7.6. If the checksum
  then differs, that is `Corrupt`. The other operations need no networks.
- **Commit protocol.** After its commit, `evolve` replaces generation `L - 10` by its trimmed form
  if it is not to be kept. That is one atomic write, and both forms mean the same, so a crash or a
  concurrent reader sees one or the other. If it fails, `evolve` still succeeds, and that file
  stays in full.
- **Forks.** The setting is about the whole lineage: a fork takes over the one of its source, not
  the one of generation `n`, unless `change` sets it. It never causes an entry in
  `earlier_configs` by itself. A fork with it on trims its copies. `fork_from` writes generation
  `n` in full; `tyrosine-manager`, which can't compute networks, may copy it trimmed.
- **Existing lineages.** `tyrosine-manager` can start trimming: it takes the lock, trims the
  files one by one, then writes `lineage.msgpack` with `trim_history` on. This is the only case in
  which `lineage.msgpack` changes after the lineage was created.
- **Server.** `Setting`, the value of a changed setting, gains `Flag(bool)`. The protocol version
  stays 5.
