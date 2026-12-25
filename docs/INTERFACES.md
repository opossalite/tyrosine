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
pub type LineageId = String;        // generated: "000001", "000002", …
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
`Network`, `NodeId`, `NodeKind`, `Innovation`, `NeatConfig`,
`InitialConnectivity`, `TyrosineError`, and since §7 `Pick` and `Founder`.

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
    /// Create a lineage with a new generated id, and open it.
    pub fn create_lineage(&self, config: LineageConfig) -> Result<Lineage, TyrosineError>;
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

`lineages()` must report what is on disk. It may take `best_fitness` and `best_species`
from the manifest (§3.3) only when the manifest entry's `num_evaluated` matches the
generation files it lists; otherwise it reads the newest generation file's summary.

### 2.3 `LineageConfig`

`RunConfig` renamed; otherwise unchanged:

```rust
pub struct LineageConfig {
    pub num_inputs: usize,
    pub num_outputs: usize,
    pub population_size: usize,
    pub seed: u64,
    pub neat: NeatConfig,
}
impl LineageConfig {
    pub fn new(num_inputs: usize, num_outputs: usize) -> LineageConfig; // population 150, seed 0
    pub fn population(self, n: usize) -> LineageConfig;
    pub fn seed(self, seed: u64) -> LineageConfig;
    pub fn neat(self, neat: NeatConfig) -> LineageConfig;
    pub fn from_toml_str(text: &str) -> Result<LineageConfig, TyrosineError>;
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<LineageConfig, TyrosineError>;
}
```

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
pub fn num_evaluated(&self) -> Result<u64, TyrosineError>;   // Lineage: never fails
pub fn summary(&self) -> Result<LineageSummary, TyrosineError>;
/// An evaluated generation, read from disk. GenerationNotFound unless n < num_evaluated.
pub fn generation(&self, n: u64) -> Result<Generation, TyrosineError>;
/// The ancestors of an individual, through every evaluated generation.
pub fn ancestry(&self, id: IndividualId) -> Result<Ancestry, TyrosineError>;
/// The same, limited to ancestors alive in the `generations_back` generations before
/// the individual's first generation. Reads only those generation files.
pub fn ancestry_within(&self, id: IndividualId, generations_back: u64)
    -> Result<Ancestry, TyrosineError>;
/// Every evaluated individual descending from `id`, in order of first appearance.
pub fn descendants(&self, id: IndividualId) -> Result<Vec<IndividualId>, TyrosineError>;
/// A new lineage (new id, opened and locked) whose history is generations 0..=n of this
/// one, copied. Its current generation is n + 1. GenerationNotFound unless
/// n < num_evaluated. The source is not changed and need not be unlocked.
pub fn fork_from(&self, n: u64) -> Result<Lineage, TyrosineError>;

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
}
```

- Dropping a `Lineage` releases its lock. There is nothing to "finish": every `evolve`
  is already saved, and the current generation is recomputed when the lineage is opened
  again.
- `evolve` errors leave the lineage exactly as it was (no `committed` flag, §3.2).
- `Lineage::generation(num_evaluated - 1)` may be served from memory (the generation just
  evaluated); that is an implementation choice and gives the same result as reading it.
- With the `parallel` feature, `activate_all*` and `evolve_with`'s activation may run in
  parallel; `score` is still called in position order on one thread.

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
    pub fn to_dot(&self) -> String;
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
- New: `UnsupportedActivation { id, activation }` (`unsupported_activation`): the lineage
  was evolved with another activation function than `tanh` (§3.1).

The exhaustive code test in `error.rs` stays.

---

## 3. Files and the commit protocol

### 3.1 Layout

```text
<project>/manifest.msgpack                                    cache, rebuildable
<project>/lineages/<id>/lineage.msgpack                       static metadata and configuration
<project>/lineages/<id>/label.msgpack                         name and notes, if set (§7.2)
<project>/lineages/<id>/lineage.lock                          held while a Lineage is open
<project>/lineages/<id>/generations/generation-NNNNNN.msgpack evaluated generations
```

There is **no working file**. File kinds are `tyrosine.lineage`, `tyrosine.generation`
and `tyrosine.manifest`. The format version is 2 for `tyrosine.lineage` (below) and 1 for
the others; a lineage with founders has version 3 (§7.3). Encoding is
unchanged: `lineage.msgpack` and the manifest use named fields, generation files are
positional.

- `lineage.msgpack` is the old `RunFile` with `run_id` → `lineage_id` and
  `forked_from: Option<{ lineage, generation }>`, where `generation` is the last copied
  generation (§2.4 `fork_from`).
- A generation file's summary gains `best_species`, `best_id` and `best_position`.
- **Activation function** (maintainer decision, December 2026). Every hidden and output
  node applies `tanh`; it is not a setting. Version 1 of `lineage.msgpack` had it as
  `config.activation`. Version 2 has the same layout without that field; the version
  changed so that an older Tyrosine refuses the file instead of assuming its own default.
  A version 1 lineage opens (to evolve or to read) only if its `activation` is `Tanh`;
  otherwise `UnsupportedActivation`. `Project::lineages` still lists it.

### 3.2 Commit protocol

**Every operation has exactly one write that counts, and the current generation is never
stored: it is always computed.**

- **create**: claim a new id (create its folder), take the lock, write
  `lineage.msgpack` (the commit: the lineage now exists). The current generation is
  generation 0, created from the seed.
- **evolve**: validate the fitness, evolve the next generation in memory, then write
  generation file `k` (the commit). Only after the write succeeds does the `Lineage`
  move to generation `k + 1`. A failed write changes nothing, on disk or in memory.
- **open**: take the lock, remove stale temporary files, then: if the newest generation
  file is `L`, load it and evolve it with its saved fitness to get generation `L + 1`;
  with no generation files, create generation 0 from the seed. Evolution is
  deterministic, so this is exactly the generation that was current before.
- **fork_from(n)**: claim a new id, take its lock, copy generation files `0..=n`, then
  write `lineage.msgpack` (the commit). Until then the folder is not a lineage and is
  invisible. The current generation is computed as in *open*.
- **The manifest** is updated after each commit, best effort, and never causes an error.

A crash at any point leaves either the old state or the committed one; reopening needs
no repair beyond removing temporary files.

### 3.3 Manifest

```rust
struct ManifestEntry {
    id: String,
    num_evaluated: u64,
    best_fitness: Option<f64>,
    best_species: Option<u64>,
}
```

Sorted by id, rebuilt from `lineages/` whenever missing or unreadable. The `finalized`
and `latest_generation` fields are gone.

### 3.4 Locking and TOML

Unchanged from Phase 6: an exclusive OS file lock on `lineage.lock` for as long as a
`Lineage` lives (`LineageBusy` if held); `LineageHistory` and `Project::lineages` never
lock. `LineageConfig::from_toml_*`: missing fields take their defaults, unknown fields
are an error.

---

## 4. Server protocol (version 2)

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
pub const PROTOCOL_VERSION: u32 = 2;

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

    // Session: at most one open lineage per connection. Opening one closes the previous one.
    CreateLineage { project: String, config: LineageConfig },  // → LineageId; creates the project if needed
    CreateTemporaryLineage { config: LineageConfig },      // → LineageId; deleted when the connection closes
    OpenLineage { project: String, lineage: String },      // → Done
    ForkLineage { source: LineageRef, generation: u64 },   // → LineageId; opens the fork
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
    LineageId(String),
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
  setting, at either level (`invalid_config`), like the TOML readers.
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

    lineage = project.create_lineage(2, 1, population=150, seed=0, neat=None)  # CreateLineage
    lineage = project.lineage("000001")               # OpenLineage
    lineage = c.temporary_lineage(2, 1)               # CreateTemporaryLineage

    gen = lineage.current()                           # Current
    lineage.activate(3, [1.0, 0.0])                   # Activate
    lineage.activate_all(rows)                        # ActivateAll
    summary = lineage.evolve(fitness)                 # Evolve
    summary = lineage.evolve_with(inputs, score)      # ActivateAll + Evolve
    lineage.close()                                   # CloseLineage

    history = project.inspect_lineage("000001")       # no request; LineageRef.Saved
    history.num_evaluated()                           # Info
    g = history.generation(10)                        # Generation
    best = g.best()                                   # from g.summary.best_position
    g.ranked()                                        # sorted client-side from g.individuals
    g.champions(5)                                    # the first 5 of g.ranked()
    best.genome()                                     # Genome, fetched on request
    history.ancestry(best.id, generations_back=20)    # Ancestry
    history.descendants(best.id)                      # Descendants
    fork = history.fork_from(10)                      # ForkLineage; the session now has the fork open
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
operation changes, so the protocol version stays 2. The Python client has a method for each
operation: `docs/USER_GUIDE.md` §3.3.

### 7.1 Deleting a lineage

```rust
impl Project {
    /// Delete a lineage for good. LineageBusy if it is open in a `Lineage` (any process).
    pub fn delete_lineage(&self, id: impl AsRef<str>) -> Result<(), TyrosineError>;
}
```

- Protocol: `DeleteLineage { project, lineage } → Done`.
- Commit protocol: take the lock and delete `lineage.msgpack` (the commit), then delete
  the rest of the folder and update the manifest. *Open* checks that `lineage.msgpack`
  still exists after taking the lock.
- The ID may be used again by a later lineage.

### 7.2 Creation date, name and notes

```rust
// LineageSummary gains:
pub created_at: Option<u64>,   // seconds since 1970, UTC; None for older files
pub name: String,              // "" if not set
pub notes: String,             // "" if not set

impl Project {
    /// Set a lineage's name and notes. Works while it is being evolved.
    pub fn set_label(&self, id: impl AsRef<str>, name: &str, notes: &str)
        -> Result<(), TyrosineError>;
}
```

- Protocol: `SetLabel { project, lineage, name, notes } → Done`.
- `lineage.msgpack` gains an optional `created_at`, written by *create* and *fork*. Older
  versions ignore it, so the format version does not change for it. It never affects
  evolution.
- `lineages/<id>/label.msgpack` (kind `tyrosine.label`, version 1, named fields) holds
  `name` and `notes`. Missing means both are empty.

### 7.3 Cherry-picked lineages

```rust
/// An evaluated individual to found a new lineage with, from any project.
pub struct Pick<'a> {
    pub source: &'a LineageHistory,
    pub generation: u64,
    pub individual: IndividualId,
}

impl LineageConfig {
    /// Suggested settings: the smallest allowed inputs and outputs, and the population
    /// size and compatibility threshold described in GUI_ROADMAP.md, W2. Every other
    /// NEAT setting is the default, and the seed is 0.
    pub fn for_picks(picks: &[Pick<'_>]) -> Result<LineageConfig, TyrosineError>;
}

impl Project {
    /// Create a lineage founded by `picks`, and open it. Its generation 0 is not
    /// evaluated yet.
    pub fn create_lineage_from(
        &self,
        config: LineageConfig,
        picks: &[Pick<'_>],
    ) -> Result<Lineage, TyrosineError>;
}

/// Where a founder came from. Founder `i` is individual `i` of generation 0.
#[non_exhaustive]
pub struct Founder {
    pub project: String,        // the name of the project's folder
    pub lineage: LineageId,
    pub generation: u64,
    pub individual: IndividualId,
    pub fitness: f64,           // in its source; not comparable between founders
}

// LineageSummary gains: pub founders: Vec<Founder>   (empty for ordinary lineages)
```

- **Errors.** New: `PickShape { pick, num_inputs, num_outputs }`, code `pick_shape`, when
  `config` has fewer inputs or outputs than a pick. Existing ones cover the rest:
  `InvalidConfig` (no picks, or a population smaller than the number of picks),
  `GenerationNotFound`, and `IndividualNotFound` (not in that generation).
- **Protocol.** Two new operations; nothing existing changes, so the version stays 2:
  - `SuggestConfig { picks } → Config(LineageConfig)`
  - `CreateLineageFrom { project, config, picks } → LineageId`; opens the lineage

  A pick is `{ project, lineage, generation, individual }`. Lineage summaries gain
  `founders`.
- **File.** `lineage.msgpack` gains an optional `founders`: for each founder, its
  `Founder` fields and its renumbered genome. These files are written with
  `format_version` 3, and ordinary lineages keep version 2. Otherwise an older Tyrosine
  would ignore the unknown field and silently start from random networks; this way it
  refuses with `UnsupportedFormat`.
- **Commit protocol.** Creating is unchanged: `lineage.msgpack` is the one write that
  counts. *Open* with no generation files builds generation 0 from `founders` and the
  seed if there are founders, and from the seed alone if not.
- **Forks** of a founded lineage copy `founders`, so the founder view works for them too.

### 7.4 The default configuration

Protocol: `DefaultConfig → Config(LineageConfig)`: 1 input, 1 output, and the defaults of
`LineageConfig::new` for the rest.

### 7.5 Sharing

```rust
impl Lineage /* and LineageHistory */ {
    /// An evaluated generation as a file to give to someone else.
    pub fn share_generation(&self, n: u64) -> Result<Vec<u8>, TyrosineError>;
    /// One individual of generation `n`.
    pub fn share_individual(&self, n: u64, id: IndividualId) -> Result<Vec<u8>, TyrosineError>;
}

impl Project {
    /// Create a lineage from a shared file, and open it.
    pub fn import(&self, data: &[u8]) -> Result<Lineage, TyrosineError>;
    /// The same with other settings than those in the file.
    pub fn import_with(&self, data: &[u8], config: LineageConfig)
        -> Result<Lineage, TyrosineError>;
}

impl LineageConfig {
    /// The settings in a shared file.
    pub fn from_shared(data: &[u8]) -> Result<LineageConfig, TyrosineError>;
}
```

- **Protocol.** `Share { lineage: LineageRef, generation, individual: Option } →
  Shared(bytes)`, `SharedConfig { data } → Config(LineageConfig)`, and `Import { project,
  data, config: Option } → LineageId`, which opens the lineage. Bytes are MessagePack
  `bin`. Clients read and write the file themselves: they never send paths.
- **File.** Kind `tyrosine.shared`, version 1, named fields; files are called
  `*.tyrosine`. It holds `num_inputs`, `num_outputs`, `population_size`, `seed`, `config`,
  the `lineage` and `generation` it came from, and `individuals`: for each its `id`,
  `fitness`, `species` (an index, the oldest species first) and `genome`. For a whole
  generation they are in population order. Nothing else about the sender is in it.
- **Import** makes a founded lineage (§7.3). Its founders are the shared individuals, with
  an empty `project`. Those that shared a species found one species together. So a shared
  generation gets the same individuals at the same positions in the same species, not
  evaluated, with new species records. With one individual, or a larger population, the
  rest is mutated copies.
- **Checks.** Sizes that would use up the memory are refused before anything is allocated
  (`InvalidConfig`), and every genome is validated (`Corrupt`).
