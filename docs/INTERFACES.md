# Tyrosine — Interfaces for Phases 5–7

> These are the **fixed interfaces** for the remaining work in
> [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md). Implement them as written. If one
> turns out to be wrong or impossible, stop and raise it with the maintainer rather than
> changing it silently: the Rust API and the IPC protocol must stay equivalent.
>
> Already implemented, and to be built on: `Population` (`src/population.rs`), `Run`
> with create/open/evolve/finalize and crash recovery (`src/run.rs`), the file formats
> (`src/persist.rs`), and storage (`src/storage.rs`).

---

## 1. Phase 5: the `Run` API and read-only views

### 1.1 Visibility

After Phase 5, the crate's public items are exactly:

`Run`, `RunConfig`, `RunId`, `ForkOrigin`, `NeatConfig`, `Activation`,
`InitialConnectivity`, `TyrosineError`, `Network`, `NodeId`, `NodeKind`, `Innovation`,
`IndividualId`, `SpeciesId`, `Parents`, the view types in §1.3, and `History` (Phase 6;
now `Project`, see below).

`Population` becomes `pub(crate)`: applications use `Run` (with `Run::new`
when they want no files).

**Changed after Phase 8 (approved by the maintainer):** the `Persistence` enum is gone,
and saved runs live in **projects**. A project is a folder holding `runs/` and
`manifest.msgpack`: exactly what a persistence root was, so the file formats and the
layout inside it are unchanged. `Project` replaces `History` and the public
`Run::create(root, …)`, `Run::open` and `Run::fork`:

```rust
impl Project {
    pub fn create(path: impl Into<PathBuf>) -> Result<Project, TyrosineError>;         // ProjectExists if it is one
    pub fn open(path: impl Into<PathBuf>) -> Result<Project, TyrosineError>;           // ProjectNotFound unless it is one
    pub fn open_or_create(path: impl Into<PathBuf>) -> Result<Project, TyrosineError>;
    /// `<default root>/projects/<name>`; InvalidProjectName unless 1–64 of [A-Za-z0-9_-].
    pub fn default_path(name: &str) -> Result<PathBuf, TyrosineError>;
    /// The OS data folder plus `tyrosine` (see §3.1), or None without a home folder.
    pub fn default_root() -> Option<PathBuf>;
    pub fn path_in_root(root: impl AsRef<Path>, name: &str) -> Result<PathBuf, TyrosineError>;
    pub fn list_in_root(root: impl AsRef<Path>) -> Result<Vec<String>, TyrosineError>;
    pub fn path(&self) -> &Path;

    pub fn create_run(&self, config: RunConfig) -> Result<Run, TyrosineError>;
    pub fn open_run(&self, id: &str) -> Result<Run, TyrosineError>;
    pub fn fork_run(&self, source: &str, generation: u64) -> Result<Run, TyrosineError>;

    // The read-only methods of `History` in §2.1, unchanged:
    // runs, generations, generation, lineage.
}
```

`Run::new(config: RunConfig)` creates a run that is never saved and belongs to no
project. New error codes: `project_not_found`, `project_exists`,
`invalid_project_name`.

**Simplified after Phase 8 (approved by the maintainer),** to make the common case
short. Results, files and the commit protocol are unchanged.

- `Run::create_in_memory` is renamed `Run::new`, and `Run::finalize_generation` is
  renamed `Run::finish` (`Op::FinalizeGeneration` is now `Op::Finish`). The `finalized`
  field of `RunInfo` and the `run_finalized` error code keep their names.
- `RunConfig::new(num_inputs, num_outputs)` gives population 150, seed 0 and the
  default `NeatConfig`; `.population(n)`, `.seed(s)` and `.neat(n)` change them by
  chaining. The struct keeps its public fields.
- `Network::activate(&self, &[f64]) -> Vec<f64>` and `Network::activate_into(...)` panic
  on wrong lengths, like slice indexing; `Network::try_activate` returns the
  `InputLength` error instead. `Run`'s batch calls still return errors.
- `Project::named(name)` opens or creates a named project in the default location.
  `default_path`, `default_root`, `path_in_root` and `list_in_root` stay, documented as
  a separate group for tools.
- `Run::population_size()` and `Run::num_species()` were added.
- Server: `CreateRun` creates its project if there is none.
- Activation (a second round, also approved): `Run::activate` (the whole population)
  is renamed `Run::activate_all`, and `activate_flat` is `activate_all_flat`.
  `Run::activate(position, inputs)` now activates one network. `activate_subset` is
  removed. On the server, `Activate` (whole population) became `ActivateAll`, the new
  `Activate { position, inputs }` runs one network, and `ActivateSubset` is removed.
- `Run::evolve_with(score)` scores every network with a closure and evolves, returning
  a `GenerationReport` (`generation`, `best_fitness`, `mean_fitness`, `num_species`,
  `best: Network`). Its best and mean are computed exactly as in the saved summary.
  `Network::to_dot()` draws a network. The Python client has a matching
  `evolve_with(inputs, score)` built from `ActivateAll` and `Evolve`. Remove `Run::population()`. Update `examples/xor.rs`,
`examples/xor_sweep.rs`, `tests/xor.rs` and the crate-level doc example to use `Run` only.

### 1.2 New methods on `Run`

```rust
impl Run {
    /// Activate every individual once: `inputs[i]` goes to the individual at position i.
    /// `inputs.len()` must equal the population size, and every row must have
    /// `num_inputs` values. Returns one output row per individual, in the same order.
    pub fn activate_all(&self, inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, TyrosineError>;

    /// The same, with flat row-major buffers (used by the server and by
    /// performance-sensitive callers). `inputs.len() == size * num_inputs`,
    /// `outputs.len() == size * num_outputs`.
    pub fn activate_all_flat(&self, inputs: &[f64], outputs: &mut [f64]) -> Result<(), TyrosineError>;

    /// Activate one network, the individual at `position`.
    pub fn activate(&self, position: usize, inputs: &[f64]) -> Result<Vec<f64>, TyrosineError>;

    /// Score every network with `score` (called in position order), then `evolve` with
    /// the scores. Reports on the generation that was scored.
    pub fn evolve_with(&mut self, score: impl FnMut(&Network) -> f64)
        -> Result<GenerationReport, TyrosineError>;

    /// Summary of the run.
    pub fn info(&self) -> RunInfo;
    /// Every individual of the current generation, in population order.
    pub fn individuals(&self) -> Vec<IndividualView>;
    /// One individual.
    pub fn individual(&self, position: usize) -> Result<IndividualView, TyrosineError>;
    /// The genome of one individual.
    pub fn genome(&self, position: usize) -> Result<GenomeView, TyrosineError>;
    /// A standalone copy of one individual's network.
    pub fn network(&self, position: usize) -> Result<Network, TyrosineError>;
    /// The current species, oldest first.
    pub fn species(&self) -> Vec<SpeciesView>;
}
```

New error variants:
- `BatchLength { expected: usize, actual: usize }`: the number of rows is wrong.
- `InputLength`: also used for a row with the wrong length. Add a `row: Option<usize>`
  field so the caller knows which row.

Activation never touches the random generator, so activating does not affect evolution.
Activation must not allocate a new scratch buffer per individual: reuse one through
`Network::activate_into`.

### 1.3 View types

All views are plain data: `#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]`,
public fields, `#[non_exhaustive]`. They are copies, so callers cannot change the run
through them.

```rust
pub struct RunInfo {
    pub id: RunId,
    pub config: RunConfig,          // RunConfig gains Serialize/Deserialize
    pub generation: u64,
    pub num_species: usize,
    pub persistent: bool,
    pub finalized: bool,
    /// Set if the run is a fork (`Run::fork`, already implemented).
    pub forked_from: Option<ForkOrigin>,   // ForkOrigin gains Serialize/Deserialize
}

pub struct IndividualView {
    pub id: IndividualId,
    pub position: usize,
    pub parents: Parents,
    pub species_id: SpeciesId,
    /// `None` for the current generation (not yet evaluated); set in history.
    pub fitness: Option<f64>,
}

pub struct GenomeView {
    pub nodes: Vec<NodeView>,              // sorted by id
    pub connections: Vec<ConnectionView>,  // sorted by innovation
}
pub struct NodeView { pub id: NodeId, pub kind: NodeKind }
pub struct ConnectionView {
    pub innovation: Innovation,
    pub source: NodeId,
    pub target: NodeId,
    pub weight: f64,
    pub enabled: bool,
}

pub struct SpeciesView {
    pub id: SpeciesId,
    /// Population positions.
    pub members: Vec<usize>,
    pub created_generation: u64,
    pub best_fitness: Option<f64>,
    pub last_improved_generation: u64,
}

pub struct GenerationSummary {
    pub generation: u64,
    pub best_fitness: f64,
    pub mean_fitness: f64,
    pub num_species: usize,
}
```

---

## 2. Phase 6: history and the remaining persistence work

### 2.1 `History`

*Merged into `Project` after Phase 8 (see §1.1); its read methods are kept as they are
below.*

```rust
/// Read-only access to a persistence root. Never writes, so it can be used while runs
/// are active in other processes.
pub struct History { /* root */ }

impl History {
    pub fn open(root: impl Into<PathBuf>) -> Result<History, TyrosineError>;

    /// Every run under the root, by ID. Directories without `run.msgpack` are skipped:
    /// they are left over from a crash during `Run::create`.
    pub fn runs(&self) -> Result<Vec<RunSummary>, TyrosineError>;

    /// The recorded (evaluated) generation numbers of a run, ascending.
    pub fn generations(&self, run: &str) -> Result<Vec<u64>, TyrosineError>;

    /// One recorded generation.
    pub fn generation(&self, run: &str, generation: u64) -> Result<GenerationRecord, TyrosineError>;

    /// The ancestry and descendants of an individual.
    pub fn lineage(&self, run: &str, individual: IndividualId) -> Result<Lineage, TyrosineError>;
}

pub struct RunSummary {
    pub id: RunId,
    pub config: RunConfig,
    /// The newest recorded generation, if any.
    pub latest_generation: Option<u64>,
    pub forked_from: Option<ForkOrigin>,
}

pub struct GenerationRecord {
    pub summary: GenerationSummary,
    /// In population order, with `fitness` set.
    pub individuals: Vec<IndividualView>,
    /// `genomes[i]` belongs to `individuals[i]`.
    pub genomes: Vec<GenomeView>,
    pub species: Vec<SpeciesView>,
}

pub struct Lineage {
    pub individual: IndividualId,
    /// The generations in which this individual exists (more than one for elites).
    pub generations: Vec<u64>,
    /// Every ancestor, each with its parents, nearest first.
    pub ancestors: Vec<(IndividualId, Parents)>,
    /// Every individual descending from this one, in order of first appearance.
    pub descendants: Vec<IndividualId>,
}
```

New error variants: `GenerationNotFound { run: String, generation: u64 }` and
`IndividualNotFound { run: String, individual: IndividualId }`.

`lineage` scans the generation files of the run. That is acceptable for now; an index
can come later. A fork holds copies of its source's generations before the fork point, so
lineage within one run is always complete.

### 2.2 Remaining persistence items

- **Manifest** (`manifest.msgpack` at the root): a cache with one entry per run
  (`id`, `latest_generation`, `finalized`). Update it atomically after each commit.
  A missing or corrupt manifest is rebuilt from `runs/` and never causes an error.
  `History::runs` may use it, but must fall back to scanning.
- **Lock file**: `Run::create` and `Run::open` take an exclusive advisory lock on
  `runs/<id>/run.lock` (`std::fs::File::try_lock`, so the minimum Rust version is 1.89) for
  as long as the `Run` lives. If the lock is held,
  return `TyrosineError::RunBusy { id }`. `History` never locks.
- **TOML**: `NeatConfig::from_toml_str(&str) -> Result<NeatConfig, TyrosineError>` and
  `RunConfig::from_toml_file(path)`. Missing fields take their defaults (`NeatConfig`
  already has `#[serde(default)]`). Unknown fields are an error.

---

## 3. Phase 7: `tyrosine-server`

A new workspace member, `tyrosine-server`, with a binary and a `protocol` module. It calls
the `tyrosine` library and contains no NEAT logic.

### 3.1 Transport and framing

- Local sockets through the `interprocess` crate. The default name is `tyrosine.sock` in
  the user's runtime directory on Unix (`$XDG_RUNTIME_DIR`, else the temp directory), and
  `\\.\pipe\tyrosine` on Windows. `--socket <name>` overrides it.
- `--root <dir>` sets the root folder; each project is kept in `<root>/projects/<name>/`
  (changed after Phase 8, approved by the maintainer). Optional (changed after Phase 7,
  approved by the maintainer); the default is the system's application-data folder plus `tyrosine`:
  `$XDG_DATA_HOME/tyrosine` or `~/.local/share/tyrosine` on Linux and other Unix,
  `~/Library/Application Support/tyrosine` on macOS, `%LOCALAPPDATA%\tyrosine` on
  Windows. Clients cannot choose paths: they name projects, and names are 1–64 of
  `[A-Za-z0-9_-]`.
- Every frame is a 4-byte big-endian length, then that many bytes of MessagePack
  (`rmp_serde::to_vec_named`, so structs are maps with field names: easy to use from
  other languages). Frames over 256 MiB are rejected with a `Protocol`
  error, and the connection is closed.
- Requests on one connection are handled in order, one at a time.

### 3.2 Messages

```rust
pub const PROTOCOL_VERSION: u32 = 1;

pub enum ClientMessage {
    Hello { protocol_version: u32, client_name: String },
    Request { id: u64, op: Op },
}

pub enum ServerMessage {
    Welcome { protocol_version: u32, server_version: String },
    Response { id: u64, result: Result<Reply, ErrorPayload> },
}
```

The first client message must be `Hello`. If its `protocol_version` differs from the
server's, the server answers with a `Response { id: 0, result: Err(..) }` whose layer is
`Protocol` and whose code is `"version_mismatch"`, then closes the connection.

Each connection is a **session** with at most one open run.

The project operations and the `project` fields were added after Phase 8, in place,
keeping protocol version 1 (approved by the maintainer). They replace
`CreateRun { config, persistent }` and the `History*` operations.

```rust
pub enum Op {
    // Projects (no open run needed)
    CreateProject { name: String },                     // → Reply::Done; project_exists if taken
    ListProjects,                                       // → Reply::Projects (sorted names)

    // Session
    CreateRun { project: String, config: RunConfig },   // → Reply::RunId; creates the project if needed
    CreateRunInMemory { config: RunConfig },            // → Reply::RunId ("memory")
    OpenRun { project: String, id: String },            // → Reply::Done
    ForkRun { project: String, run: String, generation: u64 }, // → Reply::RunId; opens the fork
    CloseRun,                                           // → Reply::Done (does not finalize)

    // Primary workflow (needs an open run)
    ActivateAll { inputs: Vec<f64> },                   // flat, row-major → Reply::Outputs
    Activate { position: u64, inputs: Vec<f64> },       // one network → Reply::Outputs (1 row)
    Evolve { fitness: Vec<f64> },                       // → Reply::Done
    Finish { fitness: Vec<f64> },                       // → Reply::Done; the run is then closed

    // Live inspection (needs an open run)
    Info,                                               // → Reply::Info
    Individuals,                                        // → Reply::Individuals
    Individual { position: u64 },                       // → Reply::Individual
    Genome { position: u64 },                           // → Reply::Genome
    Species,                                            // → Reply::Species

    // Saved runs (no open run needed)
    ListRuns { project: String },                                   // → Reply::Runs
    ListGenerations { project: String, run: String },               // → Reply::Generations
    Generation { project: String, run: String, generation: u64 },   // → Reply::Generation
    Lineage { project: String, run: String, individual: u64 },      // → Reply::Lineage
}

pub enum Reply {
    Done,
    RunId(String),
    /// Flat, row-major; `rows` rows of `num_outputs` values.
    Outputs { rows: u64, values: Vec<f64> },
    Info(RunInfo),
    Individuals(Vec<IndividualView>),
    Individual(IndividualView),
    Genome(GenomeView),
    Species(Vec<SpeciesView>),
    Projects(Vec<String>),
    Runs(Vec<RunSummary>),
    Generations(Vec<u64>),
    Generation(GenerationRecord),
    Lineage(Lineage),
}

pub struct ErrorPayload {
    pub layer: ErrorLayer,
    /// Stable snake_case code, e.g. "fitness_length", "run_busy", "no_open_run".
    pub code: String,
    /// Human-readable, from the error's Display.
    pub message: String,
    /// Only for `persistence` errors: `TyrosineError::Persistence`'s `committed` flag.
    /// `Some(true)`: the operation took effect, do not resubmit. `Some(false)`: nothing
    /// changed. `None` (and omitted on the wire) for every other error.
    pub committed: Option<bool>,
}

pub enum ErrorLayer {
    /// The connection or framing failed.
    Transport,
    /// The message was invalid or out of place (bad frame, no Hello, unknown version,
    /// an operation that needs an open run when none is open).
    Protocol,
    /// The library returned an error (`TyrosineError`).
    Application,
}
```

Every `TyrosineError` variant maps to one fixed `code`. Add a unit test that checks
every variant has a distinct code (an exhaustive `match` with no wildcard arm).

When a connection drops, its run is closed. It is **not** finalized (REQUIREMENTS.md §3).
Because of the run lock (§2.2), a second session that opens the same run gets `run_busy`.

### 3.3 Acceptance

- One test per `Op`, comparing the reply with the same call made directly on the library.
- Handshake, version mismatch, oversized frame, an operation without `Hello`, and
  `run_busy`.
- A client that drops mid-run leaves a run that `OpenRun` continues correctly.
- `examples/python-server-client/` (moved there from `tyrosine-server/examples/python_client.py`; using the `msgpack` package) runs XOR end to end through
  the server.
