# Tyrosine — Unified Implementation Plan

> This document merges two earlier plans into one roadmap:
>
> - **[AUDIT]**: the previous `IMPLEMENTATION_PLAN.md` (commit `396b129`). It reviews the code
>   against the NEAT papers and lists bugs (B), paper deviations (D), missing features (F) and
>   suggestions (S).
> - **[REQ]**: [`REQUIREMENTS.md`](REQUIREMENTS.md) (first committed as `IMPLEMENTATION_PLAN2.md`). It is the maintainer's
>   architecture and requirements spec: a run-based workflow, determinism, MessagePack history,
>   atomic persistence, and an IPC server.
>
> Where the two disagree, **[REQ] wins**, because it is the maintainer's direction. Section 1
> lists every conflict and how it is resolved.
>
> The exact interfaces for the remaining work are in [`INTERFACES.md`](INTERFACES.md).
> [`SPECIFICATION.md`](SPECIFICATION.md) describes the code **as it was at commit
> `7caa210`**, before the rewrite. Keep it only for the paper references [P1]/[P2] and the
> history; the source code and its rustdoc now describe the current design.
>
> The file and line references in §3 point at the old code (commit `7caa210`), which has
> been rewritten. Use them to understand what the problem was, not to find code.

Item IDs: **B** bug · **D** deviation from the paper · **F** feature · **S** code quality ·
**R** requirement from [REQ]. Every ID from [AUDIT] is kept so that older references
still work. Severity: 🔴 critical · 🟠 major · 🟡 minor.

---

## 0. Where things stand

**Done**: Phases 0–7. In detail:

- Builds as a Cargo workspace. SQLite is gone. CI checks formatting, clippy (warnings are
  errors), rustdoc and the tests, and runs the tests on Linux, macOS and Windows.
- **It learns.** XOR (P = 150) is solved in 20 of 20 seeded runs within 100 generations,
  at 30.0 generations on average; the paper reports about 32. On 1200 other seeds, 100%
  solve within 100 generations.
- **It is deterministic.** One ChaCha8 stream per run. All sampling is our own code on
  raw 64-bit values, and maths functions come from `libm`. Clippy forbids `HashMap`,
  `HashSet` and the platform's float functions. A golden hash test catches any change in
  results.
- **No panics from ordinary input.** Wrong lengths and non-finite fitness return
  `TyrosineError`. Fitness may be any finite value, and selection is rank-based (§2.1).
- **Genomes can never contain cycles** (all genes, enabled or not, form an acyclic
  graph), so the old retry loop (B7) is gone.
- **Lineage:** individual IDs and parent IDs (R9).
- **Persistence core:** `Run::create`, `Run::open`, `evolve` and `finalize_generation`
  write MessagePack files atomically, finalized runs resume, and a crash at any write is
  recovered exactly (§2.6). Tests simulate a crash at every write.
- **Forking (R22):** `Run::fork` starts a new run from any recorded generation of an
  existing run. Submitting the same fitness reproduces the source exactly; different
  fitness gives a new deterministic branch (§2.6).

Items finished by the rewrite: B1–B15, D1–D14, D16–D18, R5, R6, R7, R8, R9,
R11, R12, R13 (run directories), R14, R15, R16, R3, R4, R18, R19, R20 (live run), F1, F3, F10,
F11, F13, S1, S3–S8, S11, S12.

**Phase 8:** done (see §6).

**Phase 9 (lineages): implemented, not yet committed.** The `Run` API is replaced by
projects of *lineages*, as fixed in [`INTERFACES.md`](INTERFACES.md) (rewritten for
Phase 9; the Phase 5–8 version is in git history). The golden hash is unchanged and
`tests/xor.rs` still solves 19/20. See the notes at the end of §6 Phase 9.

**One configuration type** (December 2026): `NeatConfig` was merged into `LineageConfig`, in
the API, `lineage.msgpack` (version 4) and the protocol (version 4). Mentions of `NeatConfig`
below are from before that. `excess_coefficient` and `disjoint_coefficient` (now always 1)
and `mutate_crossover_offspring` (now always on) were removed, and `elitism_min_size: 5`
became `elitism_min_species_size: 6`, which means the same. `weight_perturb_power` is now
`weight_perturb_range`, and `survival_threshold` is `survival_rate`. The
species settings (`compatibility_threshold` with its `_step` and `min_`, and
`weight_coefficient`) got `species_` in their names; the `_step` and `min_` ones
were then removed (always 0.3). `small_genome_threshold` is now
`species_normalize_min_connections`, where `None` means never instead of always.
`toggle_enable_rate` is now `connection_toggle_rate`. `population_stagnation_limit` is off by
default, because pole balancing (55 seeds) and a 6-input logic puzzle (35 seeds) went no
better with it. The best species of a generation now always reproduces, even past
`species_stagnation_limit`; that changed the golden hash (see its history in
`population.rs`). Forks can change settings (`fork_from_with`, INTERFACES §7.6).

**Python package** (December 2026, for 0.13.0): the maintainer decided to have Python bindings
after all, next to the server. `tyrosine-python/` is the PyPI package `tyrosine`, built with
maturin and PyO3. `src/lib.rs` only passes calls on and turns the plain data (the serde form
that the server also sends) into dicts; the classes that users see are in `python/tyrosine/`.
A new setting or a new field in the views must be added there too, which its tests check.

The order of work followed [REQ] §15: correctness → determinism → persistence → workflow →
API/IPC → inspection → performance.

---

## 1. How the two plans are reconciled

| Topic | [AUDIT] said | [REQ] says | Resolution |
|---|---|---|---|
| Persistence backend | SQLite schema, genomes as JSON (Phase 5, F9, S9) | Directory of MessagePack files; no JSON; replace SQLite | **[REQ].** Delete all SQLite code in Phase 0. This also resolves B1. Drop `rusqlite` and `tempfile`, and drop S9. |
| Fitness range | Shift fitnesses or require them to be non-negative (B4) | All finite values, including negative ones; selection must handle signed values | **[REQ].** New selection algorithm in §2.1 (R8), which absorbs B4 and B13. |
| Evaluation API | `pop.evaluate(closure)` / `pop.run(...)` (F8) | Tyrosine never runs the evaluation; batch activate in, fitness array back | **[REQ].** F8 is dropped. The batch API is R3/R4. The XOR example shows the loop in user code. |
| Recurrent networks | Add a stateful recurrent mode (F6, D15) | Activation is stateless | **Future goal G1** (Q3). Feed-forward only until then, documented. |
| Seedable RNG | Optional `&mut impl Rng` (F2) | Full determinism, RNG state persisted | **[REQ]**, stronger. F2 becomes R11/R12. |
| Stats access | `best_genome()`, `species_stats()` (F4) | Read-only inspection views plus history | Merged into R18/R20. |
| Errors | `TyrosineError` (F7) | Structured errors everywhere | Same goal. F7 becomes R19. |
| Private fields | S10 | §11 public/private boundary | Same goal. S10 becomes R18. |
| Other languages | Bring back pyo3 bindings (`notes.txt`) | `tyrosine-server` over IPC | **[REQ].** pyo3 is dropped. The server covers every language. (Changed in December 2026: Python also has bindings, see §0.) |
| Parallelism | Rayon evaluation | Allowed only if results stay deterministic | Only *activation* is parallelised (it is pure). Reproduction stays sequential (§2.5). |

All other [AUDIT] items (B2–B15, D1–D18, F1, F3, F5, F10–F13, S1–S8, S11, S12) do not
conflict with [REQ] and are kept.

---

## 2. Design decisions (answers to [REQ] §14)

These are recommendations made during planning. Anything marked **Q** needs the
maintainer's decision and is collected in §5.

### 2.1 Selection with signed fitness (R8; [REQ] §14.1, absorbs B4, B13)

Every evolution step does the following:

1. **Validate.** The array length must equal P, and every value must be finite. Otherwise
   return `Err`.
2. **Order within each species** by raw fitness, descending, using `f64::total_cmp`. Ties go
   to the lower population position, so the order is total and deterministic. Survival
   (`survival_threshold`), elitism, and choosing the fitter parent all use this order. Raw
   fitness is also what stagnation tracking compares (D8).
3. **Turn fitness into a rank score** `s_i > 0` (Q2, decided: rank only, nothing to
   configure). Sort all P values, give tied values their average rank, and set
   `s_i = rank_i / P` (worst = 1/P, best = 1). This works with negative values, and it gives
   the same result when fitness is shifted or scaled. If every value is equal, every score
   is equal. The deliberate trade-off is that *how much* better one network is than
   another is ignored. The selection pressure stays the same throughout the run, and one
   outstanding individual cannot take over the population. Raw fitness is still recorded
   in history and used for stagnation and elitism.
4. **Fitness sharing.** Each species' share is `A_k = mean(s_i, i ∈ k)`. This is equivalent
   to P1 eq. 2; see `SPECIFICATION.md` §3.6. Stagnant species (D8) get `A_k = 0`, except
   that if that would leave no species, the best one is kept.
5. **Apportion offspring** with the largest-remainder (Hamilton) method:
   `q_k = P · A_k / ΣA`. Each species first gets `⌊q_k⌋` slots. The remaining slots go to
   the species with the largest fractional parts. Ties go to the larger `A_k`, then to the
   lower species id. This guarantees `Σ = P`, with no underflow and no random
   leftover slots.

Edge cases: all-equal and all-zero fitness give every species an equal share. A single
species gets all P slots.

### 2.2 MessagePack schemas and versioning ([REQ] §14.2)

- Use `rmp-serde`. All persistence types live in `persist::body::*` and are separate from the
  in-memory `Genome`, `Species` and `Population` types (R15). They are converted with
  `From`/`TryFrom`.
- Every file begins with an envelope: `{ kind: "tyrosine.generation" | …, format_version:
  u16, tyrosine_version: String }`, followed by the body.
- Encoding: `manifest` and `run` are encoded as **maps**, so they are readable with generic
  tools and tolerate added fields. `working` and `generation-*` are encoded as **arrays**
  (positional): this keeps them compact and avoids repeating field names, as [REQ] §8 asks.
  Genes are tuples, e.g. `(innov, in, out, weight, enabled)` and `(id, kind)`.
- Migration: a reader accepts every `format_version` up to its own and upgrades old data
  through a chain of functions (`v1 → v2 → …`). Writing always uses the newest version.
  A version newer than the reader returns `Err(UnsupportedFormatVersion)`.
- Configuration is set in code or sent to the server. (The library also read TOML files
  until December 2026; see "Dependency changes" in §6.) The full config is copied into `run.msgpack`, so later
  changes to the defaults cannot alter an existing run.

### 2.3 IPC framing and protocol ([REQ] §14.3)

- Transport: local sockets from the `interprocess` crate (Unix domain sockets / Windows
  named pipes). One connection is persistent and carries many requests.
- Framing: a 4-byte big-endian length prefix, then one MessagePack message. There is a
  maximum frame size; larger frames are rejected.
- Handshake: the client sends `Hello { protocol_version, client_name }`. The server answers
  `Welcome { protocol_version, server_version, capabilities }` or a `ProtocolError`.
- Messages: `Request { id: u64, op: Op }` and
  `Response { id, result: Ok(Value) | Err(ErrorPayload) }`.
  `ErrorPayload { layer: Transport | Protocol | Application, code, message, details }`
  keeps transport errors distinct from application errors, as [REQ] requires. At first,
  each connection handles one request at a time (no pipelining).
- The variants of `Op` mirror the public Rust API one-to-one (R17). Batch activation sends
  a **flat `f64` array** plus a row count rather than an array of arrays.
- The protocol has its own version number, separate from the persistence `format_version`.

### 2.4 Sessions and multiple runs in the server ([REQ] §14.4)

- The server keeps a registry `RunId → Arc<Mutex<Run>>`. A session opens a run and holds it
  exclusively. A second session that tries to open the same run gets `RunBusy`.
  Read-only history queries do not need exclusive access.
- A lock file in each run directory (advisory lock, `std::fs::File::try_lock`) also prevents two
  *processes* from writing the same run.
- If a session disconnects without finalizing, the run is only closed. Its
  `working.msgpack` is already up to date on disk, so the run can be reopened and continued.
  This meets [REQ] §3: finalizing must be explicit.

### 2.5 RNG and deterministic execution ([REQ] §14.5, R11, R12)

- Use one `rand_chacha::ChaCha8Rng` per run, seeded from the run seed by our own
  SplitMix64 expansion. It is owned by the `Population` and passed as `&mut` to every
  operation that uses randomness. Its exact position (key, stream, word position) is saved
  in the working and generation files.
- All sampling (`src/rng.rs`) is our own code on top of raw `next_u64` values: uniform
  floats, chances, and indices by 64-bit rejection sampling. Do **not** use `rand`'s or
  `rand_distr`'s distributions: `rand_distr::Normal` calls the platform's `exp`/`ln`, and
  `rand` may change its algorithms between releases. Only `rand_chacha` is a dependency,
  pinned exactly. A change to it is a **determinism break**: the golden test (§4) catches
  it, and it must be noted in the CHANGELOG.
- `libm` is pinned exactly too: a bug fix there could change the last bit of `exp` or
  `tanh`.
- How likely are results to change? The ChaCha8 algorithm is a fixed published cipher, so
  practically never from there; our sampling code only when we change it; `libm` rarely,
  and only on a deliberate version bump. The realistic source is a deliberate change to
  our own evolution logic (for example S2 in Phase 8). Every such change shows up in the
  golden test, so it can never happen silently.
- Use fixed-width integers (`u32`, `u64`) for anything stored or hashed, never `usize`.
- The golden test hashes the state with SHA-256, never with Rust's `DefaultHasher`, which
  may change between compiler versions.
- No iteration over `std::collections::HashMap` or `HashSet` may affect a result. Use
  `BTreeMap`/`BTreeSet`, or a `Vec`, wherever iteration order matters. Enforce this with
  `clippy::disallowed_types` and an explicit `#[allow]` at the few places that only do
  lookups.
- Speciation iterates species in a stable order, oldest first (D3), and no longer shuffles
  `phenotypes` (`species.rs:56`). The order of the new population is defined by
  `(species id, offspring slot)`.
- Reproduction stays **sequential**. Assigning innovation numbers depends on order, and
  reproduction costs little next to evaluation. Only batch activation and the scoring in
  `evolve_with_parallel` may run in parallel (rayon). Activation is a pure
  function of the genome and the input, and outputs are written by position, so the result does not depend on the thread count.
- Floating point: results must be **bit-identical on every operating system** (Q4,
  decided). Every sum is taken in genome (innovation) order, with no parallel reductions.
  Use the `libm` crate for `exp`/`tanh` and every other transcendental function, because the
  platform's own maths library may differ in the last bit. Never use `mul_add` or
  fast-math. Only IEEE-754 basic operations (`+ − × ÷ sqrt`) and `libm` are allowed in code
  that affects results. CI runs the golden test on Linux, macOS and Windows.
- What determinism covers: identical genomes, species, IDs, lineage and fitness records.
  Only the run ID is excluded (Q5, decided). No timestamps are stored anywhere.

### 2.6 Transactions and crash recovery ([REQ] §14.6, R16) — implemented

Implemented in `src/lineage.rs` (Phase 9; before it, `src/run.rs`); its module
documentation is the reference.

Each generation file holds the population **exactly as it was evaluated**, including the
random generator's position and every counter, together with the submitted fitness. Since
evolution is deterministic, the next generation can always be recomputed from the newest
generation file. That gives one rule:

**The newest generation file is the commit point.** If generation `L` is the newest, the
current generation is `L + 1`. It is read from `working.msgpack` if that file holds
`L + 1`, and recomputed from generation file `L` otherwise.

- `evolve(fitness)`: validate, compute the next generation without changing anything,
  write generation file `k` (**commit**), switch to the new generation, then write
  `working.msgpack` for `k + 1`.
  - If anything fails before the commit, the error says `committed: false` and nothing
    changed.
  - If only the working file fails, the error says `committed: true`. The run has moved
    on, and the working file is rebuilt on the next `evolve` or `open`.
- `finalize_generation(fitness)`: write generation file `k` (commit), then delete
  `working.msgpack`, and end the session. **Finalized runs can always be resumed**:
  `Run::open` recomputes `k + 1` from generation file `k`.
- `Run::open` also handles every crash state with the same rule. With no generation file,
  the current generation is `working.msgpack`, or, if that is missing too, generation 0
  recreated from the seed.
- A crash between claiming a run directory and writing `run.msgpack` leaves an empty
  directory. It is not a run: listings must skip directories without `run.msgpack`.

Atomic writes: write `.<name>.tmp-<pid>-<n>` in the same directory, `sync_all`, `rename`
over the target, then `fsync` the directory (Unix). `Run::open` removes leftover temporary
files.

Runs from `Run::create_in_memory` (first `Persistence::InMemory`) write nothing and have no history.

**Forking** (`Run::fork(root, source, generation)`, R22). Because every generation file is
a complete snapshot, any recorded generation can be the start of a new run:

- The fork gets a new run ID. Its current generation is the source's generation `k`
  exactly as it was before evaluation. Submitting the same fitness as the source
  reproduces the source's generation `k + 1`; different fitness gives a new branch, just
  as deterministic.
- Generation files `0..k` are copied (byte for byte), so the fork's history and lineage
  are complete on their own, even if the source is deleted later.
- `run.msgpack` records `forked_from: { run, generation }`. Older run files without the
  field read as "not a fork".
- `run.msgpack` is written **last**: a crash part-way through a fork leaves a directory
  without `run.msgpack`, which is not a run. The source run is never modified.

### 2.7 Contents of generation files ([REQ] §14.7) — implemented

Each generation file is a **complete, self-contained snapshot** (`persist::body::GenerationFile`):

- the submitted fitness array and summary statistics (best, mean, number of species);
- the full population state as evaluated: generation number, random generator position,
  innovation records, counters, stagnation records;
- one record per individual, in population order: `id`, `parents`, `species_id`, genome;
- one record per species: `id`, representative genome, member positions,
  `created_generation`, `best_fitness`, `last_improved_generation`.

### 2.8 Public inspection types ([REQ] §14.8, R18, R20)

Public types:
- `Run`: the handle for a live run.
- `History`: read-only access to a persistence root.
- `RunConfig`, `NeatConfig`, `RunInfo`.
- `IndividualView { id, position, parents, species_id, fitness: Option<f64> }`.
- `GenomeView { nodes: Vec<(NodeId, NodeKind)>, connections: Vec<ConnectionView> }`.
- `SpeciesView`, `GenerationSummary`, `TyrosineError`.
- `Network`: a compiled, owned, standalone phenotype with `activate(&[f64])`. It lets users
  take a champion out of the run and use it on its own.

Kept private: `Genome`, `Phenotype`, `Species`, `GlobalInnovator`, the counters, the index
cache, the distance function, and the selection and persistence internals.

### 2.9 Performance of the phenotype ([REQ] §14.9)

Yes, it needs rework. `activate` builds a `HashMap` on every call (`phenotype.rs:94-110`),
and until B11 is fixed it also prints with `dbg!` for every node. F11 compiles each
phenotype once into dense arrays: a node value buffer, plus, for each non-input node in
topological order, a `(start, len)` range into a flat list of `(src_idx, weight)` pairs.
Batch activation then loops over the population, optionally in parallel.

### 2.10 Testing ([REQ] §14.10)

See §4.

---

## 3. Work-item catalogue

### 3.1 Bugs

| ID | Sev | Location | Problem | Fix | Phase |
|---|---|---|---|---|---|
| B0 | 🔴 | `Cargo.toml` | `edition = "2026"` broke the build | **Fixed** by the maintainer (back to 2024) | — |
| B1 | 🔴 | `population.rs:13-16` | The placeholder SQL makes every constructor panic | **Delete the SQLite code** (it is replaced by Phase 6) | 0 |
| B2 | 🔴 | `species.rs:183-188` | When no genes match, `W̄ = 100`, so δ ≥ 40 even between two identical empty genomes | Use `W̄ = 0` when nothing matches. Test that `δ(g, g) = 0` | 3 |
| B3 | 🟠 | `genome.rs:174-186` | `choose_mut(..).unwrap()` panics if every connection is disabled | Return early when there are no candidates | 1 |
| B4 | 🟠 | `population.rs:218-223` | All-zero fitness gives NaN; negative fitness makes the slot total exceed P, so `P − total` underflows | Replaced by the R8 algorithm (§2.1) | 1 |
| B5 | 🟠 | `population.rs:174,201` | `partial_cmp(..).unwrap_or(Less)` is not a total order; `sort_by` may panic | Validate inputs, then sort with `total_cmp` | 1 |
| B6 | 🟠 | `genome.rs:279` | The output-range check uses `< num_outputs` instead of `< num_inputs + num_outputs` | Add `is_input`/`is_output`/`is_hidden` helpers; S1 later makes them typed | 1 |
| B7 | 🟠 | `phenotype.rs:14-27` | `from_mutation` retries until the genome is acyclic, which can loop forever | Make add-connection acyclic by construction (B8), add a cycle check in crossover, cap retries, and fall back to a clone of the fit parent | 3 |
| B8 | 🟠 | `genome.rs:252-286` | Pairs are normalised to `low → high`, so `hidden → output` links can never be created | Build directed candidates; the target is never an input or the bias; reject pairs where `dst` can already reach `src` | 3 |
| B9 | 🟠 | `genome.rs:190-213` | New node ids are local to each genome (`max + 1`), so innovations collide or fail to match | Population-wide split map `split_innov → (node_id, innov_in, innov_out)` and a global node counter, both in the working state | 3 |
| B10 | 🟡 | `genome.rs:233` | Add-node overwrites the disabled gene's weight with 1.0 | Delete the line | 3 |
| B11 | 🟡 | `phenotype.rs:137` | `dbg!` runs on every activation | Delete it | 0 |
| B12 | 🟡 | `lib.rs` | Template `add`; tests without assertions; `assert!(false)`; `todo!()` | Delete `add`; tests are rewritten in each phase | 0 |
| B13 | 🟡 | `population.rs:227` | Leftover slots are handed out randomly by `distribute_evenly` | Hamilton apportionment (§2.1) | 1 |
| B14 | 🟡 | `species.rs:105` | The champion is kept for every species | Keep it only for species with more than `elitism_min_size` members (D9) | 4 |
| B15 | 🟡 | `species.rs:121-127` | The fitter parent is decided by index; equal fitness is not detected | Pass the fitnesses in; the tie rule comes from D4 | 4 |

### 3.2 Deviations from the paper

| ID | Sev | Topic | Change | Phase |
|---|---|---|---|---|
| D1 | 🔴 | Initial population | Fully connect bias and inputs to outputs, with shared innovation numbers `0..k` and random weights. `initial_connectivity: Full / None / Partial(p)` | 3 |
| D2 | 🟠 | Distance N | Use `N = max(len₁, len₂)`, and optionally `N = 1` below 20 genes (P2) | 3 |
| D3 | 🟠 | Speciation order | Place each genome in the first compatible species, oldest first, without shuffling (also required by R11) | 2 |
| D4 | 🟠 | Crossover with equal fitness | Inherit disjoint and excess genes from both parents | 4 |
| D5 | 🟠 | Disabled genes in crossover | If either parent has the gene disabled, the child has it disabled with probability 0.75 (the cycle check from B7 still applies) | 4 |
| D6 | 🟠 | Add-node weights | Use in→new = 1.0 and new→out = the old weight (the current code has them swapped) | 3 |
| D7 | 🟠 | New-link weight | Draw it from the random distribution instead of using 1.0 | 3 |
| D8 | 🟠 | Stagnation | A species that has not improved for 15 generations gets no offspring. If the population has not improved for 20, only the top 2 species reproduce (F3). Since December 2026 the best species always reproduces, and the second limit is off by default | 4 |
| D9 | 🟡 | Elitism | Only species with more than 5 members keep their champion (configurable) | 4 |
| D10 | 🟠 | Kinds of reproduction | 25% of offspring by mutation only; interspecies mating 0.001 | 4 |
| D11 | 🟡 | Mutating crossover children | Make it configurable | 4 |
| D12 | 🟡 | Weight mutation | Use the paper's defaults (80% per genome; 90% perturb, 10% replace), set in config | 4 |
| D13 | 🟡 | Structural rates | Node 0.03, link 0.05 for P = 150, set in config | 4 |
| D14 | 🟡 | Activation function | `Activation::{SteepSigmoid (default), Tanh, ReLU, Identity}`, computed with `libm` (Q4). **Replaced, December 2026 (maintainer):** `tanh` for every hidden and output node, not a setting | 4 |
| D15 | 🟠 | Recurrence | Future goal G1 (Q3). Until then, document that networks are feed-forward only | G1 |
| D16 | 🟡 | Enable-toggle mutation | Keep it as an extension with a low default rate and a cycle check | 4 |
| D17 | 🟡 | Survival fraction | Config field `survival_threshold`, default 0.2 | 4 |
| D18 | 🟡 | Typed nodes | Covered by S1 | 3 |

### 3.3 Requirements from [REQ]

| ID | [REQ] § | Requirement | Phase |
|---|---|---|---|
| R1 | 2 | Cargo workspace: crates `tyrosine` and `tyrosine-server` (no client crate) | 0 (workspace), 7 (server) |
| R2 | 3 | `Run::create(RunConfig { population_size, num_inputs, num_outputs, neat, seed, storage })`. Generation 0 is the initial random population | 5 |
| R3 | 3 | Batch activation with no indices: input *i* produces output *i*, and the population order stays fixed for the whole generation | 5 |
| R4 | 3 | Partial-batch activation for a subset of population positions | 5 |
| R5 | 3 | Stateless activation; the input size is validated and a wrong size returns `Err` | 1 (validation), 5 |
| R6 | 3, 9 | `evolve(fitnesses)`: validate → record → evolve → advance → persist, atomic as seen by the caller (§2.6) | 5 (in memory), 6 (on disk) |
| R7 | 3 | `finalize_generation(fitnesses)`; finalization is always explicit, never triggered by a disconnect | 5, 6 |
| R8 | 4 | Selection that works with signed fitness, with every edge case defined (§2.1) | 1 |
| R9 | 5 | Unique individual IDs within a run and parent IDs (0, 1 or 2). Elites, copied unchanged, keep their ID; every offspring gets a new one (Q1) | 5 |
| R10 | 5 | Species IDs stay consistent within a run (already true; persist the counter) | 6 |
| R11 | 6 | Full determinism (§2.5) | 2 |
| R12 | 6 | The run seed is stored in `run.msgpack`; the RNG state is stored in `working.msgpack` | 6 |
| R13 | 7 | Directory layout `root/manifest.msgpack`, `runs/<id>/{run,working}.msgpack`, `generations/generation-NNNNNN.msgpack`; the root is configurable | 6 |
| R14 | 8 | MessagePack with an explicit format version and migrations; TOML for human-written config (removed from the library later) | 6 |
| R15 | 8 | Persistence types separate from the internal types | 6 |
| R16 | 9 | Atomic writes, a transactional `evolve`, crash recovery (§2.6) | 6 |
| R17 | 10 | IPC server exposing the full public API; handshake and structured errors (§2.3, §2.4) | 7 |
| R18 | 11 | Public/private boundary; read-only views (§2.8); private fields (absorbs S10) | 5 |
| R19 | 12 | Structured `TyrosineError`, with no panics or assertions in public paths (absorbs F7) | 1 (begun), 5 (done) |
| R20 | 11 | Inspection: run metadata, generation history, individuals, genomes, species, and lineage in both directions (absorbs F4) | 5 (live run), 6 (history) |
| R21 | 2 | A GUI for browsing runs, as a *future* application. Its only requirement for now is that the history data be enough to support it | — |
| R22 | — | Fork a run from any recorded generation (maintainer request, after [REQ] was written) | done; server `ForkRun` in 7 |

### 3.4 Features and code quality (kept from [AUDIT])

| ID | Item | Phase |
|---|---|---|
| F1 | `NeatConfig` holding every hyper-parameter: serde, validated, defaults from the paper. Replaces the `const`s | 2 |
| F3 | Stagnation tracking (D8) | 4 |
| F5 | Dynamic compatibility threshold aiming for a target species count (optional) | 8 (done, opt-in) |
| F10 | `examples/xor.rs` (and later pole balancing), using only the public `Run` API | 3, 5 |
| F11 | Compiled phenotype / `Network` (§2.9) | 5 |
| F12 | Graphviz DOT export of a `GenomeView` | 8 (done) |
| F13 | CI: `fmt --check`, `clippy -D warnings`, tests, docs | 0 |
| S1 | `NodeGene { id, kind: NodeKind }` and the helpers `inputs()`/`outputs()`/`hidden()` | 3 |
| S2 | Store existing links in a `BTreeSet` and sample random directed pairs instead of listing every candidate | 5 |
| S3 | `index_cache` becomes a `Vec` | 5 |
| S4 | Take slices instead of `&mut Vec` / `&Vec` | 5 |
| S5 | Remove the dead `append(spec.members)` in `evolve` and make ownership clear | 5 |
| S6 | Simplify the dead `already_processed` check in Kahn's algorithm (the code is replaced by F11) | 5 |
| S7 | Append new genes instead of re-sorting after every mutation | 5 |
| S8 | Rename `PERTUBATION` to `PERTURBATION` (gone once F1 lands) | 2 |
| S11 | Remove the `why a btree set` TODOs; `BTreeSet` is the right choice | 2 |
| S12 | Keep only one README, referenced with `readme = "../README.md"` | 0 |

Dropped: **F2** (replaced by R11), **F4** (R20), **F6** (moved to future goal G1), **F7** (R19),
**F8** (conflicts with [REQ]), **F9** (R13–R16), **S9** (SQLite is removed),
**S10** (R18).

---

## 4. Test strategy

| Layer | Tests |
|---|---|
| Unit: genome | Crossover with equal and unequal parents. The 75% disable rule, checked statistically with a fixed seed. Add-node keeps the graph acyclic and reuses the split map. Add-connection never targets an input and never creates a cycle. |
| Unit: distance | `δ(g, g) = 0`, including for empty genomes. Hand-computed E/D/W̄ for the parents in P1 fig. 3 (innovs {1,2,3,4,5,8} and {1,2,3,4,5,6,7,9,10}). |
| Unit: selection | All-equal, all-zero, all-negative and mixed fitness; NaN, ±∞ and wrong length return `Err`; Σ slots = P always (property test); a single species; stagnant species. |
| Population invariants | Size = P for 50 generations; species count stays bounded; IDs are unique; parent IDs exist in the previous generation. |
| **Determinism (golden)** | Run in CI on Linux, macOS and Windows (Q4). (a) Two in-process runs with the same seed and the same fitness sequence produce byte-identical serialized states for 50 generations. (b) A committed fixture: a hash of the generation-50 state for a fixed seed and a fitness function given as a closed formula. If it changes, the change was a determinism break and must be intentional. (c) Activation outputs are identical with 1 thread and with N threads. |
| Persistence | Round-trip every DTO. Reading an older `format_version` works once v2 exists. A newer version returns `Err`. |
| Atomicity and recovery | A `Storage` trait with a fault-injecting test implementation that fails at each step of §2.6. After every injected failure, reopening gives a consistent state, and a run that resumes after recovery matches an uninterrupted one byte for byte. Stale temp files are cleaned up. |
| Server | Handshake, a version mismatch, each `Op` against the same call on the library, `RunBusy`, and a disconnect that does *not* finalize. |
| **XOR integration** | Solved within 100 generations in at least 90% of 20 seeded runs (P2 reports about 32 generations on average at P = 150). This is the main regression test. |

Use `proptest` for the property tests. Since every test is seeded, any failure can be
reproduced.

---

## 5. Maintainer decisions and open questions

- **Q1 Lineage and mutation. Decided.** NEAT never mutates a surviving individual in
  place, so that wording was removed from [REQ] §5. Elites are copied unchanged and keep
  their ID. Offspring produced by mutation alone get a new ID with one parent. Crossover
  offspring get a new ID with two parents. An ID therefore always identifies one
  unchanging genome.
- **Q2 Fitness normalization. Decided: rank-based only** (§2.1). The papers assume
  non-negative fitness and use it raw. Neither the papers nor later practice give a
  strong reason to prefer magnitude-based scaling. Rank scoring is the standard robust
  choice for signed values. If the Phase 3 XOR test fails because of it, revisit this
  decision.
- **Q3 Recurrent networks. Decided: future goal (G1, §6).** NEAT allows recurrent
  links, and P1's main benchmark (double pole balancing without velocities) depends on them.
  Until G1, activation stays stateless and feed-forward.
- **Q4 Cross-platform floats. Decided:** results are identical on every operating system
  (§2.5).
- **Q5 Scope of determinism. Decided:** no timestamps are stored. The creation timestamp
  was removed from [REQ] §7. The run ID is the only value outside the guarantee.
- **Q6 In-memory runs. Decided:** in-memory runs (`Run::create_in_memory`, first `Persistence::InMemory`) are supported. It writes
  nothing and has no history.
- **Q7 Edition 2026. Resolved:** the maintainer set it back to 2024.
- **Q8 Finalizing. Decided:** finalizing ends a session, not a run. Finalized runs can
  always be resumed (§2.6).
- **Q9 License. Decided: MPL-2.0** (switched from "GPL-2.0 OR GPL-3.0"). Changes to
  Tyrosine's own files must stay open; programs that use Tyrosine can have any license.
  No other contributor's code remains in the tree (Lexuan's and Nauxe's commits only
  touched files that were deleted before the switch). The mascot is Nauxe's artwork and
  is not covered by the MPL. Every Rust source file carries the MPL notice (Exhibit A);
  add it to new files too.

---

## 6. Phased roadmap

Phases land as small commits. Each phase's acceptance criteria must hold before the next
one starts. Every commit must keep CI green: formatting, clippy with warnings as errors,
rustdoc, and all tests in release mode.

### Phases 0–3 — done
Build and clean-up, no panics, determinism, and XOR learning. See §0.

### Phase 4: Paper fidelity — done
D4, D5, D8 + F3, D9, D10, D11, D12–D14, D16, D17 are implemented and configurable in
`NeatConfig`. Unit tests cover species stagnation (including the exact limit and the
"last species always reproduces" rule), population stagnation (top two species, counter
restart), `mutate_only_rate`, `interspecies_mating_rate` and `mutate_crossover_offspring`.
The weight parameters `weight_init_range` (2.0), `weight_perturb_power` (3.0) and
`weight_limit` (5.0) are not given by the papers. They were tuned on XOR and are documented
that way.

### Phase 5: Run API and read-only views — done
`INTERFACES.md` §1 is implemented: batch (`activate`), flat (`activate_flat`) and subset
(`activate_subset`) activation, the view types (`views.rs`), the inspection methods, and
the final public/private boundary. `Population` is private (a `compile_fail` doctest
checks this), `missing_docs` is enforced, and `examples/xor.rs`, `examples/xor_sweep.rs`,
`tests/xor.rs` and the crate doc example use `Run` only. `tests/api.rs` tests the public API
with public items only. Results are unchanged: the golden hash and the XOR sweep (194/200)
are the same as before.

`GenerationSummary` is defined and exported but not used yet; Phase 6 (`History`) uses it.

### Phase 6: History and the rest of persistence — done
Implemented as in [`INTERFACES.md`](INTERFACES.md) §2: `History` (`history.rs`), the
manifest cache (`manifest.rs`), the run lock (`RunBusy`) and TOML configuration
(`NeatConfig::from_toml_str`, `RunConfig::from_toml_str` and `from_toml_file`). Tests:
`tests/history.rs` (real directory), unit tests in `history.rs` (`MemStorage`, including a
check that `History` never writes), `tests/toml_config.rs`, and lock and manifest tests in
`run.rs` and `storage.rs`.

Choices made while implementing, none of which change a public interface:

- **The lock uses `std::fs::File::try_lock`** (stable since Rust 1.89, so the crate now
  declares `rust-version = "1.89"`) instead of the `fs4` crate first planned. The behaviour
  is the same (non-blocking, released when the `Run` is dropped or the process dies), with
  one dependency less. The maintainer approved this and `INTERFACES.md` §2.2 now says so.
- **`History` always reads the directories** and never uses the manifest, so a stale
  manifest can never be shown. The manifest is for external tools. It is updated after
  every commit (best effort), and rebuilt when missing or unreadable.
- `Run::create`, `open` and `fork` lock the run; opening a run that is already open
  returns `RunBusy`, so a test or program must drop the first `Run` before reopening.
  Forking a busy run is allowed, because the source is only read.
- `History::runs` skips directories without `run.msgpack` but returns an error for a run
  whose `run.msgpack` is damaged, so damage is not hidden.
- `History::lineage` only sees recorded generations: an individual of the current
  generation is `IndividualNotFound` until it has been evaluated.
- Species in a `GenerationRecord` include that generation's fitness in `best_fitness`,
  as the next generation's species do.
- TOML (removed later, see "Dependency changes" below): unknown settings are rejected by comparing against the field names of
  `NeatConfig`, not with `deny_unknown_fields`, so reading saved runs is unchanged. TOML
  integers are signed 64-bit, so the largest seed a TOML file can hold is 2^63 − 1.

### Phase 7: `tyrosine-server` — done
Implemented as in [`INTERFACES.md`](INTERFACES.md) §3, as the workspace member
`tyrosine-server` (library with `protocol`, `server` and `socket` modules, plus the binary).
Tests: `tyrosine-server/tests/server.rs` (real sockets; one test per `Op`, each compared
with the same calls made directly on the library), the protocol unit tests, and
`examples/python-server-client/` (first `tyrosine-server/examples/python_client.py`), which CI runs on Linux and macOS (XOR through the server is
solved in the same generation as through the library: results are identical).

Choices made while implementing, none of which change a public interface:

- **`TyrosineError::code()`** lives in the library, because `TyrosineError` is
  `#[non_exhaustive]` and only the defining crate may match it without a wildcard arm. The
  server maps errors through it. A unit test checks that every variant has its own code.
- **Run IDs are validated in the library** (`RunNotFound` unless the ID is 1–64 ASCII
  letters, digits, `-` or `_`), and `DirStorage` refuses any path component that could
  leave the root. Without this, a client could send `OpenRun { id: "../x" }` and make the
  server open, lock and repair a directory outside its root; `tests/run_ids.rs` covers it.
- The Unix socket file is created with mode `0600`, so other users cannot connect. A
  stale socket file from a crashed server is replaced, but a socket that answers is never
  taken over (the second server refuses to start).
- `CloseRun` with no run open succeeds (it is idempotent); other operations that need a
  run return `no_open_run`.
- A client that reconnects straight after a dropped connection can see `run_busy` for a
  moment, until the server notices the drop. Retry briefly (the tests do).
- A message that cannot be decoded gets a `bad_message` error with `id` 0 and the session
  continues; an oversized frame (`frame_too_large`) or a missing/incompatible `Hello`
  closes the connection.
- **Windows is not verified yet.** Named pipes go through `interprocess`, and the server
  integration tests are written to run over them in CI's Windows job, but this has only
  been run on Linux so far. The pipe path of the Python client is untested and is not
  part of CI.

**`ErrorPayload.committed`** (added after Phase 7, approved by the maintainer): an
optional flag carrying `TyrosineError::Persistence`'s `committed`, so a client knows
whether a failed `Evolve` or `FinalizeGeneration` took effect and must not be resubmitted.
It is omitted for other errors, and payloads without it still decode, so the protocol
version stays 1.

### Phase 8: Extras and performance — done
- **F12** Graphviz DOT export: `GenomeView::to_dot()` (done in Phase 5).
- **Parallel batch activation** behind the `parallel` feature (rayon; always on
  since 0.12.0, see "Dependency changes" below). Only the pure
  activation is parallel; every length and position check runs sequentially first, so
  errors and outputs are identical for any thread count (`tests/parallel.rs`, determinism
  test (c): 1, 2, 3, 8 and 32 threads, bit-identical). Opt-in because rayon's overhead is
  larger than the work on tiny populations (the XOR test takes about twice as long with
  it). It pays off for big populations or networks (see the numbers below).
- **criterion benchmarks** (`cargo bench`, `benches/neat.rs`; removed later, see
  "Dependency changes" below): evolving one generation,
  activating the whole population, creating a run.
- **S2** faster add-connection sampling, in two parts:
  1. The ancestor search for the cycle check is now linear in the genome (one pass to
     build an incoming-edge table, then a depth-first search over node positions). It
     returns exactly what the old search did, so results are unchanged (golden hash
     identical).
  2. `add_connection` first tries up to 12 random (source, target) pairs, and builds the
     full candidate list only if all fail. The first valid draw is uniform over the valid
     pairs, so the distribution is the same (tests: `add_connection_is_uniform_over_the_valid_pairs`,
     `add_connection_in_a_nearly_complete_genome_uses_the_full_list`; I checked that the
     uniformity test fails for a deliberately biased sampler). The random numbers consumed
     differ, so the **golden hash changed** (`acda935a…` → `e369a41d…`, history noted next
     to the constant). XOR rate on 1000 seeds (2000..3000, 100 generations): 93.6% before,
     94.7% after, median generation 42 both times; on seeds 200..400 it is 96.5% (reference
     97%), and `tests/xor.rs` still solves 19/20.
- **Pole-balancing example** (`examples/pole.rs`): double pole *with* velocities, six
  inputs and one output (force), feed-forward, only the `Run` API, all carts in lockstep
  through `activate_flat`. Uses `libm` for the physics. It solved 10 of 10 seeds within 100
  generations (generation 14 to 86) with 0 to 4 hidden nodes. Its `tests` module checks the
  physics (the long pole falls at the rate `cosh(ωt)` predicts). The paper's harder variant
  without velocities needs recurrence (G1).
- **F5 dynamic compatibility threshold** (opt-in, approved by the maintainer). New
  `NeatConfig` settings: `target_species: Option<u32>` (default `None`, which keeps the
  fixed threshold of [P1]), `compatibility_threshold_step` (0.3) and
  `min_compatibility_threshold` (0.3). After every speciation, including generation 0,
  the threshold moves up one step if there are more species than the target and down
  one step (not below the minimum) if there are fewer. It is used for the next
  speciation.
  - The current threshold is saved as a new **last** field of `PopulationState`, and only
    when a target is set. Generation files encode that struct positionally, so older
    files (one element shorter) still load, with no `format_version` bump, and
    fixed-threshold files are byte-identical to before. A build without F5 cannot read a
    generation file from a run *with* a target.
  - Golden hash and XOR results unchanged (the default is off).
  - Tests: the count settles near the target from a far too low and a far too high
    start, every step follows the rule, the floor holds, the threshold survives
    save/load (also through real files with `Run::open`), and both tests fail if the
    saved value is ignored.
  - `RunInfo` does not show the current threshold; adding it would change
    `INTERFACES.md`.

**Benchmarks** (16-thread Linux machine, release, one generation; `default` is the stock
configuration, `large genomes` has add-node 0.3 and add-connection 0.5):

| | before S2 | after S2 |
|---|---|---|
| evolve, default, 150 | 0.33 ms | 0.31 ms |
| evolve, default, 1000 | 2.25 ms | 2.29 ms |
| evolve, large genomes, 150 (about 75–100 connections) | 6.9 ms | 1.4 ms |
| evolve, large genomes, 1000 (about 70–80 connections) | 32 ms | 9.9 ms |

| activate the whole population | sequential | `parallel` |
|---|---|---|
| default, 150 | 17 µs | 21 µs |
| large genomes, 150 | 60 µs | 31 µs |
| default, 1000 | 103 µs | 30 µs |
| large genomes, 1000 | 440 µs | 71 µs |

With stock settings, genomes stay small and S2 changes little; it matters when genomes
grow. (The large-genomes runs also grow different genomes after S2 because the random
numbers differ, so the connection counts are not exactly equal.)

### Dependency changes (December 2026) — done
Decided by the maintainer:
- **`toml` removed**, and with it `NeatConfig::from_toml_str`, `LineageConfig::from_toml_str`
  and `LineageConfig::from_toml_file`. The lineage manager still saves and loads its
  settings as TOML, with Python's standard library.
- **`criterion` and `benches/neat.rs` removed.** The numbers above came from them; to
  measure again, restore the file from git history.
- **Names and notes moved to `tyrosine-manager`**, in a text file per project
  (`lineage_comments.txt`) that people can edit. The library does not know about it.
- **`tyrosine-manager` works only on the files**, without the server. Starting a lineage from
  chosen individuals, and sharing, moved there from the library and the server. The library
  still opens such lineages. Before the Rust code was removed, 156 lineages made by both were
  compared: they were identical.
- **The manifest removed** (`manifest.msgpack`): reading the newest generation file of each
  lineage is fast enough.
- **DOT export moved to `tyrosine-manager`** (`to_dot` removed from `Network` and
  `GenomeView`), and lineages from before `tanh` was the only activation function
  (`lineage.msgpack` version 1) are no longer read.
- **`thiserror` removed.** `error.rs` writes the messages itself; they are unchanged.
- **The `parallel` feature removed; parallel activation is always on.** `rayon` is now a
  normal dependency. It costs a few microseconds per batch for small populations. Scoring
  on several threads is a separate method, `Lineage::evolve_with_parallel`.

### Release preparation (after Phase 8) — done
- **User documentation**: `docs/USER_GUIDE.md` (library, server, where runs are saved and
  how to manage them, the full protocol and error codes). The README links to it.
- **Example projects** in `examples/` (outside the workspace): `rust-library`,
  `python-server-client` (replaces `tyrosine-server/examples/python_client.py`, with a
  reusable `tyrosine_client.py`) and `rust-server-client`. All three solve XOR with seed
  1 in generation 53. CI's `examples` job runs them on Linux, macOS and Windows (the
  Python client on Windows may fail without failing the build until it has passed once).
- **macOS fix**: macOS cannot set a socket's mode through its file descriptor, so the
  server failed to start there. The mode is now set on the path right after binding
  (Linux still sets it atomically); a test checks it is 0600 on every Unix.
- **crates.io**: both crates pass `cargo publish --workspace --dry-run`, with docs.rs
  building all features.
- **Projects** (approved by the maintainer; [`INTERFACES.md`](INTERFACES.md) §1.1 and
  §3.2). A project is a folder of runs, what a persistence root was, so files on disk
  are unchanged and old roots open as projects. `Project` (`project.rs`) replaces
  `History`, the `Persistence` enum and the public `Run::create/open/fork`: projects are
  opened by path (`create`, `open`, `open_or_create`) or by name in Tyrosine's default
  location (`Project::default_path`). The server keeps named projects in
  `<root>/projects/<name>/`, its default root moved into the library
  (`Project::default_root`), and the protocol gained project operations in place
  (version 1). Project names are checked, so clients still cannot reach paths outside
  the root.
- **Simpler interface** (approved by the maintainer; [`INTERFACES.md`](INTERFACES.md)
  §1.1): `RunConfig::new(2, 1).population_size(150).seed(1)`, `Run::new` (was
  `create_in_memory`), `Run::finish` (was `finalize_generation`), `Project::named`,
  `Network::activate` returning outputs directly (`try_activate` for the `Result`),
  `CreateRun` on the server creating its project, `Run::evolve_with` (score each
  network with a closure, get a `GenerationReport`), and `activate_all` /
  `activate(position, …)` replacing `activate` / `activate_subset` (also on the
  server). Results are unchanged.

### Phase 9: Lineages

Replaces the `Run` API with the lineage API in [`INTERFACES.md`](INTERFACES.md) (designed
with the maintainer, December 2026). Nothing has been released, so there is no migration:
old files, the old API and protocol version 1 are dropped.

**Supersedes in [`REQUIREMENTS.md`](REQUIREMENTS.md)** (approved by the maintainer):
- the explicit `finalize_generation` operation and the rule that finalizing must be
  requested before disconnecting (§3, lines on "Generation finalization"): there is no
  finalize; every `evolve` is saved and disconnecting is always safe;
- `working.msgpack` and "persists the new unevaluated working population" (the
  persistence sections): the current generation is never stored, it is recomputed from
  the newest generation file (or the seed) when a lineage is opened. The determinism
  requirement that made this possible is unchanged.

**Rule for the whole phase: evolution does not change.** The golden hash in
`src/population.rs` must stay exactly the same in every step, and `tests/xor.rs` must still
solve 19/20. If either changes, something other than the API changed: find it.

Steps, each its own commit with CI green:

1. **Persistence core** (`run.rs` → `lineage.rs`, `persist.rs`, `manifest.rs`):
   - rename run → lineage in files, folders, kinds and ids (§3.1);
   - remove `working.msgpack`: `open` always recomputes from the newest generation file
     or the seed; `create` writes only `lineage.msgpack`; `fork` copies then writes
     `lineage.msgpack` last;
   - remove `finish`, the `finalized` state and the `committed` flag (§3.2);
   - `fork_from(n)` copies generations `0..=n` (the old `fork(g)` was "current is g");
   - generation summary gains `best_species`, `best_id`, `best_position`; manifest entry
     becomes `{ id, num_evaluated, best_fitness, best_species }`;
   - errors per §2.8.

   Acceptance: the crash-at-every-write test still recovers exactly (now with fewer
   writes); a reopened lineage's current generation is identical to the one before
   closing; `fork_from(n)` then the same fitness reproduces the source exactly, and
   different fitness branches deterministically; a persistence error leaves the
   `Lineage` unchanged in memory and on disk.
2. **Species statistics** (`population.rs`): a pure function returning, for an evaluated
   generation, each species' `mean_fitness`, `share` (mean rank score before stagnation)
   and `offspring` (after stagnation and apportioning), sharing code with `evolved` so
   they cannot disagree. `best_species` = highest share, ties to the oldest species.
   Acceptance: `offspring` equals the number of next-generation individuals whose
   parents came from that species, for every generation of a 50-generation run; golden
   hash unchanged; the function never touches the RNG.
3. **`Generation`, `Individual`, `Lineage`, `LineageHistory`, `Project`** (§2.2–2.5).
   `current()` returns `&Generation`, so the lineage keeps one alongside its
   population; share networks and genomes (for example `Arc`) rather than deep-copying
   them every generation. `LineageHistory::num_evaluated` reads the folder each call.
   `Project::temporary` deletes its folder when the last handle is dropped (shared
   ownership between the project and its lineages). Acceptance: tests for every method;
   a `LineageHistory` sees `num_evaluated` grow while a `Lineage` in another thread
   evolves; `inspect_lineage` works while the lineage is locked; `evolve` benchmarks
   (`benches/neat.rs`) within noise of Phase 8.
4. **Ancestry** (§2.6): `ancestry`, `ancestry_within`, `descendants`. Individual ids
   increase from generation to generation, so the birth generation of an id can be found
   by binary search over generation files instead of a full scan. Acceptance: on a
   hand-checked small run, `ancestors` and `in_generation` match a brute-force walk;
   every ancestor appears once; `ancestry_within(id, n)` equals `ancestry(id)` restricted
   to the window, and reads only the files in it.
5. **Activation scratch** (§2.7): one `thread_local!` buffer; `activate_into(inputs,
   outputs)`; `try_activate_into`. Acceptance: outputs bit-identical to Phase 8 for every
   network of a 50-generation run; activation benchmarks not slower, sequential and
   `parallel`.
6. **Server, protocol version 2** (§4): the operations, `LineageRef`, temporary
   lineages per connection. Acceptance: §4.3.
7. **Clients, examples, docs**: the Python client (§5), `examples/rust-server-client`,
   `examples/rust-library`, `examples/xor.rs`, `xor_sweep.rs`, `pole.rs`,
   `tests/xor.rs`, the crate docs, `README.md` and `docs/USER_GUIDE.md` (including the
   files-on-disk section). Update `CLAUDE.md`'s pointers (`run.rs` → `lineage.rs`).
   Acceptance: CI's `examples` job solves XOR in all three examples; with seed 1 they
   still solve it in generation 53.

**Notes from implementing Phase 9** (all seven steps were done together, in one
change):
- Small additions to the interface, recorded in `INTERFACES.md`: `Ancestry.parents`, the
  exported `Networks` iterator, the session's shared temporary project, and integer map
  keys on the wire (`Ancestry.ancestors`).
- Temporary projects write without flushing to disk (`DirStorage::temporary`); writes
  are still atomic. They are named `tyrosine-temp-<pid>-<n>` in the system's temporary
  folder, and hold an OS lock on `temporary.lock` while in use. The first
  `Project::temporary` in a process deletes folders whose lock is free and that are at
  least a minute old, so a killed server or program leaves nothing behind for long.
- `Project::open` creates a missing project, so tools that scan folders must not call it
  on folders that may be in the middle of being deleted (the server tests read lineage
  files directly for that reason).

### Future goals (after Phase 8)
- **G1 Recurrent networks** (Q3, absorbs F6 and D15). An opt-in
  `NetworkMode::Recurrent` in `NeatConfig`, with the default staying `FeedForward`:
  - add-connection may create cycles, and crossover needs no cycle check;
  - activation becomes one time step that reads the previous step's node values;
  - each individual keeps its node state inside the run, with `reset_state()` and
    `reset_state_subset(positions)` calls, also exposed over IPC.

  This loosens [REQ] §3's "activation is stateless" for recurrent runs only, so update
  `REQUIREMENTS.md` when G1 is scheduled. Determinism is unaffected, because state updates
  happen in a fixed order. Acceptance: a double pole balancing *without* velocities example
  that reproduces P1's setting.
- **G2 Lineage browser GUI** (R21). It is a separate Python application that reads
  a project's files directly and makes changes through the server, in
  `tyrosine-manager/`. Scheduled before G1. Done (December 2026): the design is in
  [`GUI_ROADMAP.md`](GUI_ROADMAP.md).
- **G3 Investigate HyperNEAT.** Research only: decide whether it is a good addition to
  Tyrosine; nothing is committed to yet. HyperNEAT uses NEAT to evolve a small network (a
  *connective CPPN*) that takes the coordinates of two nodes and returns the weight between
  them, so large networks with regular, geometric structure come from a small genome.
  - Original paper: J. Gauci & K. O. Stanley, *Generating Large-Scale Neural Networks
    Through Discovering Geometric Regularities*, GECCO 2007.
    <https://gpbib.pmacs.upenn.edu/gecco2007/docs/p997.pdf>
  - Extended journal version: K. O. Stanley, D. B. D'Ambrosio & J. Gauci, *A
    Hypercube-Based Encoding for Evolving Large-Scale Neural Networks*, Artificial Life
    15(2), 185–212, 2009. <https://doi.org/10.1162/artl.2009.15.2.15202>

  Questions to answer: which tasks of our users would benefit; whether it belongs in the
  core library or in a layer on top of it; how to support CPPNs, which mix several
  activation functions while Tyrosine uses only tanh; how users would describe the node
  layout (the *substrate*); and what it would change in the file formats, the server
  protocol and determinism. Outcome: a written recommendation to implement it or not.
- **G4 Trim a lineage** (maintainer request, December 2026). Every generation is kept in full,
  which adds up: 150 networks with 42 inputs and 7 outputs take about 0.7 MB per generation, so
  10 000 generations are about 7 GB. Add an option to keep only some of them.

  What to keep, as the maintainer suggested (the details are open):
  - the first 10 generations, then every 10th until 100, every 100th until 1000, and so on;
  - every significant development, for example a new best fitness or a new species. Fitness that
    depends on the opponents, as in self-play, can't be compared between generations, so a new
    best fitness is not enough there; the program may have to mark generations itself;
  - always the newest evaluated generation, which the current one is computed from.

  To design first:
  - Deleting files outright breaks what reads every generation: `ancestry`, `descendants`,
    `generation(n)`, forks (which copy `0..=n`) and the plots in `tyrosine-manager`. An
    alternative is to keep a small record of each trimmed generation: its fitness values and
    summary. Evolution is deterministic, so any generation can then be computed again from the
    nearest earlier one that is kept. That is slower, and needs a Tyrosine version that evolves
    in the same way.
  - Trim when asked, automatically while evolving, or both.
  - The commit protocol: a crash while trimming must leave a lineage that works, and so must
    readers that are open at the time.
  - It changes the file format, so `tyrosine-manager` and the server have to follow.

---

## 7. Handoff notes

- Read the module documentation in `tyrosine/src/` first; the invariants are written there
  (especially `genome.rs` and `lineage.rs`).
- The two main regression tests are `tests/xor.rs` and `golden_fixture` in
  `src/population.rs`. Any change to the golden hash must be intentional and explained in
  the commit message.
- Determinism is broken easily: iterating a hash map, an RNG not passed in explicitly, a
  platform float function, a parallel reduction, or a bump of `rand_chacha`. The clippy
  configuration (`clippy.toml`) blocks the common cases.
- Genome invariant 3 (no cycles over *all* genes, enabled or not) is what makes
  feed-forward networks safe. Anything that adds a gene must keep it; see
  `Genome::crossover` for the pattern.
- Don't "fix" fitness sharing: the species share is the mean rank score, which is P1 eq. 2
  applied to rank scores (§2.1).
- Where P1 is silent, the values come from P2 and are labelled as such. Check them against
  the original paper before treating them as authoritative.
- Don't commit build artifacts or scratch files. `.gitignore` covers `**/target`.
