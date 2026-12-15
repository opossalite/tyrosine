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

**Done** (branch `core-phases-0-3`): Phases 0–3, most of Phase 4, and the core of
Phase 6. In detail:

- Builds as a Cargo workspace. SQLite is gone. CI checks formatting, clippy (warnings are
  errors), rustdoc and the tests, and runs the tests on Linux, macOS and Windows.
- **It learns.** XOR (P = 150) is solved in 19 of 20 seeded runs within 100 generations,
  at 33.8 generations on average; the paper reports about 32. On 200 other seeds, 97%
  solve within 100 generations and 100% within 300.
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

Items finished by the rewrite: B1–B15, D1–D10, D12–D14, D16–D18, R5, R6, R7, R8, R9,
R11, R12, R13 (run directories), R14, R15, R16, R19 (for the current API), F1, F3, F10,
F11, F13, S1, S3–S8, S11, S12.

**Left for Phases 4–8:** see §6. The interfaces are fixed in [`INTERFACES.md`](INTERFACES.md).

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
| Other languages | Bring back pyo3 bindings (`notes.txt`) | `tyrosine-server` over IPC | **[REQ].** pyo3 is dropped. The server covers every language. |
| Parallelism | Optional rayon evaluation | Allowed only if results stay deterministic | Only *activation* is parallelised (it is pure). Reproduction stays sequential (§2.5). |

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

- Use `rmp-serde`. All persistence types live in `persist::v1::*` and are separate from the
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
- Human-written configuration uses TOML: `NeatConfig::from_toml_str` and
  `RunConfig::from_toml_file`. The full config is also copied into `run.msgpack`, so later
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
- A lock file in each run directory (advisory lock, `fs4` crate) also prevents two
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
  reproduction costs little next to evaluation. Only batch activation may run in parallel
  (rayon, behind a feature flag). Activation is a pure function of the genome and the input,
  and outputs are written by position, so the result does not depend on the thread count.
- Floating point: results must be **bit-identical on every operating system** (Q4,
  decided). Every sum is taken in genome (innovation) order, with no parallel reductions.
  Use the `libm` crate for `exp`/`tanh` and every other transcendental function, because the
  platform's own maths library may differ in the last bit. Never use `mul_add` or
  fast-math. Only IEEE-754 basic operations (`+ − × ÷ sqrt`) and `libm` are allowed in code
  that affects results. CI runs the golden test on Linux, macOS and Windows.
- What determinism covers: identical genomes, species, IDs, lineage and fitness records.
  Only the run ID is excluded (Q5, decided). No timestamps are stored anywhere.

### 2.6 Transactions and crash recovery ([REQ] §14.6, R16) — implemented

Implemented in `src/run.rs`; its module documentation is the reference.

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

Runs with `Persistence::InMemory` write nothing and have no history.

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

Each generation file is a **complete, self-contained snapshot** (`persist::v1::GenerationFile`):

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
| D8 | 🟠 | Stagnation | A species that has not improved for 15 generations gets no offspring. If the population has not improved for 20, only the top 2 species reproduce (F3) | 4 |
| D9 | 🟡 | Elitism | Only species with more than 5 members keep their champion (configurable) | 4 |
| D10 | 🟠 | Kinds of reproduction | 25% of offspring by mutation only; interspecies mating 0.001 | 4 |
| D11 | 🟡 | Mutating crossover children | Make it configurable | 4 |
| D12 | 🟡 | Weight mutation | Use the paper's defaults (80% per genome; 90% perturb, 10% replace), set in config | 4 |
| D13 | 🟡 | Structural rates | Node 0.03, link 0.05 for P = 150, set in config | 4 |
| D14 | 🟡 | Activation function | `Activation::{SteepSigmoid (default), Tanh, ReLU, Identity}`, computed with `libm` (Q4) | 4 |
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
| R14 | 8 | MessagePack with an explicit format version and migrations; TOML for human-written config (§2.2) | 6 |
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
| F1 | `NeatConfig` holding every hyper-parameter: serde + TOML, validated, defaults from the paper. Replaces the `const`s | 2 |
| F3 | Stagnation tracking (D8) | 4 |
| F5 | Dynamic compatibility threshold aiming for a target species count (optional) | 8 |
| F10 | `examples/xor.rs` (and later pole balancing), using only the public `Run` API | 3, 5 |
| F11 | Compiled phenotype / `Network` (§2.9) | 5 |
| F12 | Graphviz DOT export of a `GenomeView` | 8 |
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
- **Q6 In-memory runs. Decided:** `Persistence::InMemory` is supported. It writes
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

### Phase 4: Paper fidelity — mostly done
Done: D4, D5, D8 + F3, D9, D10, D12–D14, D16, D17 (all configurable in `NeatConfig`).
The weight parameters `weight_init_range` (2.0), `weight_perturb_power` (3.0) and
`weight_limit` (5.0) are not given by the papers. They were tuned on XOR and are documented
that way.

Left:
- D11: add `NeatConfig::mutate_crossover_offspring: bool` (default `true`). When false,
  crossover children are not mutated.
- Unit tests for rules that so far are only covered by the XOR test:
  - species stagnation: a species stuck for `species_stagnation_limit` generations gets no
    offspring, unless it is the only one left;
  - population stagnation: only the top two species reproduce, and the counter restarts;
  - `mutate_only_rate` and `interspecies_mating_rate` (statistical checks with fixed
    seeds; for interspecies mating, check that the two parents' species differ).

**Acceptance:** the XOR test still passes. If the golden hash changes (D11 adds a config
field but should not change results with the default), find out why before updating it.

### Phase 5: Run API and read-only views
Implement [`INTERFACES.md`](INTERFACES.md) §1: batch and subset activation, the view types,
the inspection methods, and the final public/private boundary (`Population` becomes
private). Rustdoc on every public item. Rewrite `examples/xor.rs`, `tests/xor.rs` and the
crate doc example to use `Run`.
**Acceptance:** `cargo doc` gives no warnings; batch output equals a loop of single
activations; the XOR test passes through `Run`.

### Phase 6: History and the rest of persistence
Implement [`INTERFACES.md`](INTERFACES.md) §2: `History` (runs, generations, one
generation, lineage), the manifest cache, the run lock file (`RunBusy`), and TOML
configuration. Forking already exists; `History` and `RunInfo` must report
`forked_from`. The commit protocol, file formats and crash recovery already exist; do not
change them without the maintainer.
**Acceptance:** history tests on a real directory and on `MemStorage`; a run that another
`Run` holds open returns `RunBusy`; a deleted manifest is rebuilt.

### Phase 7: `tyrosine-server`
Implement [`INTERFACES.md`](INTERFACES.md) §3.
**Acceptance:** as listed there, including the Python XOR client.

### Phase 8: Extras and performance
Parallel batch activation behind a feature flag (determinism test (c)), F5 (dynamic
threshold), F12 (DOT export), S2 (faster add-connection sampling; changes results, so it
needs a deliberate golden-hash update), criterion benchmarks, and a pole-balancing example
(with velocities, because the networks are feed-forward).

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
- **G2 Runs/generations manager GUI** (R21). It is a separate application that reads the
  history through `History` or the server.

---

## 7. Handoff notes

- Read the module documentation in `tyrosine/src/` first; the invariants are written there
  (especially `genome.rs` and `run.rs`).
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
