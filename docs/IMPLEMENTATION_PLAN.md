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
> lists every conflict and how it is resolved. [`SPECIFICATION.md`](SPECIFICATION.md) still
> describes the code as it is today (data model, id conventions, paper references [P1]/[P2]).
> It is out of date about persistence and gets refreshed as phases land (see §6).
>
> Line numbers refer to `tyrosine/src/` at commit `7caa210`. The source has not changed
> since then (as of `58b9f79`).

Item IDs: **B** bug · **D** deviation from the paper · **F** feature · **S** code quality ·
**R** requirement from [REQ]. Every ID from [AUDIT] is kept so that older references
still work. Severity: 🔴 critical · 🟠 major · 🟡 minor.

---

## 0. Where things stand

1. The crate builds (edition 2024; B0 is fixed).
2. **Every test fails, and `Population::new` always panics**, because the SQLite schema is a
   placeholder (B1).
3. **Evolution does not learn.** An XOR probe (P = 150, 100 generations) stayed at
   fitness 4.0, which is the score of a network that always outputs 0. Every individual
   became its own species by generation 10. The causes are empty initial genomes (D1) and the
   `W̄ = 100` distance fallback (B2).
4. **Ordinary input can trigger panics**: negative, zero or NaN fitness (B4, B5); add-node
   when all connections are disabled (B3); `from_mutation` can loop forever (B7).
5. **Nothing is deterministic.** Every random call uses `rand::rng()` or `rand::random()`.
   Speciation shuffles. Some code iterates over `HashMap`s.
6. **Not yet built**: everything [REQ] asks for beyond the NEAT core: runs, lineage IDs,
   batch activation, finalize, MessagePack history, atomic persistence, the server.

The order of work follows [REQ] §15: correctness → determinism → persistence → workflow →
API/IPC → inspection → performance. Determinism infrastructure comes *before* the NEAT
correctness work, because it is what makes the correctness tests reproducible.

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

- Use one `rand_chacha::ChaCha8Rng` per run, seeded from the run seed. It is owned by the
  `Population` and passed as `&mut` to every operation that uses randomness. Its state is
  serialized into `working.msgpack` (crate feature `serde`). Pin the exact versions of
  `rand`, `rand_chacha` and `rand_distr`. A version bump that changes the random stream is a
  **determinism break**: the golden test (§4) must catch it, and it must be noted in the
  CHANGELOG.
- No iteration over `std::collections::HashMap` or `HashSet` may affect a result. Use
  `BTreeMap`/`BTreeSet`, or a `Vec`, wherever iteration order matters. Enforce this with
  `clippy::disallowed_types` and an explicit `#[allow]` at the few places that only do
  lookups.
  Places to fix today: `Phenotype::from_genome` builds the Kahn frontier from a HashMap
  (`phenotype.rs:48`); `population.rs:122`; the split-innovation map.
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

### 2.6 Transactions and crash recovery ([REQ] §14.6, R16)

**The commit point is the generation file.** `evolve(fitnesses)` works as follows:

1. Validate the fitness array (no state changes yet).
2. Build `next = self.evolved(&fitnesses)` from a **clone** of the population and its RNG.
   This step is pure: `self` is not changed.
3. Write `generation-k.msgpack` atomically, with `disposition: Evolved`. ← **commit**
4. Write `working.msgpack` (generation k+1) atomically.
5. Update `manifest.msgpack` atomically. The manifest is only a cache and can be rebuilt by
   scanning `runs/`.
6. `*self = next`.

If step 1, 2 or 3 fails, return `Err` and leave `self` at generation k: nothing was
committed. If step 4 or 5 fails, the evolution *has* committed: set `*self = next`,
remember that the working file is stale and rewrite it on the next operation, and return
`Err(Persistence { committed: true, .. })` so the caller knows. Memory and disk stay
consistent, because `working(k+1)` can always be rebuilt from `working(k)` plus the
committed `generation-k`.

`finalize_generation(fitnesses)` writes `generation-k` with `disposition: Finalized`, then
deletes `working.msgpack` and marks the run finalized in the manifest.

**Recovery when a run is opened**, with `k` = the generation recorded in `working.msgpack`:

| `generation-k` on disk? | Disposition | Action |
|---|---|---|
| no | — | Resume at generation k. It still needs to be evaluated. |
| yes | `Evolved` | The crash happened between steps 3 and 4. Recompute k+1 **deterministically** from `working(k)` and the fitnesses recorded in `generation-k`, then write the working file. |
| yes | `Finalized` | The crash happened before the working file was deleted. Delete it now. |

Atomic write helper: write `.<name>.tmp-<pid>-<n>` in the same directory, call
`sync_all`, `rename` it over the target, then `fsync` the directory (Unix only). Old temp
files are removed when the run is opened.

Runs without persistence (`Storage::InMemory`) skip steps 3–5. They have no history.

### 2.7 Contents of generation files ([REQ] §14.7)

Each generation file is a **complete, self-contained snapshot**, so it can be read without
any other generation file. It contains:

- the generation number, the disposition, and summary statistics;
- one record per individual, in population order: `id`, `parents`, `species_id`,
  `fitness`, `genome`;
- one record per species: `id`, representative genome, member IDs, `created_gen`,
  `best_fitness_ever`, `last_improved_gen`, and slots allotted (for an `Evolved` file).

Species records are small next to the genomes, so storing references instead would save
little and make the files harder to read.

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
- **Q6 In-memory runs. Decided:** `Storage::InMemory` is supported. It has no history, and
  `History` and the inspection calls for past generations return
  `Err(NoPersistence)` for it.
- **Q7 Edition 2026. Resolved:** the maintainer set it back to 2024.

---

## 6. Phased roadmap

Each phase lands as small commits, and its acceptance criteria must hold before the next
phase starts. At the end of each phase, update `SPECIFICATION.md` to match the code and
mark the finished items here.

### Phase 0: Build and clean up
B1 (remove SQLite, `rusqlite`, `tempfile`, `set_database`, `save_generation`),
B11, B12, S12. Add a root `Cargo.toml` workspace with `tyrosine` as its only member (R1
prep). Add F13 CI, running on Linux, macOS and Windows (Q4). Put a note at the top of
`SPECIFICATION.md` saying that its description of SQLite persistence is out of date, with
a link to this plan.
**Acceptance:** `cargo build`, `cargo clippy` and `cargo test` run. Tests that fail because
of behaviour are allowed and marked `#[ignore]` with a reason.

### Phase 1: No panics from ordinary input
B3, B5, B6. R8 together with B4 and B13 (the selection algorithm in §2.1). Introduce
`TyrosineError` (R19) for wrong input or fitness length and for non-finite fitness. Change
`evolve` and `activate_index` to return `Result`.
**Acceptance:** a property test that runs random fitness arrays (negative, zero, equal,
mixed) for 50 generations never panics and always keeps P.

### Phase 2: Determinism foundation
F1 `NeatConfig`. R11: a ChaCha8 RNG owned by `Population` and passed explicitly through
initialisation, mutation, crossover, speciation, specimen choice and reproduction; remove
every `rand::rng()` and `rand::random()`; replace hash iteration; add the clippy
`disallowed_types` lint; pin the RNG crates. D3 (stable speciation order), S8, S11.
Representative choice uses the passed RNG.
**Acceptance:** golden test (a) passes. A `grep` for `rand::rng\|rand::random` finds
nothing.

### Phase 3: It learns XOR
D1, B2, D2, B8 + B7, B9 (split map and global node counter), D6, D7, B10, S1, D18. Write
`examples/xor.rs`.
**Acceptance:** the XOR integration test passes; the species count stays around 5–30 at
P = 150; golden fixture (b) is committed.

### Phase 4: Paper fidelity
D4 + B15, D5, D8 + F3, D9 + B14, D10, D11, D12, D13, D14 (with `libm`),
D16, D17. Defaults follow the paper; the values come from P2 and are labelled that way in
`NeatConfig`'s rustdoc.
**Acceptance:** each rule has a unit test; XOR performs at least as well as in Phase 3;
the golden fixture is regenerated on purpose and the reason is recorded in the commit
message.

### Phase 5: Run API, lineage and inspection
R2–R5, R6/R7 in memory (the next population is built separately from `self`, as in steps
1–2 and 6 of §2.6), R9 (individual IDs and parents, Q1), R18 (`Run` facade, private
internals, views), R19 finished (no `assert!` left in public paths), R20 for the live run,
F11 (`Network` and batch activation over it), S2–S7. Rustdoc on every public item and doc
examples. Rewrite `examples/xor.rs` to use only the public API.
**Acceptance:** `cargo doc` gives no warnings; the public API exposes no type from the
private list in §2.8; batch output equals a loop of single activations; benchmark the
batch activation of P = 150 on XOR inputs and record the result.

### Phase 6: Persistence and history
`Storage` trait with directory and in-memory implementations (Q6), the atomic write helper,
`persist::v1` DTOs (R14, R15), the layout (R13), working and generation files, the seed and
RNG state (R12), the species counter (R10), the commit protocol and recovery (R16, §2.6),
the run lock file, the rebuildable manifest, `Run::open`, and `History` for reading back
(R20: generations, individuals, lineage in both directions).
**Acceptance:** all persistence and recovery tests in §4 pass, including fault injection
at every step and the check that a resumed run matches an uninterrupted one.

### Phase 7: `tyrosine-server`
R1 + R17: the new workspace crate, the `interprocess` transport, framing, handshake,
`Op` covering the whole public API, the session registry, `RunBusy`, and disconnect
semantics (§2.3, §2.4). A small `examples/` client written in another language, such as
Python with `msgpack`, shows that clients in other languages work.
**Acceptance:** the server tests in §4 pass, and XOR runs end to end through the
Python client.

### Phase 8: Extras and performance
Parallel batch activation behind a feature flag (determinism test (c)), F5 (dynamic
threshold), F12 (DOT export), criterion benchmarks, and a pole-balancing example (with
velocities, because the networks are feed-forward).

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

- Start with Phase 0. Every test panics until the SQLite code is removed (B1).
- After Phase 3, treat the XOR test and the golden determinism fixture as the two main
  regression tests. Any change to the fixture must be intentional and explained.
- Don't "fix" fitness sharing: `species_mean / Σ species_mean` is P1 eq. 2. The problem was
  the raw signed input, and §2.1 handles it.
- Determinism is broken easily. Any new `HashMap` iteration, any RNG that is not passed in
  explicitly, any parallel reduction, or a bump of the `rand*` crates can break it.
- Where P1 is silent, the values come from P2 and are labelled as such. Check them against
  the original paper before treating them as authoritative.
- Don't commit build artifacts or scratch files. `.gitignore` covers `**/target`.
