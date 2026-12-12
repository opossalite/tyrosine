# Tyrosine — Review Findings & Implementation Plan

> Companion to [`SPECIFICATION.md`](SPECIFICATION.md). Read that first for the
> data model, the id conventions and the paper references ([P1] = CEC 2002 paper
> linked in the README, [P2] = the extended Evolutionary Computation 2002 journal paper).
> Line numbers refer to commit `7caa210` and are paths inside `tyrosine/src/`.

Item ID prefixes: **B** = bug, **D** = deviation from the paper, **F** = missing feature,
**S** = suggestion / code quality.
Severity: 🔴 critical (breaks the library or stops learning) · 🟠 major · 🟡 minor.

---

## 0. Executive summary

1. **No test passes, and `Population::new` always panics**, because the SQL schema is a
   placeholder (B1).
2. **Evolution does not work even with the DB fixed.** A probe (XOR, population 150, 100
   generations, with the schema patched in a scratch copy) gave these results:
   - 126 of 150 initial genomes had **no connections at all**.
   - The run started with 129 species, and **from generation 10 onward every individual was
     its own species (150)**.
   - Best fitness stayed at **4.000 for all 100 generations**. That is the score of a network
     that always outputs 0.
   
   Root causes: the initial genomes are empty (D1), and the `W̄ = 100` fallback (B2) makes any
   two genomes with no matching genes, including two empty ones, look 40 units apart. As a
   result there is no crossover, no protection of innovations, and no real selection.
3. Several panics can be triggered by ordinary input or by chance: negative or NaN fitness
   (B4, B5), add-node on a genome whose connections are all disabled (B3), and
   `from_mutation` can loop forever (B7).
4. Structural bugs: output-to-output links are not prevented (B6); the direction of every
   added link is forced by node id (B8); innovation and node-id assignment for add-node is
   genome-local (B9).
5. Missing NEAT pieces: stagnation (both kinds), equal-fitness crossover, the 75% disable
   rule, mutation-only offspring, interspecies mating, recurrent networks, and the paper's
   activation function.

Recommended order: **Phase 1 (make it run) → Phase 2 (make it learn XOR) → Phase 3
(paper fidelity) → Phase 4 (API/ergonomics) → Phase 5 (persistence) → Phase 6 (extras)**.

---

## 1. Bugs

### B1 🔴 Invalid SQL schema makes every constructor panic
`population.rs:13-16`: `CREATE TABLE IF NOT EXISTS species ( ... );` is not valid SQL.
`Population::new` calls `open_database` unconditionally, so every test fails with
`near ".": syntax error`.
**Fix:** for now, make the DB optional (`Option<Connection>`) or lazy, and don't open one
in `new`. Implement the real schema in Phase 5. If a DB is opened, return a `Result`
instead of using `expect`.

### B2 🔴 `W̄ = 100` fallback makes every genome its own species
`species.rs:183-188`: when there are no matching genes, `w = 100.0`, so `δ ≥ 0.4 × 100 =
40 ≫ 3.0`. This makes two **identical empty genomes** "incompatible", and it does the same
to any two genomes whose only genes have different innovation numbers. Combined with D1,
this caused the species explosion seen in the probe.
**Fix:** use `W̄ = 0` when `matching == 0`. The excess and disjoint terms already measure
the difference. Add a test that `δ(g, g) == 0` for any genome `g`, including an empty one.

### B3 🟠 Panic in `add_node` when every connection is disabled
`genome.rs:174` checks `connection_genes.len() < 1`, but the candidate list at `:180-186`
only contains **enabled** connections. If all of them are disabled, for example after the 1%
toggle mutation, then `choose_mut(..).unwrap()` panics.
**Fix:** return early if the filtered list is empty.

### B4 🟠 `usize` underflow and NaN with zero or negative fitness
`population.rs:218-223`:
- If all fitnesses are 0, `total_fitness = 0`, every ratio is NaN, and every `as usize`
  gives 0. Every slot then comes from the random remainder.
- A negative species average saturates to 0 slots, but it also shrinks `total_fitness`, so
  the other species can be given **more than `P` slots in total**. Then
  `self.population_size - total_slots` underflows. That panics in debug builds and wraps
  around in release builds.
**Fix:** validate the input (finite values only). Shift the fitnesses (`f - min + ε`) or
require them to be non-negative. Use a "largest remainder" allocation that guarantees
`Σ = P`, and handle `total == 0` by allocating in proportion to species size.

### B5 🟠 NaN fitness breaks the sort comparator
`population.rs:174,201`: `partial_cmp(..).unwrap_or(Ordering::Less)` is not a total order.
Since Rust 1.81, `sort_by` may **panic** when the comparator is inconsistent. It also gives
non-deterministic rankings.
**Fix:** reject non-finite fitness at the API boundary, then use `f64::total_cmp`.

### B6 🟠 Output-to-output check is wrong
`genome.rs:279`: `pair.0 >= num_inputs && pair.0 < num_outputs`. The upper bound should be
`num_inputs + num_outputs`. With more inputs than outputs, the condition is always false,
so output↔output links are allowed.
**Fix:** add `fn is_input(id)`, `fn is_output(id)` and `fn is_hidden(id)` helpers on
`Genome`, or better, store a `NodeType` in `NodeGene` (S1), and use them everywhere.

### B7 🟠 `Phenotype::from_mutation` can loop forever
`phenotype.rs:14-27` retries until the genome is acyclic. A crossover child can already be
cyclic before mutation. That happens when the unfit parent's *enabled* copy of a matching
gene replaces the fit parent's *disabled* copy, re-enabling a link that closes a cycle,
for example a re-enabled split connection combined with a later reverse link. When that
happens, only the 1% toggle mutation can fix it, so the loop becomes a near-hang. Large
genomes also make cycle-creating add-connection mutations more common (see B8).
**Fix:**
1. Make add-connection *never create a cycle*: check reachability from `out` to `in`
   before adding, or support recurrence (F6).
2. In crossover, never enable a gene whose source would create a cycle, or fall back to
   the fit parent's state.
3. Cap retries, then fall back to a mutated clone of the fit parent or the parent itself.

### B8 🟠 Connection direction is forced by node id
`genome.rs:252-286` normalizes every pair to `(low id, high id)` and always connects
`low → high`. Hidden ids are always larger than output ids, so:
- add-connection **can never create `hidden → output`**; it creates `output → hidden`
  instead;
- `hidden_new → hidden_old` is also impossible.

Most links added between hidden nodes and outputs therefore point the wrong way. They feed
outputs into hidden nodes that may not reach any output, which is useless work, and they can
form cycles with split connections (B7).
**Fix:** generate *directed* candidates. The source can be any input, hidden or output
node; the target can be any hidden or output node (never an input or the bias); exclude
existing `(src, dst)` pairs. In feed-forward mode, also exclude pairs where `dst` can
already reach `src`.

### B9 🟠 Add-node innovation and node-id assignment is genome-local
`genome.rs:190-213`: `new_id = max node id + 1`, and the innovation key is
`(in_node, new_id)`. This causes three problems:
- **Two genomes splitting the same connection in the same generation** get *different*
  innovation numbers and node ids if their node counts differ. P2 says they should match.
- **Two genomes splitting different connections** can get the same `new_id`. Then
  `(new_id, out)` is shared, so semantically different nodes share innovation numbers.
  This makes the distance underestimate differences and corrupts crossover alignment.
- Across generations, node id 7 means a different thing in different lineages.

**Fix (canonical NEAT):** keep a population-wide map `split_innov → (new_node_id, innov_in,
innov_out)` and a global node-id counter. A split of the same connection *within one
generation* reuses the entry. Some implementations reuse it forever, which is also
acceptable and simpler.

### B10 🟡 Add-node overwrites the disabled gene's weight
`genome.rs:233`: `chosen.weight = 1.0`. This distorts `W̄` in the distance calculation and
changes the behaviour if the gene is later re-enabled. Neither paper does this.
**Fix:** delete the line.

### B11 🟡 `dbg!` in the hot path
`phenotype.rs:137` prints every node value on **every activation** to stderr. This is a
large slowdown and floods the output.
**Fix:** delete the line.

### B12 🟡 Leftover template code and weak tests
- `lib.rs:8` `pub fn add(...)` is leftover template code and should be removed.
- Tests `generate_population` and `activate` assert nothing.
- `population_evolve` relies on `assert!(false, "can be ignored")`.
- `save_and_load_db` is `todo!()`.

See Phase 2 for the test plan.

### B13 🟡 Remainder slots go to random species
`population.rs:227` uses `distribute_evenly`, which can give leftover slots to the worst
species, or revive a species that floored to 0 slots. This is unfair and noisy.
**Fix:** use the largest-remainder method (Hamilton apportionment).

### B14 🟡 Elite is pushed even if `slots == 1`, and no size threshold applies
`species.rs:105`: every species always keeps its champion. Combined with B2, the 150
singleton species then copy themselves unchanged into the next generation, which stalls
progress. P2 applies elitism only to species with more than 5 members (see D9).

### B15 🟡 `crossover` equal-fitness and index tie handling
`species.rs:121-127` treats the lower index as fitter, even when the fitnesses are equal.
The fitness values are not passed in, so equal-fitness parents cannot be detected (see D4).

---

## 2. Deviations from the paper

| ID | Sev | Area | Paper says | Implementation | Action |
|---|---|---|---|---|---|
| D1 | 🔴 | Initial population | P1 §II.D: a uniform population of minimal networks with **no hidden nodes**; P2: inputs **fully connected** to outputs with random weights | `Genome::new` has **no connections**. Only about 15% of the initial genomes get one, and many networks output a constant 0 | Fully connect bias and inputs to all outputs. All genomes share the same initial innovation numbers (0..k) and get random weights. Keep the old behaviour behind a config flag (`initial_connectivity: Full / None / Partial(p)`). |
| D2 | 🟠 | Distance normalizer N | "N, the number of genes in the larger genome" | `N = |union of innovs|` (`species.rs:183`), which is always at least the larger genome's size, so δ is underestimated | Use `max(g1.len, g2.len)`. Optionally set N = 1 when the larger genome has fewer than 20 genes (P2). |
| D3 | 🟠 | Speciation order | Each genome is placed in the **first** compatible species | The species order is shuffled for every genome (`species.rs:66`), so a genome can join any compatible species | Iterate species in a stable order (oldest first). Representatives from the previous generation are already handled. |
| D4 | 🟠 | Crossover, equal fitness | Disjoint and excess genes are inherited from **both** parents at random when fitness is equal | Always taken from the "fit" parent only | Pass the fitnesses to `crossover`. When they are equal, inherit disjoint and excess genes from both parents and take the union of the node genes. |
| D5 | 🟠 | Crossover, disabled genes | P2: if a gene is disabled in **either** parent, it has a 75% chance of being disabled in the child | Inherits whichever copy is chosen | Implement this with `inherit_disabled_prob = 0.75`, subject to the cycle check (B7). |
| D6 | 🟠 | Add-node weights | P2: in→new = **1.0**, new→out = **old weight** | Reversed: in→new = old weight, new→out = 1.0 (`genome.rs:219,226`) | Swap the two. With the paper's sigmoid, the new node passes its input through roughly unchanged, so the network's behaviour is preserved. |
| D7 | 🟠 | New link weight | Random | Always 1.0 (`genome.rs:318`) | Sample from `N(0, σ_init)` or `U(−r, r)`. |
| D8 | 🟠 | Stagnation | P1 fn. 1: if the population does not improve for more than 20 generations, only the top 2 species reproduce. P2: a species that does not improve for 15 generations is not allowed to reproduce | Not implemented | Track `best_fitness_ever` and `last_improved_gen` per species and for the whole population. |
| D9 | 🟡 | Elitism | P2: the champion of each species with **more than 5** members is copied unchanged | The champion of **every** species is copied | Make the threshold configurable (default 5). |
| D10 | 🟠 | Reproduction mix | P2: 25% of offspring come from mutation without crossover; interspecies mating rate 0.001 | 100% crossover when a species has 2 or more members; no interspecies mating | Add `mutate_only_prob = 0.25` and `interspecies_mate_prob = 0.001`. |
| D11 | 🟡 | Mutation of crossover children | P2 mutates crossover offspring probabilistically | Every child always goes through `mutate()`, including weights | Keep, but make it configurable. |
| D12 | 🟡 | Weight mutation | P2: 80% chance per *genome*; then each weight is 90% perturbed (uniform) or 10% replaced | 90% chance per *connection*; 96% Gaussian nudge with σ 0.1; 4% replaced from U(−5, 5) | These are tuning differences. Move the values into `NeatConfig` and default to the paper's values. |
| D13 | 🟡 | Structural rates | Pop. 150: node 0.03, link 0.05; pop. 1000: node 0.03, link 0.3 (P1 §III.B) | node 0.03, link 0.15 | Move into config and default to the 150-population values. |
| D14 | 🟡 | Activation | P2: `1/(1+e^{−4.9x})` | `tanh` | Make it configurable (`Activation::{SteepSigmoid, Tanh, ReLU, Identity}`); default `SteepSigmoid` for paper fidelity. |
| D15 | 🟠 | Recurrence | The P1 benchmark (DPNV) *requires* recurrent connections | Cycles are rejected, so the library is feed-forward only | Add a recurrent mode (F6). Until then, document feed-forward-only. |
| D16 | 🟡 | Enable toggle mutation | Not in the papers | 1% per connection | Keep as an optional extension, default on at a low rate, with a cycle check. |
| D17 | 🟡 | Selection fraction | "best-performing r% of each species" (r is a parameter) | Fixed at 50% | Add a config field `survival_threshold` (common default 0.2). |
| D18 | 🟡 | Node genes | Typed (sensor/hidden/output) | Untyped, inferred from the id range | Add a `NodeType` field (S1). |

---

## 3. Missing features

| ID | Feature | Notes |
|---|---|---|
| F1 | **`NeatConfig`** struct | All hyper-parameters in one place, `Default` set to the paper's values, serde-serializable. Replaces the `const`s in `genome.rs` and `species.rs`. |
| F2 | **Seedable RNG** | Pass `&mut impl Rng` (or own a `StdRng` in `Population`) instead of `rand::rng()` / `rand::random()`. Needed for reproducible tests and research. |
| F3 | **Stagnation tracking** | D8: per-species and population-wide. |
| F4 | **Champion / statistics access** | `best_genome()`, `best_fitness()`, `generation()`, `species_stats()` (id, size, age, best fitness, staleness). |
| F5 | **Dynamic compatibility threshold** | Optional: adjust δt each generation to aim for a target species count. Common in later NEAT implementations; not in the papers. |
| F6 | **Recurrent networks** | Allow cycles; activate as a stateful network with a `reset()` method, as in P1's DPNV setup. Feed-forward stays the fast path. |
| F7 | **Error type** | `TyrosineError` (wrong input length, fitness count mismatch, non-finite fitness, DB errors). Replace `assert!`/`panic!` in the public API with `Result`. |
| F8 | **Ergonomic evaluation API** | `pop.evaluate(\|net\| -> f64)` and `pop.run(\|net\| …, generations, target)`, so users don't manage global indices by hand. Optional parallel evaluation (rayon) behind a feature flag. |
| F9 | **Persistence** | Implement the schema (Phase 5); save and load a whole `Population`; export a single genome. Also add serde support to `Species` and `Population`, and add a format crate. |
| F10 | **Examples and benchmarks** | `examples/xor.rs` (P1/P2 sanity benchmark: 2 inputs + bias, 1 output, fitness `(4 − Σ\|err\|)²`, solved when every output is on the correct side of 0.5); optionally single and double pole balancing. |
| F11 | **Compiled phenotype** | Precompute `Vec<(node_idx, Vec<(src_idx, w)>)>` with dense indices at construction. Currently `activate` rebuilds a `HashMap` of incoming connections on every call (`phenotype.rs:105`). |
| F12 | **Genome visualisation** | Export to Graphviz DOT for debugging. |
| F13 | **CI** | `cargo fmt --check`, `clippy -D warnings`, tests, docs. |

---

## 4. Suggestions and code quality

- **S1** Add `NodeGene { id, kind: NodeType }`, and helpers `Genome::inputs()`,
  `outputs()` and `hidden()`. This removes the fragile id-range arithmetic behind B6.
- **S2** Use `HashSet<(usize, usize)>` for existing links in `add_connection`; the current
  `Vec::contains` makes it O(n²·m). Even better, pick random directed pairs and retry a few
  times instead of listing every candidate.
- **S3** Make `index_cache` a `Vec<(usize, usize)>`, since the keys are exactly `0..P`.
- **S4** `activate_index(&self, idx, input: &mut Vec<f64>)` doesn't need `&mut`. Take
  `&[f64]`. Likewise `evolve(&[f64])` and `save_generation(&[…])`.
- **S5** `populate` does `mem::take(members)`, and then `evolve` appends `spec.members`, which
  is always empty by then (`population.rs:254`). Remove the dead code and clarify ownership.
- **S6** `Phenotype::from_genome` pushes to `sorted` *before* checking `already_processed`.
  That is harmless, because Kahn's algorithm never processes a node twice, but the check is
  dead code. Simplify it.
- **S7** Re-sorting the connection and node genes after every mutation isn't needed.
  Append the new genes, because a new innovation number is always the current maximum,
  but keep the order whenever a gene is reused.
- **S8** Constant typo: `PERTUBATION` should be `PERTURBATION`.
- **S9** Enable the rusqlite `bundled` feature, or put persistence behind a Cargo feature,
  so users don't need the system libsqlite3. Move `tempfile` to `dev-dependencies` if it
  ends up used only in tests.
- **S10** Make the struct fields private and expose accessors. `pub species` lets users
  break invariant 1.
- **S11** Remove the `TODO: why a btree set` notes. A `BTreeSet` gives ordered iteration,
  which keeps child genes sorted by innovation number, so keep it.
- **S12** `README.md` (root) and `tyrosine/README.md` duplicate each other. Keep one, and
  include it with `readme = "../README.md"`.

---

## 5. Phased implementation plan

Each phase should land as its own small commits, and its tests should pass before the next
phase starts.

### Phase 1: Make it run (unblocks everything)
1. B1: make the DB optional and remove it from `new` (or write a minimal valid schema).
2. B11: remove `dbg!`. B12: remove `add`.
3. B3: guard against empty candidates in `add_node`.
4. B5 and B4: validate the fitness input (finite), use `total_cmp`, and use
   largest-remainder slot allocation that guarantees `Σ = P`, with no underflow.
5. B6: fix the output-range check.

**Acceptance:** `cargo test` passes; no panics with fitness values all 0, negative, or mixed.

### Phase 2: Make it learn (XOR)
1. F1 `NeatConfig` and F2 seeded RNG. This is a prerequisite for deterministic tests.
2. D1: fully connected initial genomes with shared initial innovation numbers.
3. B2: set `W̄ = 0` when nothing matches. D2: use N = larger genome (with the optional < 20
   rule).
4. B8: directed add-connection with a reachability check, which also fixes most of B7.
   Add a retry cap to `from_mutation`.
5. B9: population-level split-innovation map and a global node-id counter.
6. D6 and D7: correct the split weights; use random weights for new links. Remove B10.
7. S1: typed node genes.
8. Tests:
   - genome: crossover with equal and unequal parents; the 75% disable rule (statistical
     check with a fixed seed); add-node keeps the graph acyclic; add-connection never
     targets an input.
   - distance: `δ(g, g) = 0`; hand-computed E/D/W̄ cases, such as P1 figure 3 (parents with
     innovs {1,2,3,4,5,8} and {1,2,3,4,5,6,7,9,10}).
   - population: size invariant over 50 generations; the species count stays bounded.
   - **integration: XOR solved within 100 generations in at least 90% of 20 seeded runs**
     (P2 reports an average of about 32 generations with population 150).

**Acceptance:** `examples/xor.rs` solves XOR; the species count stays in a sensible range
(about 5–30 for P = 150).

### Phase 3: Paper fidelity
D3 (stable speciation order), D4 and D5 (crossover rules), D8/F3 (both kinds of
stagnation), D9 (elitism if size > 5), D10 (25% mutation-only, interspecies mating),
D12 and D13 (mutation defaults), D14 (steepened-sigmoid default), D17 (survival
threshold), B13, B14 and B15.

**Acceptance:** each rule has a unit test; XOR performance is equal to or better than
Phase 2.

### Phase 4: API and ergonomics
F4 (stats and champion access), F7 (errors), F8 (closure-based evaluation, optional
rayon), F11 (compiled phenotype), S2–S5, S7, S8, S10, rustdoc on all public items,
and examples in the docs.

### Phase 5: Persistence
Design the SQLite schema (proposed below), then implement `save_generation`, `load`, and
the `save_and_load_db` test. Put rusqlite behind a `sqlite` Cargo feature (S9).

```sql
CREATE TABLE IF NOT EXISTS runs        (id INTEGER PRIMARY KEY, created_at TEXT, config_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS generations (run_id INTEGER, gen INTEGER, best_fitness REAL, mean_fitness REAL,
                                        innovator INTEGER, node_counter INTEGER, PRIMARY KEY (run_id, gen));
CREATE TABLE IF NOT EXISTS species     (run_id INTEGER, gen INTEGER, species_id INTEGER, size INTEGER,
                                        best_fitness REAL, last_improved INTEGER, specimen_json TEXT,
                                        PRIMARY KEY (run_id, gen, species_id));
CREATE TABLE IF NOT EXISTS genomes     (run_id INTEGER, gen INTEGER, global_idx INTEGER, species_id INTEGER,
                                        fitness REAL, genome_json TEXT NOT NULL,
                                        PRIMARY KEY (run_id, gen, global_idx));
```

Store genomes as JSON with `serde_json`, or as a compact binary format such as bincode or
postcard. Restoring a `Population` needs: the config, the innovator, the node counter, the
species counter, the species with their specimens and stagnation state, and the members.

### Phase 6: Extras
F6 (recurrent mode, plus a pole-balancing example to reproduce P1's setting), F5 (dynamic
threshold), F12 (DOT export), F13 (CI), S12, and possibly reintroducing pyo3 bindings
(`notes.txt`).

---

## 6. Handoff notes for the next agent

- Start with Phase 1. It is mechanical, and nothing else can be tested until it is done.
- Treat the XOR integration test as the north-star regression test. Before Phase 2, the
  probe showed best fitness flat at 4.0 for 100 generations with 150 species of size 1.
- Don't "fix" fitness sharing: the allocation `species_mean / Σ species_mean` is
  mathematically equivalent to P1 eq. 2 (see `SPECIFICATION.md` §3.6). The problems are in
  the input handling (B4).
- The paper text for P1 is the reference for §4 of the spec. Where P1 is silent, P2's
  values are used and labelled as such.
- Don't commit build artifacts or scratch files. `.gitignore` covers `**/target`.
