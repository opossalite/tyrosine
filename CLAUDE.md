# Tyrosine — instructions for coding agents

Tyrosine is a deterministic Rust implementation of NEAT (neuroevolution), with an
IPC server planned so other languages can use it.

## Start here

1. `docs/IMPLEMENTATION_PLAN.md` §0 (status) and §6 (roadmap): what is done and what to
   do next. Work through the phases in order; each has acceptance criteria.
2. `docs/INTERFACES.md`: the exact public API, files and server protocol (Phase 9,
   lineages).
3. The module documentation in `tyrosine/src/`, especially `genome.rs` (invariants) and
   `lineage.rs` (commit protocol).

`docs/REQUIREMENTS.md` is the maintainer's spec; `docs/SPECIFICATION.md` is historical.

## Rules

- **Interfaces are fixed.** Don't change anything in `docs/INTERFACES.md`, the commit
  protocol in `src/lineage.rs`, or the file formats in `src/persist.rs` without asking the
  maintainer first. If an interface seems wrong, stop and say why.
- **Before every commit**, all of these must pass (CI runs the same):
  ```sh
  cargo fmt --all --check
  cargo clippy --workspace --all-targets -- -D warnings
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
  cargo test --workspace --release
  ```
  The example projects in `examples/` are separate Cargo projects (outside the
  workspace); if you touch them or the public API, also run `cargo fmt --check` and
  `cargo clippy -- -D warnings` with `--manifest-path examples/<name>/Cargo.toml`. CI's
  `examples` job runs all three end to end.
- A change to a file format in `src/persist.rs` must raise that kind's format version
  (except a new optional field that older versions can safely ignore, in a file with named
  fields) and update `tyrosine-manager`, which reads and writes these files itself
  (`tyrosine_manager/files.py` and `changes.py`). `changes.py` also repeats the defaults and
  checks of `LineageConfig`. Its tests compare them with the library
  (`tyrosine-manager/README.md`); run them if you touch any of these, or
  species allocation in `population.rs` and `selection.rs`.
- The user-facing documentation is `docs/USER_GUIDE.md`. Keep it in step with any
  change users can see (API, settings, server options, protocol, files on disk).
- No Cargo features in `tyrosine` or `tyrosine-server` (no `[features]`, no optional
  dependencies): everything is always built.
- Work directly on `master`. Commit only when the maintainer asks.
- Every new Rust file starts with the MPL-2.0 notice (copy it from any existing file).

## Determinism (the easiest thing to break)

The same seed, configuration and fitness values must give bit-identical results on every
operating system.

- All randomness goes through `src/rng.rs`, using the `Rng` passed in explicitly. Never
  call `rand::rng()`, and never use `rand`/`rand_distr` distributions.
- No `HashMap`/`HashSet` (clippy blocks them): iterate `BTreeMap`, `BTreeSet` or `Vec`.
- Float maths only through `libm` (`libm::exp`, `libm::tanh`, …); clippy blocks the
  `f64` methods. No `mul_add`, no parallel sums.
- Use `u32`/`u64` for anything stored or hashed, never `usize`.
- Activation must never touch the RNG.
- Don't bump `rand_chacha` or `libm`: they are pinned on purpose.

## The two regression tests

- **`golden_fixture`** (`src/population.rs`) hashes the full state after 50 generations.
  If it fails, evolution results changed. If the change was intended (for example a new
  rule), update the hash and explain why in the commit message. If it was not intended,
  find the cause; never update the hash just to make the test pass.
- **`tests/xor.rs`** needs at least 18 of 20 seeded runs to solve XOR within 100
  generations; it currently gets 20. Any intended change to results reshuffles which
  seeds succeed, so this test can fail by bad luck. If it fails:
  1. Measure the real rate: `cargo run --release --example xor_sweep`. The reference is
     100% (200/200), median generation about 22.
  2. If the rate is still close to 100%, it was bad luck. Say so to the maintainer and
     propose a fix to the test, such as more seeds or a different seed range. Do **not**
     tune `LineageConfig` defaults to make it pass.
  3. If the rate really dropped, the change made evolution worse. Stop and report it.
