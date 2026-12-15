Tyrosine — Architecture and Requirements Specification

1. Project overview

Tyrosine is a Rust NEAT (NeuroEvolution of Augmenting Topologies) library and standalone server for managing populations of evolving neural networks.

Its primary purpose is to allow external applications to:

1. Create populations of neural networks.
2. Provide inputs and receive network outputs.
3. Evaluate the networks externally and calculate fitness.
4. Submit fitness values to Tyrosine.
5. Evolve the population and repeat.

Tyrosine is responsible for population management, neural network activation, evolutionary operations, and historical persistence.

External applications are responsible for the simulation and evaluation process. Tyrosine does not manage the environment, simulation loop, or fitness calculations.

The primary workflow should remain simple. Historical inspection, genome analysis, and other management capabilities are supplementary functionality.

2. Project architecture

The project should have two primary components:

"tyrosine"

The Rust library.

- Importable directly into other Rust applications.
- Contains the NEAT implementation and population management.
- Provides the primary public API.
- Manages persistence and historical records.

"tyrosine-server"

A standalone process exposing the functionality of the "tyrosine" library through IPC.

- Allows applications written in any language to use Tyrosine.
- Must expose the full public functionality of the Rust library.
- Should not implement a separate NEAT engine.
- Acts as a transport and interface layer over the same underlying implementation.

The server's IPC interface should be functionally equivalent to importing the Rust library directly.

A separate "tyrosine-client" crate is not currently planned.

Future companion application

A Tyrosine runs and generations manager, potentially written in Rust or another language.

It should eventually provide a GUI for:

- Browsing evolution runs.
- Browsing generations.
- Inspecting individual genomes.
- Following genome lineage.
- Comparing individuals and generations.
- Visualizing species and evolutionary progress.

This is a future application, not a requirement for the initial implementation.

3. Primary workflow

The following is the defining workflow of Tyrosine.

Population creation

An external application creates a population by specifying:

- Population size.
- Number of inputs.
- Number of outputs.
- Evolutionary configuration.
- Run seed.
- Persistence location, if applicable.

Tyrosine initializes the population with randomized genomes and corresponding phenotypes.

The initial population is generation 0.

Activation

The external application provides input vectors to Tyrosine and receives corresponding output vectors.

The primary activation operation should accept a batch of input vectors and return a batch of output vectors.

Batch activation must not require individual indices.

The input and output ordering must correspond exactly: the first input produces the first output, and so on.

A separate activation function should support partial batches, allowing applications to activate only a subset of the population when useful.

The population's ordering must remain stable throughout a generation.

Activation should be stateless: each activation starts with fresh network state. This matches the current feedforward implementation.

Input dimensions must be validated, with structured errors instead of panics.

External evaluation

The external application evaluates the outputs and calculates fitness.

Tyrosine does not participate in this process.

The external application submits one complete fitness array containing exactly one fitness value per individual, in population order.

Tyrosine must reject incomplete or incorrectly sized fitness arrays.

Evolution

The "evolve(fitnesses)" operation:

1. Validates the fitness array.
2. Records the evaluated generation.
3. Evolves the population.
4. Advances the generation number.
5. Persists the new unevaluated working population.

The operation must be atomic from the caller's perspective.

Generation finalization

Provide a separate operation named "finalize_generation(fitnesses)".

It should:

1. Validate the complete fitness array.
2. Record the current evaluated generation.
3. Finish the current session without evolving.
4. Remove the working-state file only after the historical generation file has been safely committed.

This is useful when an external application wants to finish a session without creating another generation.

Finalization must be an explicit request before disconnecting. An unexpected disconnection must not automatically finalize a generation.

4. Fitness handling

Fitness values may be:

- Negative.
- Zero.
- Positive.

All finite "f64" values are accepted.

Reject:

- NaN.
- Positive infinity.
- Negative infinity.
- Incorrect fitness-array lengths.

The evolutionary selection algorithm must support signed fitness values correctly.

The existing proportional allocation approach must be reviewed because raw signed fitness values cannot safely be used as proportional weights.

Rank-based selection is a candidate, but the final selection algorithm should be established during implementation planning.

The algorithm must also define behavior for:

- All individuals having identical fitness.
- All individuals having zero fitness.
- Negative fitness values.
- Species with very different fitness distributions.
- Rounding when allocating offspring between species.

5. Genome identity and lineage

Every individual must have a unique ID within its evolution run.

An individual's ID identifies one genome within its evolutionary lineage.

IDs must be retained when an existing individual survives unchanged into the next generation (for example, a species champion carried over by elitism).

New offspring receive new IDs.

Every individual should record its parent IDs:

- Initial individuals have no parents.
- Asexually reproduced individuals have one parent.
- Sexually reproduced individuals have two parents.

This supports lineage tracking across generations.

Genome hashes are unnecessary.

Historical generation files preserve the actual genome contents at each point in time. A surviving individual appears in each generation it survives, under the same ID and with the same genome.

Species IDs should also be tracked consistently within a run.

6. Determinism and reproducibility

Determinism is a core architectural requirement.

Given identical:

- Run seed.
- Tyrosine version.
- Evolutionary configuration.
- Initial conditions.
- Sequence of fitness submissions.

Tyrosine must produce identical evolutionary results.

This includes:

- Population initialization.
- Mutation.
- Crossover.
- Parent selection.
- Species assignment.
- Reproduction.
- Evolution.
- Historical records.

All randomness must use explicitly controlled seeded RNGs.

No uncontrolled random-number generation should remain.

Iteration ordering, collection ordering, parallel execution, and floating-point calculations must not introduce nondeterministic results.

If parallelism is used, it must preserve deterministic outcomes.

The run seed must be stored in "run.msgpack".

The working state must preserve sufficient RNG state to allow deterministic recovery after a restart.

7. Historical persistence

Use one historical directory containing independent evolution runs.

Suggested structure:

tyrosine/
├── manifest.msgpack
└── runs/
    └── <run-id>/
        ├── run.msgpack
        ├── working.msgpack
        └── generations/
            ├── generation-000000.msgpack
            ├── generation-000001.msgpack
            └── generation-000002.msgpack

The root directory should be configurable.

manifest.msgpack

Contains information needed to identify and index available runs.

run.msgpack

Contains relatively static metadata describing the run:

- Run ID.
- File-format version.
- Tyrosine version.
- Population size.
- Input dimensions.
- Output dimensions.
- Complete evolutionary configuration.
- Run seed.

Evolutionary parameters must be preserved even if Tyrosine's defaults change in later versions.

working.msgpack

Contains the current unevaluated working population and all state required to continue evolution.

This includes:

- Current generation number.
- Individuals and genomes.
- Individual IDs and ancestry.
- Species assignments and relevant species state.
- Innovation counters.
- Species counters.
- Innovation tracking data.
- RNG state.

The index cache should not be persisted if it can be reconstructed.

Generation files

Each generation file represents an evaluated population.

Generation 0 contains the initially randomized population after its first fitness evaluation.

Generation 1 contains the population produced by the first evolution, after that population has been evaluated.

Each file should contain:

- Generation number.
- Individual IDs.
- Parent IDs.
- Genome information.
- Fitness values.
- Species information.
- Other information necessary to inspect and reconstruct the historical population.

Generation files are immutable historical records once committed.

The distinction is important: an unevaluated working population is not yet a completed historical generation.

8. Serialization formats

Use MessagePack for all persistence files.

Do not use JSON for generation history or wrap binary genome data in base64.

MessagePack provides compact structured serialization without requiring repeated textual field names or base64 encoding.

Use TOML for human-authored configuration files where appropriate.

Persistence structures should be separated from internal implementation structures so that serialization formats and schemas can evolve independently.

Include explicit format-version information.

Historical files should remain readable across compatible Tyrosine versions, with migration mechanisms considered during implementation planning.

9. Atomic file operations

All file edits must be atomic.

This includes:

- Creating and updating the run manifest.
- Creating and updating run metadata.
- Saving working state.
- Saving generation files.
- Removing or replacing working state.

Use temporary files in the same directory as their destination, followed by flushing, synchronization, and atomic renaming.

For stronger crash durability, synchronize the containing directory after renames.

Never expose partially written historical files.

Evolution must be transactional from the perspective of the running application.

The next population should be constructed separately and only committed once the necessary operations have succeeded.

If persistence fails, Tyrosine must not leave its in-memory population and persistent state inconsistent.

Generation finalization must only remove working state after the evaluated generation has been successfully committed.

10. IPC communication

Use inter-process communication for "tyrosine-server".

The proposed transport:

- Unix domain sockets on Linux and other Unix-like systems.
- Named pipes on Windows.
- Consider the Rust "interprocess" crate for cross-platform support.

Connections should support persistent communication rather than requiring a new connection for every operation.

MessagePack is a natural candidate for IPC serialization as well, although the IPC protocol and persistence format do not have to be coupled.

The server must expose all public library functionality, including primary workflow operations and supported inspection functionality.

Transport errors and application errors should be distinguishable.

The protocol should support structured errors and version negotiation.

11. Public API boundaries

The API should expose capabilities rather than implementation machinery.

Primary public functionality

- Create a population/run.
- Activate a population.
- Activate a partial batch.
- Submit fitness and evolve.
- Submit fitness and finalize a generation.
- Configure evolutionary parameters.

Additional public inspection functionality

- Retrieve run metadata.
- Retrieve generation history.
- Retrieve individual information.
- Retrieve genomes and phenotypes.
- Retrieve species information.
- Follow parent and offspring relationships.
- Inspect historical generations.

Private implementation details

Keep the following private unless a concrete use case justifies exposing them:

- Index caches.
- Innovation bookkeeping internals.
- Species counters.
- Raw population mutation machinery.
- Internal crossover and mutation implementations.
- Species assignment algorithms.
- Compatibility-distance calculations.
- Internal serialization structures.
- Intermediate selection calculations.
- Temporary persistence implementation details.

Expose read-only inspection representations rather than allowing consumers to mutate the active population directly.

The Rust API and IPC API should follow the same public/private boundaries.

12. Error handling

Public operations must return structured errors instead of panicking or relying on assertions.

Examples include:

- Invalid input dimensions.
- Invalid output dimensions.
- Invalid individual or run IDs.
- Invalid fitness-array length.
- Non-finite fitness values.
- Invalid population configuration.
- Persistence failures.
- Serialization/deserialization failures.
- Unsupported file-format versions.
- Invalid or corrupted historical records.
- Evolution failures.

Errors should provide useful context without exposing internal implementation details.

13. Existing implementation considerations

The existing code should be treated as the starting point, not as an API contract.

The implementation currently includes:

- "Population" with species, generation number, innovation tracking, and an index cache.
- "Genome" and its node/connection genes.
- "Phenotype" construction and activation.
- Species assignment and compatibility calculations.
- Fitness-based sorting and reproduction.

The current implementation uses uncontrolled random-number generation in several locations, including initialization, mutation, crossover, and speciation. These must be refactored for deterministic execution.

The current implementation also uses assertions in public operations and internal invariants. These need deliberate error handling.

The existing SQLite persistence approach should be replaced by the proposed file-based MessagePack architecture.

The existing population activation API uses individual indices. The new primary batch API should not require them.

14. Important implementation-planning decisions still open

All of these have since been answered: see IMPLEMENTATION_PLAN.md §2 (design decisions) and §5 (maintainer decisions). In particular, selection is rank-based (§4 above), and finalized runs can always be resumed.

The implementation planner should investigate and recommend:

1. The exact fitness-selection algorithm supporting signed values.
2. The precise MessagePack schemas and versioning strategy.
3. The IPC framing and request/response protocol.
4. How the server manages multiple independent runs and active sessions.
5. The exact RNG implementation and deterministic parallel execution strategy.
6. The transaction and crash-recovery strategy for evolution and finalization.
7. Whether historical generation files should contain complete species snapshots or reconstructible references.
8. Which read-only inspection types should be public.
9. Whether the existing phenotype representation needs substantial performance improvements for batch activation.
10. Testing requirements for reproducibility, persistence recovery, and atomicity.

15. Overall design priorities

The implementation should prioritize, in order:

1. Correctness of NEAT evolution.
2. Complete deterministic reproducibility.
3. Reliable persistence and crash recovery.
4. A simple, efficient population activation/evaluation workflow.
5. A clean Rust API and equivalent IPC interface.
6. Useful historical inspection capabilities.
7. Performance and parallel execution without sacrificing determinism.

The primary workflow must remain straightforward. Tyrosine should handle the complexity of NEAT internally while allowing external applications to focus on their own simulations and fitness functions.
