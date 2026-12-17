# G2 roadmap: the lineage browser

Status: **draft, for the maintainer to decide on** (December 2026). Nothing here is
implemented. Decisions still open are marked **[decide]**; each has a recommended
default.

G2 ([`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) §6, R21) is a separate
application for browsing and managing the lineages of a project. G1 (recurrent networks)
is deferred until after G2.

---

## 1. What it does

1. **Browse.** Projects → lineages → generations → individuals.
2. **Generation table.** One row per individual, with these columns in this order:

   | ID | Fitness | Species | Parents | Born | Position |
   |---|---|---|---|---|---|

   - **ID** comes first, because it is what you refer to an individual by.
   - **Fitness** is the main thing you compare, so it comes next.
   - **Species**, the species' ID. Clicking it opens the species view at that species.
   - **Parents**: none (generation 0), one ID (mutation only), or two (crossover, fitter
     parent first). Each parent ID is a link that opens the generation the parent lived
     in, with the parent's row highlighted.
   - **Born**: the generation the individual first appeared in. An elite carried over
     unchanged keeps its ID, so "Born" is earlier than the generation being shown. Elites
     get a marker.
   - **Position** in the population. It matters only to programs that index by position,
     so it comes last and can be hidden.

   You can sort by fitness (descending by default, ties by position, the same as
   `Generation::ranked`), by ID, and by species. A search box jumps to an ID.
3. **Species view.** The same rows grouped under one header per species, groups ordered
   by share (the best species first, as in `GenerationSummary::best_species`). The header
   shows: species ID, size, mean and best fitness, share, offspring allotted, the
   generation it was created, and the generation it last improved (stagnation).
4. **Individual page.** The genome drawn as a network, its genes as a table, its
   ancestors and descendants, with every ID a link.
5. **Lineage overview.** Best and mean fitness by generation; the number of species and
   their sizes by generation (the usual stacked "speciation" plot); fork origin.
6. **Manage lineages.**
   - Create a lineage from a configuration: a form for every `NeatConfig` field, with
     defaults filled in, and TOML import and export.
   - Fork from a generation (already supported).
   - Delete a lineage, with a confirmation.
7. **Cherry-picked lineages.** A "basket" you can add individuals to from any generation
   of any lineage in the project. "New lineage from basket" creates a lineage whose
   generation 0 is built from those genomes (§3, W2).

**The GUI does not evolve lineages.** Fitness comes from the user's program, so a lineage
created in the GUI is evolved by opening it from that program (`project.lineage(id)`). The
GUI only watches it grow (§4, phase 6). See §5 for a way to run evaluators from the GUI
later.

---

## 2. Architecture: read files directly, write through the server

**Decided (maintainer, December 2026):** the GUI **reads a project's files directly**,
and makes **every change through `tyrosine-server`**.

- **Reading directly:** browsing needs no server. A Python reader decodes the files
  under `<project>/`, read-only and without taking locks. It is the same as a
  `LineageHistory`, so it works while a lineage is being evolved. Every file is written
  to a temporary name and renamed into place, so a reader never sees half a file. The
  reader ignores names containing `.tmp-` and folders starting with a dot.
- **Writing through the server:** creating, forking, deleting and cherry-picking change
  files that another process may be using, and must keep the library's rules (locks,
  atomic commits, genome invariants, the manifest). So they stay in the library, and the
  GUI asks the server to do them.

### 2.1 The Python reader (`tyrosine_files`)

A small, standalone module, decoding the formats of [`persist.rs`](../tyrosine/src/persist.rs):

| File | Encoding | What the GUI takes from it |
|---|---|---|
| `manifest.msgpack` | named fields | the lineage list (a cache: when it disagrees with the folders, list the folders instead) |
| `lineages/<id>/lineage.msgpack` | named fields | inputs, outputs, population size, seed, `NeatConfig`, `forked_from` |
| `lineages/<id>/generations/generation-NNNNNN.msgpack` | **positional** (arrays) | fitness, summary, every individual (ID, parents, species, genome) and every species (members, created, best fitness, last improved) |

Every file is an envelope `{ kind, format_version, tyrosine_version, body }`. The reader
**refuses** a kind or `format_version` it doesn't know, rather than guessing.

Risks, and what we do about them:

- **Positional encoding.** Generation files store their fields by position, so the
  reader must follow the Rust field order exactly. If the order changes, a reader that
  is not updated decodes garbage instead of failing cleanly. To catch that: a test in CI
  writes generations with the library, reads them with the Python reader, and compares
  the result with what the server returns for the same generation. Add a rule to
  `CLAUDE.md`: *a change to a file format in `persist.rs` must bump `format_version` and
  update the Python reader.*
- **What the files don't store.** A species' **share** (mean rank score) and
  **offspring** (after stagnation and apportioning) are computed by the library from
  fitness, not stored. Mean fitness is easy to compute; those two are not.
  **[decide] D1:** recommended, **(a)** store them in each generation file's summary.
  That's a file-format addition with no effect on evolution: the golden hash covers the
  population, not the file. The alternatives: **(b)** reimplement the allocation in
  Python, which is a second copy of subtle code; **(c)** fetch only those two numbers from
  the server; **(d)** leave them out of the GUI.
- **The current (unevaluated) generation** is not stored: the library recomputes it. The
  GUI shows evaluated generations only. That is all the history contains anyway.
- **Networks** are not stored, only genomes. That is enough for drawing.

### 2.2 The UI

**[decide] D2: NiceGUI (recommended)**, written in plain Python, running as a local web
page or in its own window:

- tables with sorting and paging, links, and ECharts charts are built in;
- no JavaScript build step;
- installs with `pip` on Linux, macOS and Windows.

Drawing genomes: feed-forward genomes have no cycles, so a layered layout (inputs on the
left, outputs on the right, hidden nodes by depth) is a short piece of Python that
outputs SVG, with no Graphviz needed. (G1 will need a different layout for cycles.)

**Alternatives:**

- **PySide6 (Qt).** A heavy install; charts and graph drawing take more code.
- **FastAPI + HTMX.** Gives more control, but needs HTML templates.
- **Textual (a terminal UI).** Can't draw genomes.

### 2.3 Where it lives

The GUI goes in `gui/`, as a Python package (`tyrosine-gui`) with its own
`pyproject.toml`. It depends on:

- the reader (`tyrosine_files`), which goes in `clients/python/`;
- the server client, which moves from `examples/python-server-client/tyrosine_client.py`
  into the same package. The example then uses that package.

---

## 3. What tyrosine needs first (writes)

These change [`INTERFACES.md`](INTERFACES.md), the protocol, or the file formats, so each
needs the maintainer's approval (CLAUDE.md). Each one goes into the library, the server,
the Python client and `USER_GUIDE.md` together.

### W1 Delete a lineage

- Library: `Project::delete_lineage(id) -> Result<(), TyrosineError>`. Fails with
  `LineageBusy` if a `Lineage` has it open (any process).
- Protocol: `Op::DeleteLineage { project, lineage } → Done`.
- Commit protocol: take the lock, then rename `lineages/<id>` to `lineages/.deleted-<id>`.
  The rename is the commit. Then remove that folder. Listing and opening ignore dot
  folders, and leftovers are removed later, as stale temporary files are now. Then update
  the manifest.
- Forks copy their files, so they keep working after their source is deleted. Their
  `forked_from` then names a lineage that no longer exists, and the GUI shows it as
  "(deleted)".
- **[decide] D3:** may a deleted lineage's ID be reused? IDs are claimed as "the next
  free folder", so deleting the newest lineage would free its ID for the next one.
  Recommended: **never reuse IDs**. Keep `.deleted-<id>` markers, or a counter in the
  manifest, so that an old `forked_from` can never point at an unrelated lineage.

### W2 A new lineage from cherry-picked individuals

**Decided (maintainer):** a cherry-picked lineage is **a fresh start**. It begins from
the chosen genomes with its own new seed, and is deterministic *from that point on*: the
same picks, config and seed give the same lineage. It does **not** need to be
reproducible from the original lineages' seeds. Its history starts at its own
generation 0, and ancestry stops there.

- Library: `Project::create_lineage_from(config, picks: &[Pick]) -> Result<Lineage, _>`,
  where `Pick { lineage, generation, individual }` names an evaluated individual in the
  same project. Protocol: `Op::CreateLineageFrom { project, config, picks } →
  LineageId`. The GUI sends picks (or, with the D5 alternative, genomes) and a seed
  (random by default, shown and editable).
- **Renumbering is still needed, and not for determinism.** Innovation numbers and
  hidden node IDs are assigned separately in each lineage (`innovation.rs`), so the same
  number can mean unrelated genes in two lineages. Mixed unchanged, crossover would
  line up unrelated genes and speciation would compare nonsense. The fix:
  - keep the bias, input and output node IDs;
  - give the hidden nodes of each *source lineage* new IDs, with one mapping per source,
    so individuals from the same source still line up;
  - give every connection its innovation number from the new lineage's tracker.

  All picks must have the same number of inputs and outputs as `config` (otherwise a new
  `PickShape` error).
- **Generation 0** is the picks, in basket order, followed by filler up to
  `population_size`. It is then speciated as usual. **[decide] D4:** what fills the rest.
  Recommended: mutated copies of the picks in round-robin order. Alternatives: random new
  genomes, or the picks repeated without mutation.
- **Storage.** The library recomputes generation 0 when a lineage has no generation
  files yet, so the picked genomes (already renumbered) are stored in `lineage.msgpack`
  as a new optional field. That file uses named fields, so this is a backward-compatible
  addition. Also stored there: a plain record of where each pick came from, for display
  only. The new lineage never reads its sources again, so deleting them changes nothing.
  **[decide] D5:** keep that record (recommended), or drop it.
- Picked individuals get new IDs and `Parents::None`, like any generation-0 individual.
- Golden hash: unchanged (it doesn't use this).

### W3 The default configuration

`Op::DefaultConfig → LineageConfig`, so the GUI's configuration form doesn't hard-code
fields that the library may change. Validation stays in the library: the GUI sends the
form, and shows the server's error if it is rejected. (The reader could take the fields
from any `lineage.msgpack`, but a new project has none.)

### W4 A Python client package

Move `tyrosine_client.py` into `clients/python/` next to the reader, with tests, and make
the example use it. Creating a lineage opens it in that server session and holds its
lock, so the GUI closes it at once (`CloseLineage`), and the user's program can then open
it.

Dropped from the earlier draft because direct reading makes them unnecessary: a
per-generation summaries request (the reader decodes summaries, and can skip the rest of
the file like `GenerationSummaryOnly` does), and a "locate an individual" request (the
reader scans IDs, like `GenerationIds`).

---

## 4. Phases

Each phase ends with something usable. Acceptance criteria follow each.

1. **Reader and skeleton.** `tyrosine_files` with the CI cross-check (§2.1), and D1 if
   (a). A GUI that opens a project folder and lists its lineages. *Acceptance:* the reader
   decodes every file of a project made by `examples/xor.rs` and agrees with the server
   on every generation; it refuses an unknown `format_version`; it runs on Linux, macOS
   and Windows.
2. **Generation table and species view** (§1 items 2–3). *Acceptance:* sorting by
   fitness matches `Generation::ranked`; every parent link lands on the right row; the
   species groups agree with the species records; elites are marked.
3. **Individual page and overview** (§1 items 4–5). *Acceptance:* the drawn genome has
   exactly the enabled connections of the genome, disabled ones shown dimmed; the
   charts match the summaries; ancestry matches `LineageHistory::ancestry`.
4. **Writes: W1, W3, W4, then management** (§1 item 6). *Acceptance:* a lineage created
   in the GUI can be opened and evolved by the user's program at once (the GUI does not
   keep it locked); deleting a lineage that is being evolved is refused with a clear
   message.
5. **W2, then cherry-picking** (§1 item 7). *Acceptance:* the same picks, config and seed
   give a bit-identical lineage; generation 0 shows the picks first; two picks from the
   same source still share their matching genes (same innovation numbers); the new
   lineage is unaffected by deleting its sources.
6. **Live view.** A lineage being evolved elsewhere refreshes as new generation files
   appear (polling the folder). *Acceptance:* the overview grows while `examples/xor.rs`
   runs.

---

## 5. Other things to plan

- **Running evaluators from the GUI.** A project could register commands (for example
  `python my_eval.py --lineage {id}`) that the GUI starts and stops. Then "create, then
  evolve" happens without leaving the GUI. Recommended for after phase 6.
- **Names and notes for lineages.** IDs like `000007` are hard to tell apart. An optional
  `name` and `notes` in `lineage.msgpack`, editable from the GUI through the server. This
  is a file-format change.
- **Comparing two individuals.** A side-by-side gene alignment showing matching,
  disjoint and excess genes and their compatibility distance. Helpful for understanding
  speciation.
- **Exporting.** A genome as DOT/SVG/JSON, a configuration as TOML, a generation table as
  CSV.
- **Projects.** Create and delete whole projects. Deleting needs every lineage in it to
  be closed; this is W1 for a whole folder.
- **Large populations and long lineages.** Tables with thousands of rows need paging.
  Charts over thousands of generations need a summaries cache, because every generation
  file is read once just for its summary.
- **Remote use.** Direct reading needs the files on the same machine (or a shared
  folder), and the server is local-socket only. Out of scope.

## 6. Out of scope for G2

Recurrent networks (G1), evaluating fitness inside the GUI, and editing genomes by hand.
