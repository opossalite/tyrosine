# G2 roadmap: the lineage browser

Status: **approved by the maintainer** (December 2026). All phases (§4)
are done; §5 has ideas for later. The program is `tyrosine-manager` (a working name).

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
   of any lineage **in any project**. "New lineage from basket" creates a lineage whose
   generation 0 is built from those genomes (§3, W2), and they evolve anew from there.
   The numbers of inputs and outputs and the population size are filled in from the picks.

   The main use (maintainer, December 2026): take completely unrelated individuals that
   evolved to do roughly the same task, and let them compete in one new environment. The
   environment is the user's program, as always, and it is up to the user that it suits
   every pick.
8. **Founder view**, for a cherry-picked lineage. The picks are its *founders*.
   - **Head to head:** the founders ranked by their fitness in generation 0, where they
     are all scored unchanged in the same environment. Each shows where it came from
     (project, lineage, generation, ID) and its fitness there. That old fitness is for
     information only: scores from different environments are not comparable.
   - **Who is winning:** for each generation, how many individuals descend from each
     founder, as a stacked plot. Crossover can give an individual several founders; it
     then counts as an equal part of each.

9. **Try a network.** On the individual page, a slider or number box for each input and
   the outputs updating live. It needs no program and no server.
10. **Share.** See the goal below.

**Goal: sharing is easy** (maintainer, December 2026). Someone who sees an interesting
individual or generation can give it to another person, who sets it up on their own
computer and plays with it. The whole workflow:

1. *Sender:* click **Share…** on an individual or a generation, and save **one file**
   (`fast-walker.tyrosine`). Send it any way you like, and say what the inputs and outputs
   mean.
2. *Receiver:* **File → Open shared file**, or drop the file on the window. Before
   anything is saved, it shows the networks inside, with sliders to try them.
3. *Receiver:* **Start a lineage from this** makes a normal lineage in a project of their
   choice, ready for their own program to open and evolve. The same works from code,
   without the manager.

The design is W5 (§3).

**The GUI does not evolve lineages.** Fitness comes from the user's program, so a lineage
created in the GUI is evolved by opening it from that program (`project.lineage(id)`). The
GUI only watches it grow (§4, phase 7). See §5 for a way to run evaluators from the GUI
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

- **Which server:** the manager starts one of its own when it first changes something, and
  stops it when it closes. A server that the user runs is not in the way, because the locks
  are on the files. The manager's server gets a temporary root folder with a link to every
  project it is asked about. So projects outside Tyrosine's folder can be managed too, and
  picks can come from anywhere.

### 2.1 The Python reader (`tyrosine_manager/files.py`)

A small module, decoding the formats of [`persist.rs`](../tyrosine/src/persist.rs):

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
  **Decided, D1:** the files stay as they are, and the reader recalculates both in Python.
  The code repeats `Population::allocate` and `selection.rs` operation by operation, and
  the CI test compares the results bit for bit, so the two cannot drift apart unnoticed.
- **The current (unevaluated) generation** is not stored: the library recomputes it. The
  GUI shows evaluated generations only. That is all the history contains anyway.
- **Networks** are not stored, only genomes. That is enough for drawing.

### 2.2 The UI

**Decided, D2: a native Qt app, with PySide6.** The maintainer asked for what people
prefer on Linux. Qt is one of the two usual toolkits there (KDE's), works on every
desktop, and also runs on macOS and Windows. The other one, GTK 4 (GNOME's), is hard to
install outside Linux.

- Tables with sorting, links and custom drawing are built in, and so is SVG export.
- It installs with `pip`. `PySide6-Essentials` is enough (about 250 MB installed).
- Charts: `QtCharts` is in the much larger `PySide6-Addons`. The charts here are simple
  lines and stacked areas, so draw them with `QPainter`, or decide otherwise in phase 3.

Drawing genomes: feed-forward genomes have no cycles, so a layered layout (inputs on the
left, outputs on the right, hidden nodes by depth) is a short piece of Python, with no
Graphviz needed. (G1 will need a different layout for cycles.)

### 2.3 Where it lives

In `tyrosine-manager/`, a Python package with its own `pyproject.toml` that contains the
reader. The server client stays in `examples/python-server-client/` (decided). From phase
4 the manager installs it from there as a dependency, instead of keeping a copy.

---

## 3. What tyrosine needed first (writes)

These added to the interfaces; the exact form is in
[`INTERFACES.md`](INTERFACES.md) §7. Each one goes into the library, the server,
the Python client and `USER_GUIDE.md` together.

### W1 Delete a lineage

- Library: `Project::delete_lineage(id) -> Result<(), TyrosineError>`. Fails with
  `LineageBusy` if a `Lineage` has it open (any process).
- Protocol: `Op::DeleteLineage { project, lineage } → Done`.
- Commit protocol: take the lock, then delete `lineage.msgpack`. That is the commit: a
  folder without it is already not a lineage. Then delete the rest, and update the
  manifest. (Renaming the folder instead would fail on Windows while the lock file in it
  is open.) *Open* must check again that `lineage.msgpack` exists after taking the lock.
- Forks copy their files, so they keep working after their source is deleted.
- **Decided, D3:** a deleted lineage's ID may be used again, and no list of old IDs is
  kept. To keep a fork's origin clear, every lineage stores the date it was created
  (`created_at`; for a fork, the date of the fork). If the lineage that a fork names was
  created *after* the fork, it is a different one, and the GUI shows the origin as
  "(deleted)".

### W2 A new lineage from cherry-picked individuals

**Decided (maintainer):** a cherry-picked lineage is **a fresh start**. It begins from
the chosen genomes with its own new seed, and is deterministic *from that point on*: the
same picks, config and seed give the same lineage. It does **not** need to be
reproducible from the original lineages' seeds. Its history starts at its own
generation 0, and ancestry stops there.

- Library: `Project::create_lineage_from(config, picks) -> Result<Lineage, _>`,
  where `Pick { source: &LineageHistory, generation, individual }` names an evaluated
  individual of any lineage. A `LineageHistory` already knows its project, so picks may
  come from **different projects**. Protocol: `Op::CreateLineageFrom { project, config,
  picks } → LineageId`, where `project` is where the new lineage goes and each pick is
  `{ project, lineage, generation, individual }`. The GUI sends picks and a seed (random
  by default, shown and editable). The server only sees projects under its own `--root`,
  so all picks must come from there; the library has no such limit.
- **Renumbering is still needed, and not for determinism.** Innovation numbers and
  hidden node IDs are assigned separately in each lineage (`innovation.rs`), so the same
  number can mean unrelated genes in two lineages. Mixed unchanged, crossover would
  line up unrelated genes and speciation would compare nonsense. The fix:
  - keep the bias, input and output node IDs;
  - give the hidden nodes of each *source lineage* new IDs, with one mapping per source,
    so individuals from the same source still line up. A source is a project *and* a
    lineage: `000001` exists in most projects;
  - give every connection its innovation number from the new lineage's tracker, then sort
    each genome's connections by it again.

  Picks from unrelated sources therefore share only their direct input-to-output genes.
  Their hidden structure counts as different, which is correct: it evolved separately.
- **Different numbers of inputs and outputs. Decided (maintainer), D6:** the new lineage
  needs **at least** as many inputs as the pick with the most inputs, and at least as many
  outputs as the pick with the most outputs. More is allowed; fewer is refused (a new
  `PickShape` error), because removing an input would cut connections and change the
  network. The GUI fills in the smallest allowed numbers and does not let you go below
  them. A smaller pick's inputs become the first inputs of the new lineage, and its
  outputs the first outputs. This moves node IDs (an output's ID depends on the number of
  inputs), so it is part of the renumbering. Extra inputs start unconnected, and extra
  outputs constant, until evolution connects them. The GUI notes which picks are smaller,
  and reminds the user that input 1 must mean the same thing to every pick.
- **Activation functions, D7: no longer an issue.** Every network uses `tanh`, and a
  lineage evolved with another function cannot be opened, so it cannot be picked from.
- **Generation 0** is the picks, unchanged, with the IDs `0..n`, followed by mutated
  copies of them in round-robin order up to `population_size` (**decided, D4**). So the
  founder of generation-0 individual `i` is pick `i % n`, and when the size does not
  divide evenly the first picks get one copy more. Generation 0 is **not evaluated**: the
  user's program scores it first, so the founders compete on equal terms and no fitness
  is carried over from the sources.
- **One species per pick. Decided (maintainer), D9.** Every pick founds its own species,
  even when two picks are similar, and its copies join it, so the species' sizes follow
  from the population size. From generation 1 on, speciation works as in any lineage.
- **Population size. Decided (maintainer):** whatever the user wants. The only limit is
  that every pick must fit, so it cannot be less than the number of picks. The GUI fills
  in a suggestion (10 per pick, but at least 150, rounded up to a multiple of the number
  of picks) and may show advice, but never blocks a choice. The advice worth showing is
  for fewer than 6 individuals per pick: a species keeps its champion unchanged only if it
  has more than `elitism_min_size` (5) members, so in smaller ones even the best network
  is replaced by mutated children.
- **Automatic compatibility threshold. Decided, D8, and the range measured (below).**
  With the default threshold (3.0), the founders' species can merge at once in generation
  1. For genomes of 20 or more connections the distance is divided by the genome's size,
  so two equally large genomes with *nothing* in common are only about 2.0 apart. The
  suggested configuration uses the smallest distance between any two picks, kept between
  1.0 and 3.0. The lower limit stops near-identical picks from splitting everything into
  tiny species; such picks may merge. This only chooses a value for an existing setting,
  so no evolution rule changes. Measured with 5 picks from lineages evolved for 15 to 120
  generations, 6 times each: with the automatic value all 5 species were still there after
  the first generation in every run, and 4.2 to 5.0 on average after five. With 3.0, only
  1.5 to 3.0 survived the first generation when the picks were large. With 0.5 there were
  about 100 tiny species.
- **Suggested configuration.** The library computes these automatic values, so that every
  client gets the same ones: `LineageConfig::for_picks(&[Pick])`, and
  `Op::SuggestConfig { picks } → LineageConfig`. The GUI uses the result to fill in its
  form.
- **Storage.** The library recomputes generation 0 when a lineage has no generation
  files yet, so the picked genomes (already renumbered) are stored in `lineage.msgpack`
  as a new optional field, with a record of where each came from (**decided, D5**). The
  record is for display only: the new lineage never reads its sources again, so deleting
  them changes nothing.
- Picked individuals get new IDs and `Parents::None`, like any generation-0 individual.
- Golden hash: unchanged (it doesn't use this).

### W3 The default configuration

`Op::DefaultConfig → LineageConfig`, so the GUI's configuration form doesn't hard-code
fields that the library may change. Validation stays in the library: the GUI sends the
form, and shows the server's error if it is rejected. (The reader could take the fields
from any `lineage.msgpack`, but a new project has none.)

### W4 Names and notes

Decided: every lineage can have a name ("fast walker") and notes, set from the GUI.

- They go in a file of their own, `lineages/<id>/label.msgpack`. `lineage.msgpack` is then
  still written only once, and changing a name needs no lock: it works while the lineage
  is being evolved. If two programs change it at once, the last one wins.
- Forks and cherry-picked lineages start without a name.

### W5 Sharing

The exact interface is in `INTERFACES.md` §7.5.

- **One idea: a shared file always becomes a new lineage** whose generation 0 is what was
  shared. This is W2 with the genomes coming from a file, so W5 is built after it, and
  everything that works on a lineage works on an imported one.
  - *An individual:* generation 0 is that individual at position 0, followed by mutated
    copies, exactly like a cherry-picked lineage with one pick. The receiver can change
    the population size.
  - *A generation:* generation 0 is all its individuals at the same positions, in the same
    species. The population size is fixed by the file.
- **Decided, D10: a shared generation starts fresh.** The receiver's program
  scores it first, and the records of when each species last improved start again. The
  sender's fitness is shown for information only, as with founders (W2). If the records
  were kept, a receiver whose program scores differently could see good species die out:
  they could never beat a record from another scoring scale. The cost: it is not an exact
  continuation of the sender's run. The seed is in the file, so every receiver with the
  same scoring gets the same results as the others.
- **Decided, D11: the file does not describe the task.** It holds only what Tyrosine needs.
  What the inputs and outputs mean, and which program scores the networks, is for the
  sender to tell the receiver.
- **Decided, D12: include the sliders** (§1 item 9), as a small extra. The GUI computes the
  network in Python; the last digits may differ from the library's, which does not matter
  here.
- **File:** kind `tyrosine.shared`, version 1, named fields: the genomes and species, the
  configuration, and where it came from (lineage, generation, ID and
  fitness, for display). It has no paths, no project name and nothing else about the
  sender's computer.
  An individual takes a few KB. One generation took 60 KB (2 inputs, 150 individuals,
  generation 100) to 0.9 MB (24 inputs, 500 individuals, generation 200). The complete
  history of the same lineages took 4 to 160 MB, which is why it is not included.
- **Files from strangers are untrusted.** The library checks every genome as it does when
  loading (`Genome::validate`), and before that refuses absurd sizes (a file that claims
  4 billion inputs must not use up the memory). Importing always makes a new lineage and
  never changes an existing one.
- *Out of scope:* sharing a whole lineage with its history, a website or gallery of shared
  networks, and starting the manager by double-clicking a file.

Creating a lineage opens it in that server session and holds its lock, so the GUI closes
it at once (`CloseLineage`), and the user's program can then open it.

Dropped from the earlier draft because direct reading makes them unnecessary: a
per-generation summaries request (the reader decodes summaries, and can skip the rest of
the file like `GenerationSummaryOnly` does), and a "locate an individual" request (the
reader scans IDs, like `GenerationIds`).

---

## 4. Phases

Each phase ends with something usable. Acceptance criteria follow each.

1. **Reader and skeleton. Done** (December 2026). The reader with its cross-check
   (`tests/test_files.py`), and a window that lists projects and their lineages.
   *Acceptance:* the reader agrees with the server on every lineage, generation and
   genome of a project with XOR runs, forks, ties and stagnating species; it refuses an
   unknown `format_version`; it runs on Linux, macOS and Windows (CI).
2. **Generation table and species view. Done** (December 2026; §1 items 2–3). *Acceptance:* sorting by
   fitness matches `Generation::ranked`; every parent link lands on the right row; the
   species groups agree with the species records; elites are marked.
3. **Individual page and overview. Done** (December 2026; §1 items 4–5 and 9). *Acceptance:* the drawn genome has
   exactly the enabled connections of the genome, disabled ones shown dimmed; the
   charts match the summaries; ancestry matches `LineageHistory::ancestry`.
4. **Writes: W1, W3, W4, then management. Done** (December 2026; §1 item 6). *Acceptance:* a lineage created
   in the GUI can be opened and evolved by the user's program at once (the GUI does not
   keep it locked); deleting a lineage that is being evolved is refused with a clear
   message.
5. **W2, then cherry-picking and the founder view. Done** (December 2026; §1 items 7–8). *Acceptance:*
   - the same picks, config and seed give a bit-identical lineage, and generation 0's
     individuals `0..n` are the picks;
   - two picks from the same source still share their matching genes (same innovation
     numbers), and lineages with the same ID in two projects are kept apart;
   - every pick, including a smaller one (D6), gives the outputs it gave in its source.
     Compare with a small tolerance: a network
     sums its inputs in innovation order, so renumbering can change the last bits;
   - a lineage founded from unrelated sources keeps every genome invariant over many
     generations;
   - generation 0 has exactly one species per pick, holding that pick and its copies, for
     any population size from the number of picks upwards;
   - fewer inputs or outputs than the largest pick has is refused;
   - with the suggested configuration, unrelated large picks do not all merge into one
     species in generation 1;
   - the founder shares of each generation add up to the population size;
   - the new lineage is unaffected by deleting its sources.
6. **W5: sharing. Done** (December 2026; §1 item 10). *Acceptance:*
   - an individual and a generation shared from one Tyrosine folder can be imported into an
     empty one and evolved there, both from the GUI and from code alone;
   - the shared individual is at position 0 and gives bit-identical outputs; in a shared
     generation every individual does, and the species are the same;
   - importing the same file twice gives two lineages that evolve identically when they
     are scored the same;
   - damaged, oversized and newer-version files are refused with a clear message, and
     leave nothing behind;
   - no path or project name of the sender is in the file.
7. **Live view. Done** (December 2026). A lineage being evolved elsewhere refreshes as new generation files
   appear (polling the folder). *Acceptance:* the overview grows while `examples/xor.rs`
   runs.

---

## 5. Other things to plan

- **Running evaluators from the GUI.** A project could register commands (for example
  `python my_eval.py --lineage {id}`) that the GUI starts and stops. Then "create, then
  evolve" happens without leaving the GUI. Recommended for after phase 7.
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
