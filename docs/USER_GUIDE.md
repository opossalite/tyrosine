# Tyrosine user guide

Tyrosine evolves neural networks with NEAT (NeuroEvolution of Augmenting Topologies).
You give it a task by scoring networks; it breeds better networks, growing their
structure as needed.

There are two ways to use it:

| | Use it when |
|---|---|
| **The Rust library** (`tyrosine`) | your program is written in Rust. |
| **The server** (`tyrosine-server`) | your program is in Python or any other language, or several programs should share one store of runs. The server runs on the same machine and does the evolution; your program talks to it over a local socket. |

Both give the same results: the same seed, settings and fitness values produce the same
networks, on every operating system.

Complete, runnable example projects are in [`examples/`](../examples/):
[`rust-library`](../examples/rust-library/),
[`python-server-client`](../examples/python-server-client/) and
[`rust-server-client`](../examples/rust-server-client/).

Contents:

1. [How evolution works in Tyrosine](#1-how-evolution-works-in-tyrosine)
2. [Using the Rust library](#2-using-the-rust-library)
3. [Using the server](#3-using-the-server)
4. [Where your runs are saved, and managing them](#4-where-your-runs-are-saved-and-managing-them)
5. [The server protocol, for writing a client](#5-the-server-protocol-for-writing-a-client)
6. [Troubleshooting](#6-troubleshooting)

---

## 1. How evolution works in Tyrosine

A **run** is one evolution experiment: a population of networks plus its history. Runs
are kept in **projects**: a project is a folder that holds any number of runs, for
example every attempt at one task. Each round of a run is a **generation**, and every
generation follows the same loop:

1. **Activate**: feed inputs to the networks and read their outputs. You decide what the
   inputs are: a dataset, a game state, a simulation step.
2. **Score**: compute one **fitness** value per network. Higher is better. Any finite
   number works, including negatives; only the order matters.
3. **Evolve**: hand the fitness values to Tyrosine. It saves the generation, then breeds
   the next one from the best networks.

Repeat until a network is good enough. Tyrosine never runs your task itself: it only
activates networks when you ask, and evolves when you hand it fitness values.

Some terms:

- **Position**: an individual's index in the current generation, `0..population_size`.
  Inputs, outputs and fitness values are always in position order. Positions are only
  valid for one generation.
- **Individual ID**: a number that names an individual for good. A network that survives
  unchanged into the next generation (an elite) keeps its ID.
- **Species**: groups of similar networks. NEAT protects new structures by letting
  networks compete mostly within their species.
- **Seed**: the starting point of the random choices. The same seed, settings and
  fitness values always give the same run.
- **Inputs and outputs**: every network has `num_inputs` inputs plus one extra *bias*
  input that is always 1 (Tyrosine adds it; don't include it yourself), and
  `num_outputs` outputs. With the default activation function, outputs are between 0
  and 1.

Networks are feed-forward: they have no memory between activations. If a task needs
memory (for example, it hides velocities and the network must infer them), give the
network the information as inputs.

---

## 2. Using the Rust library

### 2.1 Install

You need Rust 1.89 or newer ([rustup.rs](https://rustup.rs)). In your project:

```sh
cargo add tyrosine
```

or in `Cargo.toml`:

```toml
[dependencies]
tyrosine = "0.10"
```

Optional: the `parallel` feature activates large populations on all CPU cores
(`tyrosine = { version = "0.10", features = ["parallel"] }`). It gives exactly the same
results. It helps from a few hundred individuals or larger networks on; for small ones
it is slower.

### 2.2 A first run

```rust
use tyrosine::{GenerationReport, Network, Project, Run, RunConfig, TyrosineError};

const XOR: [([f64; 2], f64); 4] =
    [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)];

fn main() -> Result<(), TyrosineError> {
    // The project: the folder where runs are saved (created if missing). See 2.4.
    let project: Project = Project::open_or_create("my-project")?;

    // What to evolve: networks with 2 inputs and 1 output, 150 of them, from seed 1.
    // Everything else keeps its default (see 2.3).
    let config: RunConfig = RunConfig::new(2, 1).population(150).seed(1);

    // A new run in the project. Every generation is saved as soon as it is evolved.
    let mut run: Run = project.create_run(config)?;
    println!("run ID: {}", run.id()); // "000001": keep it to resume the run later

    for _ in 0..300 {
        // Score every network: how close it gets to XOR on the four cases (higher is
        // better). Tyrosine saves the generation, then breeds the next one.
        let report: GenerationReport = run.evolve_with(|network: &Network| {
            let error: f64 = XOR
                .iter()
                .map(|(inputs, target)| (network.activate(inputs)[0] - target).abs())
                .sum();
            4.0 - error
        })?;
        println!("generation {}: best {:.3}", report.generation, report.best_fitness);

        if report.best_fitness > 3.9 {
            // report.best is a copy of the best network, to use or to draw.
            std::fs::write("winner.dot", report.best.to_dot()).expect("can write winner.dot");
            break;
        }
    }
    Ok(())
}
```

`evolve_with` calls your function once per network, in order, then evolves with the
values it returned. It returns a `GenerationReport` on the generation it scored:
`generation`, `best_fitness`, `mean_fitness`, `num_species` and `best` (the network).
The results are exactly the same as scoring the networks yourself (below).

A `Network` is a standalone value: `network.activate(&inputs)` gives its outputs, and
`network.to_dot()` draws it for [Graphviz](https://graphviz.org)
(`dot -Tpng winner.dot -o winner.png`). `activate` panics if `inputs` has the wrong
length, like indexing past the end of a slice; `network.try_activate(&inputs)` returns
an error instead.

**Scoring the networks yourself.** When networks can't be scored one at a time (they
play against each other, or a simulation steps them all together), activate them
yourself and hand Tyrosine the fitness values:

- `run.activate_all(&inputs)`: every network at once, one row of inputs per network, in
  position order (positions are `0..population_size`). With the `parallel` feature,
  this runs on all cores.
- `run.activate_all_flat(&inputs, &mut outputs)`: the same with flat, preallocated
  buffers (`population_size × num_inputs` in, `population_size × num_outputs` out). The
  fastest.
- `run.activate(position, &inputs)`: one network.
- `run.network(position)?`: a copy of one network, to keep or to use from another
  thread.
- `run.evolve(&fitness)?`: one fitness value per network, in position order. It saves
  the generation and breeds the next.

```rust
let inputs: Vec<Vec<f64>> = vec![vec![1.0, 0.0]; 150];   // one row per network
let outputs: Vec<Vec<f64>> = run.activate_all(&inputs)?;
let fitness: Vec<f64> = outputs.iter().map(|row| row[0]).collect();
run.evolve(&fitness)?;
```

### 2.3 Settings

A run is described by two types:

- **`RunConfig`** is *what the run is*: `num_inputs` and `num_outputs` (the shape of
  every network, given by your task), `population_size`, `seed`, and `neat`. A run
  stores its `RunConfig` and keeps it for good: reopening or forking it always uses the
  original.
- **`NeatConfig`** (the `neat` field) is *how evolution behaves*: the algorithm's
  tuning, such as mutation rates, how species form and how stagnant species are culled.
  The defaults follow the NEAT papers and are a good start.

`RunConfig::new(num_inputs, num_outputs)` starts from the defaults: a population of
150, seed 0 and the default `NeatConfig`. Chain what you want to change:

```rust
let config = RunConfig::new(2, 1)
    .population(300)
    .seed(7)
    .neat(NeatConfig {
        add_node_rate: 0.05,      // change only what you need...
        target_species: Some(10),
        ..NeatConfig::default()   // ...and keep the defaults for the rest
    });
```

`RunConfig` is also a plain struct with public fields, if you prefer to write it out.

Every setting is documented on
[`NeatConfig`](https://docs.rs/tyrosine/latest/tyrosine/struct.NeatConfig.html). The
ones you are most likely to touch:

| Setting | Default | What it does |
|---|---|---|
| `compatibility_threshold` | 3.0 | How different two networks must be to belong to different species. Lower: more species. |
| `target_species` | none | Set it (say, `Some(10)`) to adjust the threshold automatically each generation to keep about that many species. |
| `add_node_rate` | 0.03 | Chance per offspring of gaining a node. |
| `add_connection_rate` | 0.05 | Chance per offspring of gaining a connection. |
| `weight_mutation_rate` | 0.8 | Chance per offspring that its weights are changed. |
| `species_stagnation_limit` | 15 | Generations without improvement before a species stops reproducing (0: never). |
| `activation` | `SteepSigmoid` | The activation function: `SteepSigmoid`, `Sigmoid`, `Tanh`, `Relu` or `Identity`. |

Settings can also come from a TOML file, which is convenient for experiments:

```toml
# tyrosine.toml
num_inputs = 2
num_outputs = 1
population_size = 150
seed = 1

[neat]            # optional; anything missing keeps its default
add_node_rate = 0.05
target_species = 10
```

```rust
let config = RunConfig::from_toml_file("tyrosine.toml")?;
```

A misspelled setting is an error, not silently ignored. A run stores its own copy of its
settings, so changing the file or Tyrosine's defaults never affects an existing run.

### 2.4 Projects: saving, resuming and forking runs

A **project** is a folder of runs. You choose where it is, in one of two ways:

- **A named project in Tyrosine's default location**: `Project::named("xor")?` opens
  the folder `projects/xor` inside Tyrosine's data folder (the table in
  [section 3.2](#32-start-it)), creating it if needed. This is where `tyrosine-server`
  keeps its projects, so a project made this way can also be used through the server,
  and the other way round. Names are 1 to 64 letters, digits, `-` or `_`.
- **Any folder you name**: `Project::open_or_create("experiments/xor")?`. Relative paths
  are relative to where your program runs.

```rust
let project: Project = Project::named("xor")?;   // or: Project::open_or_create("experiments/xor")?
```

For a folder you name, there are three ways to get the project, depending on what you
expect to find:

| Call | If the project exists | If it does not |
|---|---|---|
| `Project::open_or_create(path)` | opens it | creates it |
| `Project::create(path)` | error `ProjectExists` | creates it |
| `Project::open(path)` | opens it | error `ProjectNotFound` |

A folder that already holds other files can become a project: Tyrosine only adds its own
`runs/` folder and `manifest.msgpack` file.

Inside a project:

- **New run**: `project.create_run(config)?`. Runs are numbered in order, `000001`,
  `000002`, ...; `run.id()` gives the ID. Keep it: it is how you resume the run.
- **Stop at any time.** Every generation is saved as soon as you call `evolve`. Even if
  your program crashes or is killed, the run is intact. At most the generation you were
  evaluating is lost (it is recomputed).
- **Resume**: `project.open_run("000001")?` continues where the run stopped, from this
  program or any other.
- **Finish cleanly**: `run.finish(&fitness)?`, in place of `evolve` for the last
  generation, saves that generation's fitness without breeding another, and ends the
  session. (Just dropping the run is safe too; it only loses the fitness of the
  generation in progress.) The run can still be
  reopened and continued.
- **Fork**: `project.fork_run("000001", 30)?` starts a new run from generation 30 of
  run 000001, for example to try a different fitness function from that point. The
  original is not changed. Submitting the same fitness values as the original
  reproduces it exactly.
- A run can be open in only one place at a time. Opening it twice (in one program or
  two) gives the error `RunBusy`.

`Run::new(config)` makes a run that belongs to no project and saves nothing: it is gone
when your program ends. Use it for tests and quick experiments.

### 2.5 Looking at runs

While a run is open:

- `run.info()`: ID, generation, number of species, settings.
- `run.individuals()`, `run.individual(position)`: IDs, parents, species, fitness.
- `run.genome(position)`: the network's nodes and connections. `genome.to_dot()` turns
  it into a [Graphviz](https://graphviz.org) diagram: save it as `winner.dot` and run
  `dot -Tpng winner.dot -o winner.png`.
- `run.species()`: the species and their members.

A project's saved runs, also while another program is running them. Reading never
changes anything:

```rust
for run in project.runs()? {
    println!("{}: latest generation {:?}", run.id, run.latest_generation);
}
let generations: Vec<u64> = project.generations("000001")?; // [0, 1, 2, ...]
let record = project.generation("000001", 10)?; // everything about generation 10
println!("best fitness {}", record.summary.best_fitness);
let lineage = project.lineage("000001", 4321)?; // ancestors and descendants of individual 4321
```

`Project::list_in_root(root)` lists the named projects in a root folder, for example
`Project::list_in_root(Project::default_root().unwrap())` for the default location.

### 2.6 Errors

Every fallible call returns `Result<_, TyrosineError>`. Mistakes in your input (wrong
number of inputs or fitness values, a NaN fitness, a bad setting) are errors, never
panics, and leave the run unchanged. `error.code()` gives a stable name such as
`"fitness_length"`, handy for logs.

---

## 3. Using the server

### 3.1 Install

You need Rust 1.89 or newer to build the server: install it from
[rustup.rs](https://rustup.rs). Then:

```sh
cargo install tyrosine-server
```

This builds the `tyrosine-server` program and puts it in `~/.cargo/bin` (on Windows,
`%USERPROFILE%\.cargo\bin`), which rustup adds to your `PATH`. To install the newest
development version instead:

```sh
cargo install --git https://github.com/opossalite/tyrosine tyrosine-server
```

Check that it works with `tyrosine-server --version`. To update later, run the same
install command again; to remove it, `cargo uninstall tyrosine-server`.

For large populations, `cargo install tyrosine-server --features parallel` builds it
with multi-core activation.

### 3.2 Start it

```sh
tyrosine-server
```

It prints where it keeps projects and where it listens, then waits for programs to
connect:

```text
tyrosine-server 0.10.0 serving /home/you/.local/share/tyrosine on /run/user/1000/tyrosine.sock
```

Clients work in **projects**, named folders of runs (see [section 2.4](#24-projects-saving-resuming-and-forking-runs)).
The server keeps each project in `projects/<name>/` inside its root folder. By default,
the root is Tyrosine's default location, your system's folder for application data:

| System | Default root |
|---|---|
| Linux | `~/.local/share/tyrosine` (or `$XDG_DATA_HOME/tyrosine` if that is set) |
| macOS | `~/Library/Application Support/tyrosine` |
| Windows | `%LOCALAPPDATA%\tyrosine`, usually `C:\Users\<you>\AppData\Local\tyrosine` |

To keep them somewhere else, for example on a bigger disk, pass `--root`:
`tyrosine-server --root ~/experiments/tyrosine`. Use the same folder every time to see
the same projects. Rust programs that use the library with `Project::named` see
the same projects as a server started without `--root`.

| Option | Meaning |
|---|---|
| `--root <dir>` | Where projects are saved, each in `projects/<name>/` (created if missing). Default: the folder in the table above. See [section 4](#4-where-your-runs-are-saved-and-managing-them). |
| `--socket <name>` | Where to listen. Default: `$XDG_RUNTIME_DIR/tyrosine.sock` on Linux, `tyrosine.sock` in the temporary directory on macOS, and the named pipe `\\.\pipe\tyrosine` on Windows (give just the name, e.g. `--socket tyrosine2`). Clients use the same default, so you only need this to run several servers. |
| `-h`, `--help` / `-V`, `--version` | Help and version. |

Stop it with Ctrl-C (or by ending the process). That is safe at any moment: every
evaluated generation is already saved, and a client that was connected can reopen its
run from a new server. If the server ends abnormally, it may leave its socket file
behind; the next server replaces it automatically.

Only the user who started the server can connect to it (on Linux and macOS the socket
file is private to its owner). It accepts no network connections: clients must be on
the same machine.

**Keeping it running (Linux, optional).** To start it with your session, save this as
`~/.config/systemd/user/tyrosine.service`:

```ini
[Unit]
Description=Tyrosine NEAT server

[Service]
ExecStart=%h/.cargo/bin/tyrosine-server
Restart=on-failure

[Install]
WantedBy=default.target
```

and run `systemctl --user enable --now tyrosine`. `journalctl --user -u tyrosine` shows
its output.

### 3.3 Connect from Python

Copy [`tyrosine_client.py`](../examples/python-server-client/tyrosine_client.py) into
your project and install its only dependency:

```sh
pip install msgpack
```

```python
from tyrosine_client import Client

with Client() as tyrosine:                    # connects on the default socket
    # The project is created with its first run. population_size (150), seed (0)
    # and neat (NEAT settings by name, e.g. neat={"add_node_rate": 0.05}) are optional.
    run_id = tyrosine.create_run("my-project", num_inputs=2, num_outputs=1, seed=1)
    print("run", run_id)                      # "000001": keep it to resume the run
    cases = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]   # XOR

    def score(outputs):         # one network: outputs[k] is its answer to cases[k]
        return 4 - sum(abs(out[0] - target) for out, (_, target) in zip(outputs, cases))

    for generation in range(300):
        report = tyrosine.evolve_with([inputs for inputs, _ in cases], score)
        print(report["generation"], report["best_fitness"])
        if report["best_fitness"] > 3.9:
            break

# Later, from any program: resume the run by its project and ID.
with Client() as tyrosine:
    tyrosine.open_run("my-project", run_id)
```

`evolve_with(inputs, score)` tries every network on each row of `inputs` (one server
call per row, so it stays fast), calls `score` once per network with its outputs, and
evolves. It returns a dict with `generation`, `best_fitness`, `mean_fitness`,
`num_species`, `best_outputs` and `best_genome`. When every network needs different
inputs, use `activate_all(rows)` (one row per network) or `activate(position, row)`
(one network), then `evolve(fitness)`.

The client has a method for every operation: `create_project`, `list_projects`,
`create_run_in_memory`, `open_run`, `fork_run`, `close_run`, `activate_all`,
`activate`, `evolve`, `finish`, `info`, `individuals`, `genome`, `species`, `list_runs`,
`list_generations`, `generation` and `lineage`. Failures raise `ServerError`, whose
`code` names the problem (see [section 5.5](#55-errors)).

The complete example, [`examples/python-server-client`](../examples/python-server-client/),
evolves XOR. `python xor.py --server tyrosine-server` even starts a private server for
you, so it runs with no setup.

### 3.4 Connect from Rust

A Rust program can use the server too, for example when runs should outlive the
program, or several programs share one store of runs. Depend on `tyrosine-server` (for
the message types, framing and socket name) and `tyrosine` (for the types inside the
messages). See [`examples/rust-server-client`](../examples/rust-server-client/) for a
complete client.

### 3.5 Sessions

Each connection is a **session**:

- A session has at most one open run. `CreateRun`, `CreateRunInMemory`, `OpenRun` and
  `ForkRun` open one; `CloseRun` and `Finish` close it. Project operations
  and reading saved runs work with or without an open run.
- A run can be open in only one session at a time; others get `run_busy`. Saved history
  can be read by any session at any time.
- When a client disconnects, its run is closed (not finalized) and can be reopened
  later. A run created with `CreateRunInMemory` is discarded.
- Many sessions can run at the same time, each on its own run.

---

## 4. Where your runs are saved, and managing them

Runs are saved in their **project** folder. With the library, that is the folder you
give to `Project::open_or_create` (or `create`, `open`). Named projects, including every
project of the server, are in `projects/<name>/` of a root folder: the server's `--root`,
or Tyrosine's default location ([section 3.2](#32-start-it)). Nothing is saved anywhere
else. The library and the server use the same format, so a run made with one can be
opened with the other.

```text
<root>/                               only for named projects
└── projects/
    └── <name>/                       a project (with the library: any folder you choose)
```

```text
<project>/
├── manifest.msgpack                  an index of the runs (a cache)
└── runs/
    ├── 000001/                       one folder per run, named by its ID
    │   ├── run.msgpack               the run's settings, seed and origin (written once)
    │   ├── working.msgpack           the current generation, not yet scored
    │   ├── run.lock                  marks the run as open (empty file)
    │   └── generations/
    │       ├── generation-000000.msgpack   generation 0 with its fitness values
    │       ├── generation-000001.msgpack
    │       └── ...
    └── 000002/
```

- Every scored generation is kept in full: every network, every species, and the
  fitness you gave. This is what makes resuming, forking and history work.
- Size: a generation file holds the whole population, so it grows with the population
  size and the networks' size. As a guide, 150 small XOR networks take about 30 KB per
  generation; 10 000 generations of that are about 300 MB.
- Files are [MessagePack](https://msgpack.org). To read them from your own code, use
  `Project` (Rust) or the server's operations for saved runs rather than parsing the files:
  their layout is internal and may gain fields.
- `working.msgpack` disappears after `finish` (`Finish` on the server); that is normal.
- Files named like `.working.msgpack.tmp-1234-5` are half-written files from an
  interrupted save. They are ignored, and removed the next time the run is opened.

### What you can safely do

- **Back up or copy a run**: copy its whole folder (`runs/000001/`), ideally while no
  program has it open. Put it under `runs/` of any project to use it there; it keeps
  its ID, so make sure that ID is not already taken.
- **Delete a run**: delete its whole folder while no program has it open. Its ID is
  then free (IDs continue from the highest one present).
- **Move, copy or rename a project**: move the whole project folder while nothing uses
  it, and open it at its new path. A named project's name is its folder's name.
- **Delete a project**: delete its whole folder while nothing uses it.
- **Move the root**: move the whole root folder while nothing uses it, and pass the new
  path (`--root`) next time.
- **Delete `manifest.msgpack`**: it is rebuilt automatically.
- **Leftover `run.lock` files** are harmless: the lock is held by the operating system,
  not by the file, so a crashed program never leaves a run locked.

### What not to do

- Don't edit, rename or delete files *inside* a run folder, and don't rename run
  folders. To go back to an earlier generation, **fork** from it instead: the original
  stays intact.
- Don't copy a run folder while a program is writing to it; the copy might miss the
  newest generation (it would still open, one generation earlier).

---

## 5. The server protocol, for writing a client

Use this section to write a client in a language other than Python or Rust.
[`tyrosine_client.py`](../examples/python-server-client/tyrosine_client.py) is a
complete reference implementation in about 150 lines.

### 5.1 Connection and framing

- Unix (Linux, macOS): a Unix domain socket at the socket path. Windows: the named pipe
  `\\.\pipe\<name>`.
- Every message, in both directions, is one **frame**: a 4-byte big-endian unsigned
  length, then that many bytes of [MessagePack](https://msgpack.org). Frames larger
  than 256 MiB are refused.

### 5.2 Encoding

- Structs are MessagePack maps with the field names as keys.
- An enum variant **with** data is a map with one entry: the variant name and its data,
  `{"Request": {...}}`, `{"RunId": "000001"}`. A variant **without** data is just its
  name as a string: `"Info"`, `"Done"`.
- `Result` values are `{"Ok": value}` or `{"Err": error}`.
- Numbers: inputs, outputs and fitness are 64-bit floats; IDs, positions and generation
  numbers are unsigned integers.

### 5.3 Handshake

The first message must be:

```text
{"Hello": {"protocol_version": 1, "client_name": "my-client"}}
```

The server answers `{"Welcome": {"protocol_version": 1, "server_version": "0.10.0"}}`,
or an error and closes the connection (for example `version_mismatch`).

### 5.4 Requests

After the handshake, send requests one at a time and wait for each response:

```text
→ {"Request": {"id": 7, "op": <operation>}}
← {"Response": {"id": 7, "result": {"Ok": <reply>} | {"Err": <error>}}}
```

`id` is any number you choose; the response repeats it. The operations:

| Operation | Fields | Reply | Needs an open run |
|---|---|---|---|
| `CreateProject` | `name` | `"Done"` (rarely needed: `CreateRun` creates its project) | no |
| `ListProjects` | none | `{"Projects": [name, ...]}` | no |
| `CreateRun` | `project`, `config` (see below) | `{"RunId": id}` | no; opens it |
| `CreateRunInMemory` | `config` | `{"RunId": "memory"}` | no; opens it |
| `OpenRun` | `project`, `id` | `"Done"` | no; opens it |
| `ForkRun` | `project`, `run`, `generation` | `{"RunId": new id}` | no; opens the new run |
| `CloseRun` | none | `"Done"` | no |
| `ActivateAll` | `inputs`: flat list, `population_size × num_inputs` | `{"Outputs": {"rows", "values"}}` | yes |
| `Activate` | `position`, `inputs`: `num_inputs` values | `{"Outputs": {"rows": 1, "values"}}` | yes |
| `Evolve` | `fitness`: one per individual | `"Done"` | yes |
| `Finish` | `fitness` | `"Done"`; closes the run | yes |
| `Info` | none | `{"Info": {...}}` | yes |
| `Individuals` | none | `{"Individuals": [...]}` | yes |
| `Individual` | `position` | `{"Individual": {...}}` | yes |
| `Genome` | `position` | `{"Genome": {"nodes", "connections"}}` | yes |
| `Species` | none | `{"Species": [...]}` | yes |
| `ListRuns` | `project` | `{"Runs": [...]}` | no |
| `ListGenerations` | `project`, `run` | `{"Generations": [0, 1, ...]}` | no |
| `Generation` | `project`, `run`, `generation` | `{"Generation": {"summary", "individuals", "genomes", "species"}}` | no |
| `Lineage` | `project`, `run`, `individual` (an ID) | `{"Lineage": {...}}` | no |

A `project` is a project's name (1 to 64 ASCII letters, digits, `-` or `_`).
`CreateRun` creates its project if there is none; the other operations need an
existing project (`project_not_found` otherwise).

Inputs and outputs are flat and row-major: row `i` is the individual at position `i`.
`Outputs.values` has `rows × num_outputs` numbers.

The `config` of `CreateRun` and `CreateRunInMemory` is a map with `num_inputs`, `num_outputs`,
`population_size`, `seed` and `neat`; `neat` is a map of NEAT settings by name (as in
[section 2.3](#23-settings)), and may be empty to use every default.

The shapes inside replies use these field names:

- Run info: `id`, `config`, `generation`, `num_species`, `persistent`, `finalized`,
  `forked_from` (`null` or `{"run", "generation"}`).
- Individual: `id`, `position`, `parents`, `species_id`, `fitness` (`null` until
  scored). `parents` is `"None"` (generation 0), `{"One": id}` or `{"Two": [id, id]}`.
- Genome: `nodes` (each `id`, `kind`) and `connections` (each `innovation`, `source`,
  `target`, `weight`, `enabled`). `kind` is `"Bias"`, `"Input"`, `"Output"` or
  `"Hidden"`. Node 0 is the bias, then come the inputs, then the outputs.
- Species: `id`, `members` (positions), `created_generation`, `best_fitness`,
  `last_improved_generation`.
- Generation summary: `generation`, `best_fitness`, `mean_fitness`, `num_species`.
- Run summary (`ListRuns`): `id`, `config`, `latest_generation`, `forked_from`.
- Lineage: `individual`, `generations` (where it appears), `ancestors` (list of
  `[id, parents]`), `descendants` (IDs).

### 5.5 Errors

An error is `{"layer", "code", "message"}`, plus `committed` for `persistence` errors.
Match on `code`; `message` is for people.

`layer` is `"Protocol"` (the request was malformed or out of place) or `"Application"`
(Tyrosine refused it; the codes are the library's `TyrosineError::code()`).

| Code | Layer | Meaning |
|---|---|---|
| `expected_hello` | Protocol | The first message was not `Hello`. The connection is closed. |
| `version_mismatch` | Protocol | The client speaks another protocol version. The connection is closed. |
| `bad_message` | Protocol | Not a valid message (the response `id` is 0). The session continues. |
| `frame_too_large` | Protocol | A frame over 256 MiB. The connection is closed. |
| `unexpected_hello` | Protocol | A second `Hello`; ignored. |
| `reply_too_large` | Protocol | The reply would exceed 256 MiB; ask for less. |
| `no_open_run` | Protocol | The operation needs an open run. |
| `run_already_open` | Protocol | Close the open run before opening another. |
| `invalid_config` | Application | A setting is out of range or unknown. |
| `input_length` | Application | An input row has the wrong length. |
| `batch_length` | Application | The number of rows does not match. |
| `fitness_length` | Application | Not one fitness value per individual. |
| `non_finite_fitness` | Application | A fitness value is NaN or infinite. |
| `position_out_of_range` | Application | No individual at that position. |
| `project_not_found` | Application | No project with that name. |
| `project_exists` | Application | `CreateProject`: there already is a project with that name. |
| `invalid_project_name` | Application | Not a usable project name. |
| `run_not_found` | Application | No run with that ID. |
| `run_busy` | Application | The run is open elsewhere. |
| `run_finalized` | Application | The run was finalized in this session. |
| `generation_not_found` | Application | That generation is not saved. |
| `individual_not_found` | Application | No individual with that ID in the run. |
| `corrupt` | Application | A saved file is damaged. |
| `unsupported_format` | Application | A saved file is from a newer Tyrosine. |
| `persistence` | Application | Saving or reading failed (disk full, permissions). See below. |

For a `persistence` error on `Evolve` or `Finish`, `committed` says what
happened. `true`: the generation **was** saved and the run moved on; do not send the
same fitness again. `false`: nothing changed; you may retry.

---

## 6. Troubleshooting

**"cannot connect" / connection refused.** Is the server running, as the same user, with
the same `--socket`? Without `--socket`, the server and the clients must agree on the
default: on Linux it depends on `$XDG_RUNTIME_DIR`, so a client started from a different
kind of session (cron, ssh, a service) may look elsewhere. Pass the socket path
explicitly in that case.

**"another server is already listening".** A server is already running on that socket.
Use it, stop it, or start the new one with another `--socket`.

**`run_busy`.** The run is open in another program or session. Close it there. If that
program has just crashed, the run is free again within moments.

**`invalid_config: unknown setting ...`.** A setting name is misspelled. The names are
the field names of `NeatConfig`.

**Evolution is not making progress.** Check that fitness really rewards what you want
(higher is better) and that the inputs are scaled to roughly -1..1. Try a few seeds:
results vary between seeds. If there is only one species, or very many, set
`target_species`.
