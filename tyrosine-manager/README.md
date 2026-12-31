# Tyrosine Manager

See what your neural networks are doing while they evolve.

Tyrosine Manager is a desktop app for [Tyrosine](https://github.com/opossalite/tyrosine), which
evolves neural networks with NEAT (NeuroEvolution of Augmenting Topologies). Your own program
evolves the networks; this app shows, organizes and shares what it saved.

![A network in Tyrosine Manager, with its connections and their weights](https://raw.githubusercontent.com/opossalite/tyrosine/master/assets/manager.png)

- **Look** at lineages, generations, species and single networks, with their families, also
  while they are still being evolved.
- **Try** a network with a slider for every input.
- **Manage** lineages: create, name, fork (also with other settings), trim and delete them.
- **Mix** individuals from any lineages into a new lineage, and see whose descendants win.
- **Share** a network, or a whole generation, as one file that others can open.

## Install

You need Python 3.11 or newer. [pipx](https://pipx.pypa.io) installs it as an app of its own:

```sh
pipx install tyrosine-manager
tyrosine-manager
```

With [uv](https://docs.astral.sh/uv/), `uvx tyrosine-manager` runs it without installing. In a
virtual environment, `pip install tyrosine-manager` works too. It downloads Qt, about 100 MB.

You don't need Tyrosine itself for it: the app works on the saved files, whether they were
made from Rust, from Python or through `tyrosine-server`. It opens lineages saved by Tyrosine
0.13.

## Open your lineages

The app starts with the projects in Tyrosine's default folder: those your program opened with
`Project.named("my-project")` (in Rust, `Project::named`), and those of `tyrosine-server`. For
others:

| Your lineages are in | Start it with |
|---|---|
| a folder you chose, with `Project.open("path/to/my-project")` | `tyrosine-manager path/to/my-project` |
| a server started with `--root <folder>` | `tyrosine-manager --root <folder>` |

**File → Open project folder** also opens any project.

Nothing saved yet? Evolve something with the
[Python example](https://github.com/opossalite/tyrosine/tree/master/examples/python-library)
or the [Rust example](https://github.com/opossalite/tyrosine/tree/master/examples/rust-library),
then open its `xor-project` folder.

## Use it

- **Look around**: double-click a lineage to open it, and an individual to see its network. Tick
  **Follow** to always see the newest generation while your program runs. If a lineage can't be
  read, point at its row to see why.
- **Create a lineage**: **New lineage** asks for an ID and the settings. Then open it in your program by its
  ID, such as `project.lineage("walker")`, and evolve it: the app can't do that, because only your
  program knows how to score a network.
- **Fork**: continue from any generation in a new lineage, also with other settings, such as a
  larger population.
- **Trim**: makes a long lineage much smaller, by saving most generations without their networks.
  New lineages do this by themselves, unless you turn off **Trim history** in their settings.
  Tyrosine computes them again when a program reads them, but this app can't show them; everything
  else, such as fitness and families, stays. Your program needs Tyrosine 0.13.2 or newer.
- **Mix**: **Pick** puts the selected individual in the list at the bottom left. **New lineage from
  these** makes a lineage in which they compete. Once your program has evolved it, its
  **Founders** tab shows how each one did.
- **Share**: saves the selected individual, or the generation, as a `.tyrosine` file. Tell whoever
  gets it what the inputs and outputs mean, because the file does not say. They open it with
  **File → Open shared file**, or drop it on the window. They can try the networks at once, and
  start a lineage from them.
- **Export as DOT**, below a network, saves it as text that [Graphviz](https://graphviz.org) can
  draw: `dot -Tsvg network.dot -o network.svg`.

Looking never changes your files, and is safe while a program evolves the lineage. A lineage that
a program has open can't be trimmed or deleted.

## Links

- [Tyrosine user guide](https://github.com/opossalite/tyrosine/blob/master/docs/USER_GUIDE.md)
- [Report a problem](https://github.com/opossalite/tyrosine/issues)
- [Source](https://github.com/opossalite/tyrosine/tree/master/tyrosine-manager), under the
  [Mozilla Public License 2.0](https://github.com/opossalite/tyrosine/blob/master/LICENSE)

## Development

From a copy of the repository, in a virtual environment:

```sh
cargo build --release -p tyrosine-server     # the tests compare the app with Tyrosine
pip install ./tyrosine-manager ./examples/python-server-client ruff
cd tyrosine-manager
python -m tyrosine_manager                   # run it
python -m unittest discover tests            # needs no display
ruff check .
```

`tyrosine_manager/files.py` reads the files and `tyrosine_manager/changes.py` writes them, so
both must change together with `tyrosine/src/persist.rs`. `changes.py` also has the default
settings and the checks of `tyrosine/src/config.rs`. When a file format changes, release a new
version of the manager too.
