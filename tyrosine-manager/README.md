# Tyrosine Manager

A desktop app for the lineages that Tyrosine saves. (The name is a working name.)

- **Look** at lineages, generations, species and single networks, with their families, while
  they are still being evolved.
- **Try** a network with a slider for every input.
- **Manage** lineages: create, name, fork (also with other settings) and delete them.
- **Mix** individuals from any lineages, of any projects, into a new lineage, and see whose
  descendants win.
- **Share** an individual or a generation as one file, and start lineages from files that
  others share.

It does not evolve anything itself: your own program does, because it knows how to score a
network.

## Install and run

You need Python 3.11 or newer, and nothing else of Tyrosine: the manager works on the saved
files. In this folder:

```sh
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/tyrosine-manager                      # your named projects
.venv/bin/tyrosine-manager path/to/my-project   # also open this project folder
```

On Windows, use `.venv\Scripts\` instead of `.venv/bin/`.

It shows the projects in Tyrosine's default folder. If yours are elsewhere (a server started
with `--root <folder>`), pass the same `--root <folder>` here. **File → Open project folder**
opens any other project. A lineage that a program has open can't be deleted.

## Use it

- **Double-click** a lineage to open it, and an individual to see its network. If a lineage
  can't be read, point at its row to see why.
- **New lineage** asks for the settings. Then open the lineage from your program by its ID,
  and evolve it. Tick **Follow** to always see its newest generation.
- **Pick** puts the selected individual in the list at the bottom left. **New lineage from
  these** makes a lineage in which they compete. Once your program has evolved it, its
  **Founders** tab shows how each one did.
- **Export as DOT**, below an individual's network, saves it as text that
  [Graphviz](https://graphviz.org) can draw: `dot -Tsvg network.dot -o network.svg`.
- **Share** saves the selected individual, or the generation, as a `.tyrosine` file. Send
  it to anyone, and tell them what the inputs and outputs mean: the file does not say. They
  open it with **File → Open shared file**, or drop it on the window. They can try the
  networks at once, and start a lineage from them.

## Tests

They compare the manager with Tyrosine, so they need `tyrosine-server` and its Python client
(`pip install ../examples/python-server-client`).

```sh
cargo build --release -p tyrosine-server   # in the repository's main folder
cd tyrosine-manager
python -m unittest discover tests           # without a display
ruff check .
```

`tyrosine_manager/files.py` reads the files and `tyrosine_manager/changes.py` writes them, so
both must change together with `tyrosine/src/persist.rs`. `changes.py` also has the default
settings and the checks of `tyrosine/src/config.rs`.
