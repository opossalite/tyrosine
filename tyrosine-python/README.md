# Tyrosine

Evolve neural networks in Python with NEAT (NeuroEvolution of Augmenting Topologies). You score
networks; Tyrosine breeds better ones, and grows their structure as needed.

- **Fast**: written in Rust.
- **Deterministic**: the same seed, settings and scores give exactly the same networks, on every
  system.
- **Saved**: every generation is on disk as soon as it is evolved. Stop at any time, continue
  later, look back at any generation, or fork from it.

```sh
pip install tyrosine
```

```python
import tyrosine

CASES = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]   # XOR

def score(network):    # higher is better
    return 4 - sum(abs(network.activate(inputs)[0] - target) for inputs, target in CASES)

project = tyrosine.Project.named("my-project")   # or Project.open("path/to/folder")
with project.create_lineage("xor", num_inputs=2, num_outputs=1, seed=1) as lineage:
    print("lineage", lineage.id)                 # keep the ID, to continue it later
    for _ in range(300):
        summary = lineage.evolve_with(score)
        print(summary.generation, summary.best_fitness)
        if summary.best_fitness > 3.9:
            break

print(summary.best.activate([1, 0]))
```

- [User guide](https://github.com/opossalite/tyrosine/blob/master/docs/USER_GUIDE.md#3-using-the-python-package)
- [Every setting](https://github.com/opossalite/tyrosine#settings): give them by name to
  `create_lineage`. `None` turns off those that can be off.
- [Source, and the Rust library](https://github.com/opossalite/tyrosine)

Needs Python 3.11 or newer. Licensed under the
[Mozilla Public License 2.0](https://github.com/opossalite/tyrosine/blob/master/LICENSE): you can
use it in any project.

## Development

In this folder, in a virtual environment (needs Rust):

```sh
pip install . numpy mypy ruff
python -m unittest discover tests
ruff check . && mypy python
```

`src/lib.rs` passes calls on to the Rust library. The classes are in `python/tyrosine/`.
To publish it, run the workflow "Publish tyrosine (PyPI)" on GitHub.
