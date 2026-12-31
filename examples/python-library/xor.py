# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Evolve a network that computes XOR, with the Python package `tyrosine`.

    python xor.py new <id>             start a lineage, called what you like
    python xor.py resume <id>          continue a saved lineage where it stopped
    python xor.py fork <id> <gen> <new>   start lineage <new> from generation <gen> of <id>
    python xor.py list                 list the saved lineages

Lineages are saved in the folder `xor-project`. You can stop the program at any moment (Ctrl-C)
and resume later: every generation is saved as soon as it has been evaluated.
"""

import sys

from tyrosine import Lineage, Network, Project, TyrosineError

CASES = [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)]


def score(network: Network) -> float:
    """How close the network is to XOR. Higher is better."""
    error = sum(abs(network.activate(inputs)[0] - target) for inputs, target in CASES)
    return max(0.0, 4.0 - error) ** 2


def solves_xor(network: Network) -> bool:
    return all((network.activate(inputs)[0] > 0.5) == (target > 0.5) for inputs, target in CASES)


def evolve(lineage: Lineage) -> None:
    print(f"lineage {lineage.id}, at generation {lineage.current().number}")
    for _ in range(200):
        # Score every network, save the generation, and breed the next one.
        summary = lineage.evolve_with(score)
        if solves_xor(summary.best):
            print(f"solved in generation {summary.generation} by individual {summary.best_id}")
            for inputs, _ in CASES:
                print(f"  {inputs} -> {summary.best.activate(inputs)[0]:.3f}")
            ancestry = lineage.ancestry(summary.best_id)
            print(f"it has {len(ancestry.ancestors)} ancestors")
            return
        if summary.generation % 10 == 0:
            print(f"generation {summary.generation:4}: best fitness {summary.best_fitness:6.3f}, "
                  f"{summary.num_species} species")
    print(f"not solved yet; continue with `python xor.py resume {lineage.id}`")


def main() -> None:
    # To keep lineages in Tyrosine's default folder instead: `Project.named("xor")`.
    project = Project.open("xor-project")
    match sys.argv[1:]:
        case ["new", lineage_id]:
            # Any setting left out keeps its default.
            evolve(project.create_lineage(lineage_id, num_inputs=2, num_outputs=1, seed=1))
        case ["resume", lineage_id]:
            evolve(project.lineage(lineage_id))
        case ["fork", lineage_id, generation, new_id]:
            evolve(project.inspect_lineage(lineage_id).fork_from(new_id, int(generation)))
        case ["list"]:
            for lineage in project.lineages():
                print(f"{lineage.id}: {lineage.num_evaluated} generations, "
                      f"latest best fitness {lineage.best_fitness}")
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main()
    except TyrosineError as error:
        sys.exit(f"error ({error.code}): {error}")
