#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Evolve a network that computes XOR, using tyrosine-server from Python.

    python3 xor.py                        use the server on the default socket
    python3 xor.py --socket PATH          use the server on another socket
    python3 xor.py --server BINARY        start a private, temporary server (no setup)

The exit status is 0 if XOR was solved, 1 if not.
"""

import argparse
import sys

from tyrosine_client import Client, spawned_server

CASES = [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)]
POPULATION = 150


def solve_xor(client, seed, max_generations, persistent):
    settings = dict(
        num_inputs=2,
        num_outputs=1,
        population_size=POPULATION,
        seed=seed,
        species_compatibility_threshold=3.0,  # any setting left out keeps its default
    )
    if persistent:
        # Lineages live in projects; the server creates this one with its first lineage.
        project = client.project("xor-example")
        # Running this again with the same seed continues its lineage.
        lineage_id = f"seed-{seed}"
        if project.lineage_exists(lineage_id):
            lineage = project.lineage(lineage_id)
        else:
            lineage = project.create_lineage(lineage_id, **settings)
        print(f"lineage {lineage.id} in project {project.name} "
              f"on tyrosine-server {client.server_version}")
    else:
        lineage = client.temporary_lineage("xor", **settings)
        print(f"temporary lineage on tyrosine-server {client.server_version}")

    inputs = [case for case, _ in CASES]

    def score(outputs):
        """One network's fitness. outputs[k] is its output list for CASES[k]."""
        error = sum(abs(out[0] - target) for out, (_, target) in zip(outputs, CASES))
        return max(0.0, 4.0 - error) ** 2

    for _ in range(max_generations):
        # Try every network on the four cases, score them, and breed the next generation.
        summary = lineage.evolve_with(inputs, score)

        generation = summary["generation"]
        answers = zip(summary["best_outputs"], CASES)
        if all((out[0] > 0.5) == (target > 0.5) for out, (_, target) in answers):
            best = lineage.generation(generation).best()
            enabled = sum(1 for c in best.genome()["connections"] if c["enabled"])
            ancestry = lineage.ancestry(best.id)
            print(f"XOR solved in generation {generation} by individual {best.id} "
                  f"({enabled} connections, {len(ancestry['ancestors'])} ancestors)")
            return True
        if generation % 10 == 0:
            print(f"generation {generation:4}: best fitness {summary['best_fitness']:6.3f}, "
                  f"{summary['num_species']} species")

    print(f"XOR was not solved within {max_generations} generations")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--socket", help="socket of a running server (default: the server's default)")
    parser.add_argument("--server", help="start this tyrosine-server binary privately instead")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--temporary", action="store_true",
                        help="do not keep the lineage on the server's disk")
    args = parser.parse_args()

    if args.server:
        with spawned_server(args.server) as name, Client(name) as client:
            solved = solve_xor(client, args.seed, args.generations, not args.temporary)
    else:
        with Client(args.socket) as client:
            solved = solve_xor(client, args.seed, args.generations, not args.temporary)
    return 0 if solved else 1


if __name__ == "__main__":
    sys.exit(main())
