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
        neat={"compatibility_threshold": 3.0},  # any setting left out keeps its default
    )
    if persistent:
        # Runs live in projects; this one is created the first time.
        project = client.open_or_create_project("xor-example")
        run_id = client.create_run(project, **settings)
        print(f"run {run_id} in project {project} on tyrosine-server {client.server_version}")
    else:
        run_id = client.create_run_in_memory(**settings)
        print(f"in-memory run on tyrosine-server {client.server_version}")

    for _ in range(max_generations):
        error = [0.0] * POPULATION  # each individual's total error over the four cases
        correct = [True] * POPULATION
        for inputs, target in CASES:
            # Every individual gets the same input, so send one row per individual.
            outputs = client.activate([inputs] * POPULATION)
            for i, (out,) in enumerate(outputs):
                error[i] += abs(out - target)
                correct[i] = correct[i] and ((out > 0.5) == (target > 0.5))
        fitness = [(4.0 - e) ** 2 for e in error]

        generation = client.info()["generation"]
        if any(correct):
            winner = correct.index(True)
            genome = client.genome(winner)
            # Save this last generation's fitness and close the run; it stays resumable.
            client.finalize_generation(fitness)
            enabled = sum(1 for c in genome["connections"] if c["enabled"])
            print(f"XOR solved in generation {generation} ({enabled} connections)")
            return True
        if generation % 10 == 0:
            print(f"generation {generation:4}: best fitness {max(fitness):6.3f}")
        client.evolve(fitness)

    print(f"XOR was not solved within {max_generations} generations")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--socket", help="socket of a running server (default: the server's default)")
    parser.add_argument("--server", help="start this tyrosine-server binary privately instead")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--in-memory", action="store_true",
                        help="do not save the run on the server's disk")
    args = parser.parse_args()

    if args.server:
        with spawned_server(args.server) as name, Client(name) as client:
            solved = solve_xor(client, args.seed, args.generations, not args.in_memory)
    else:
        with Client(args.socket) as client:
            solved = solve_xor(client, args.seed, args.generations, not args.in_memory)
    return 0 if solved else 1


if __name__ == "__main__":
    sys.exit(main())
