# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tyrosine: evolve neural networks with NEAT (NeuroEvolution of Augmenting Topologies).

    import tyrosine

    project = tyrosine.Project.named("my-project")
    lineage = project.create_lineage("walker", num_inputs=2, num_outputs=1, seed=42)
    for _ in range(10):
        summary = lineage.evolve_with(lambda network: network.activate([1.0, 0.0])[0])
        print(summary.generation, summary.best_fitness)

The same seed, settings and scores always give the same networks, on every system.
"""

from tyrosine._data import (
    Ancestor,
    Ancestry,
    Connection,
    EarlierConfig,
    ForkOrigin,
    Founder,
    GenerationSummary,
    Genome,
    LineageSummary,
    Node,
    Species,
)
from tyrosine._lineage import Generation, Individual, Lineage, LineageHistory, Project
from tyrosine._settings import Changes, Config, Settings, default_config
from tyrosine._tyrosine import Network, TyrosineError

__all__ = [
    "Ancestor",
    "Ancestry",
    "Changes",
    "Config",
    "Connection",
    "EarlierConfig",
    "ForkOrigin",
    "Founder",
    "Generation",
    "GenerationSummary",
    "Genome",
    "Individual",
    "Lineage",
    "LineageHistory",
    "LineageSummary",
    "Network",
    "Node",
    "Project",
    "Settings",
    "Species",
    "TyrosineError",
    "default_config",
]
