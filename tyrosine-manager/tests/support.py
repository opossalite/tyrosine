# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""What several test files need."""

import os
import random
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "examples" / "python-server-client"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

os.environ.setdefault("TYROSINE_SERVER", str(
    REPOSITORY / "target" / "release" / ("tyrosine-server" + (".exe" if os.name == "nt" else ""))))

from tyrosine_client import Client, ServerError, spawned_server

__all__ = ["SERVER", "Client", "ServerError", "score_randomly", "spawned_server", "xor"]

SERVER = os.environ["TYROSINE_SERVER"]

XOR = [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)]


def xor(lineage, generations):
    size = len(lineage.current())
    for _ in range(generations):
        errors = [0.0] * size
        for inputs, target in XOR:
            for i, out in enumerate(lineage.activate_all([inputs] * size)):
                errors[i] += abs(out[0] - target)
        lineage.evolve([max(0.0, 4.0 - e) ** 2 for e in errors])


def score_randomly(lineage, generations, seed, choose):
    rng = random.Random(seed)
    for _ in range(generations):
        lineage.evolve([choose(rng) for _ in range(len(lineage.current()))])
