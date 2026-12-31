# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""What Tyrosine tells about lineages, as plain data.

The `read` functions make these from the dicts that the Rust side gives.
"""

from dataclasses import dataclass
from typing import Any, Literal

from tyrosine._settings import Config
from tyrosine._tyrosine import Network


@dataclass(frozen=True, slots=True)
class GenerationSummary:
    """What evaluating a generation showed."""

    generation: int
    best_fitness: float
    mean_fitness: float
    num_species: int
    best_species: int
    """The species with the highest `share`; on a tie, the oldest."""
    best_id: int
    """The individual with the highest fitness; on a tie, the one at the lowest position."""
    best_position: int
    best: Network
    """The network of that individual."""


@dataclass(frozen=True, slots=True)
class Species:
    """A species of a generation. In the current generation, which is not evaluated yet,
    `mean_fitness`, `share` and `offspring` are `None`."""

    id: int
    members: list[int]
    """The positions of its members."""
    created_generation: int
    best_fitness: float | None
    """The best any member ever had. `None` until the species is first evaluated."""
    last_improved_generation: int
    mean_fitness: float | None
    share: float | None
    """The mean rank score of its members, which decides how many offspring it gets."""
    offspring: int | None
    """How many individuals of the next generation it got."""


@dataclass(frozen=True, slots=True)
class Node:
    """A node of a network. 0 is the bias, then come the inputs, the outputs and the rest."""

    id: int
    kind: Literal["Bias", "Input", "Output", "Hidden"]


@dataclass(frozen=True, slots=True)
class Connection:
    """A connection gene. A disabled one is kept, but the network does not use it."""

    innovation: int
    source: int
    target: int
    weight: float
    enabled: bool


@dataclass(frozen=True, slots=True)
class Genome:
    """The structure of a network."""

    nodes: list[Node]
    connections: list[Connection]

    @classmethod
    def read(cls, data: dict[str, Any]) -> "Genome":
        return cls([Node(**n) for n in data["nodes"]],
                   [Connection(**c) for c in data["connections"]])


Parents = tuple[()] | tuple[int] | tuple[int, int]


def read_parents(data: Any) -> Parents:
    if data == "None":
        return ()
    return (data["One"],) if "One" in data else tuple(data["Two"])


@dataclass(frozen=True, slots=True)
class Ancestor:
    """An ancestor: the IDs of its parents, and the generations it lived in."""

    parents: Parents
    first_generation: int
    last_generation: int


@dataclass(frozen=True, slots=True)
class Ancestry:
    """The ancestors of an individual."""

    individual: int
    parents: Parents
    first_generation: int
    last_generation: int
    ancestors: dict[int, Ancestor]
    """Every ancestor once, by its ID."""

    def in_generation(self, generation: int) -> list[int]:
        """The ancestors alive in a generation, by ascending ID."""
        return [i for i, a in self.ancestors.items()
                if a.first_generation <= generation <= a.last_generation]

    @classmethod
    def read(cls, data: dict[str, Any]) -> "Ancestry":
        ancestors = {i: Ancestor(**{**a, "parents": read_parents(a["parents"])})
                     for i, a in data["ancestors"].items()}
        return cls(**{**data, "parents": read_parents(data["parents"]), "ancestors": ancestors})


@dataclass(frozen=True, slots=True)
class ForkOrigin:
    """The lineage a fork was made from, and the last generation copied from it."""

    lineage: str
    generation: int


@dataclass(frozen=True, slots=True)
class EarlierConfig:
    """Settings that the generations before `before` evolved with, until a fork changed them."""

    config: Config
    before: int


@dataclass(frozen=True, slots=True)
class Founder:
    """An evolved individual that a lineage was started from (in `tyrosine-manager`)."""

    project: str
    lineage: str
    generation: int
    individual: int
    fitness: float


@dataclass(frozen=True, slots=True)
class LineageSummary:
    """A lineage, as `Project.lineages` lists it."""

    id: str
    config: Config
    earlier_configs: list[EarlierConfig]
    num_evaluated: int
    forked_from: ForkOrigin | None
    best_fitness: float | None
    """Of the newest evaluated generation, like `best_species`."""
    best_species: int | None
    created_at: int | None
    """In seconds since 1970 (UTC)."""
    founders: list[Founder]

    @classmethod
    def read(cls, data: dict[str, Any]) -> "LineageSummary":
        origin = data["forked_from"]
        return cls(**{
            **data,
            "earlier_configs": [EarlierConfig(**e) for e in data["earlier_configs"]],
            "forked_from": origin and ForkOrigin(**origin),
            "founders": [Founder(**f) for f in data["founders"]],
        })
