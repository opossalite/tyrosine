# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Projects, lineages and generations."""

import os
from collections.abc import Callable, Iterator, Sequence
from functools import cached_property
from pathlib import Path
from types import TracebackType
from typing import Any, Self, Unpack

from tyrosine._data import (
    Ancestry,
    ForkOrigin,
    GenerationSummary,
    Genome,
    LineageSummary,
    Parents,
    Species,
    read_parents,
)
from tyrosine._settings import Changes, Config, Settings
from tyrosine._tyrosine import Network, RawProject


class Project:
    """A folder of saved lineages. Get one with `named`, `open` or `temporary`."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    @classmethod
    def named(cls, name: str) -> Self:
        """The project called `name` in Tyrosine's default folder, created if missing.
        `tyrosine-server` and `tyrosine-manager` use that folder too. A name is 1 to 64 letters,
        digits, `-` or `_`."""
        return cls(RawProject.named(name))

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> Self:
        """The project in the folder `path`, created if missing."""
        return cls(RawProject.open(path))

    @classmethod
    def temporary(cls) -> Self:
        """A project that is deleted once it and all its lineages are gone."""
        return cls(RawProject.temporary())

    @property
    def path(self) -> Path:
        """Its folder."""
        return self._raw.path()

    def lineages(self) -> list[LineageSummary]:
        """Every lineage, sorted by ID."""
        return [LineageSummary.read(s) for s in self._raw.lineages()]

    def lineage_exists(self, lineage_id: str) -> bool:
        """Whether the project has a lineage with this ID."""
        return self._raw.lineage_exists(lineage_id)

    def create_lineage(self, lineage_id: str, num_inputs: int, num_outputs: int,
                       **settings: Unpack[Settings]) -> "Lineage":
        """Create a lineage and open it. You choose its ID: 1 to 64 letters, digits, `-` or `_`.
        If there is one with this ID already, this fails with the code `lineage_exists`.
        Settings that are not given have their default (see `default_config`)."""
        shape = {"num_inputs": num_inputs, "num_outputs": num_outputs}
        return Lineage(self._raw.create_lineage(lineage_id, {**shape, **settings}))

    def lineage(self, lineage_id: str) -> "Lineage":
        """Open an existing lineage to continue it. Only one `Lineage` at a time can have it open, in any
        program: otherwise this fails with the code `lineage_busy`."""
        return Lineage(self._raw.lineage(lineage_id))

    def inspect_lineage(self, lineage_id: str) -> "LineageHistory":
        """Read a lineage, also while it is open elsewhere."""
        return LineageHistory(self._raw.inspect_lineage(lineage_id))

    def delete_lineage(self, lineage_id: str) -> None:
        """Delete a lineage for good. It must not be open."""
        self._raw.delete_lineage(lineage_id)

    def __repr__(self) -> str:
        return f"<Project {str(self.path)!r}>"


class _Reading:
    """What `Lineage` and `LineageHistory` have in common."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self.id: str = raw.id()
        """Its ID, such as "walker"."""

    @property
    def config(self) -> Config:
        """The settings it evolves with. To change some, use `fork_from`."""
        return self._raw.config()

    def config_at(self, generation: int) -> Config:
        """The settings that the offspring of an evaluated generation were made with. The same
        as `config`, unless a fork changed them later."""
        return self._raw.config_at(generation)

    @property
    def forked_from(self) -> ForkOrigin | None:
        """Where it was forked from, if it is a fork."""
        return self.summary().forked_from

    def summary(self) -> LineageSummary:
        """The lineage, as `Project.lineages` lists it."""
        return LineageSummary.read(self._raw.summary())

    def num_evaluated(self) -> int:
        """The number of evaluated generations."""
        return self._raw.num_evaluated()

    def generation(self, number: int) -> "Generation":
        """An evaluated generation."""
        return Generation(self._raw.generation(number))

    def latest(self) -> "Generation | None":
        """The newest evaluated generation, or None if there is none yet."""
        raw = self._raw.latest()
        return None if raw is None else Generation(raw)

    def ancestry(self, individual: int, generations_back: int | None = None) -> Ancestry:
        """The ancestors of an individual, given its ID: all of them, or those in the
        `generations_back` generations before it."""
        return Ancestry.read(self._raw.ancestry(individual, generations_back))

    def descendants(self, individual: int) -> list[int]:
        """The IDs of every evaluated descendant of an individual, in order of appearance."""
        return self._raw.descendants(individual)

    def fork_from(self, lineage_id: str, generation: int,
                  **changes: Unpack[Changes]) -> "Lineage":
        """A new lineage, called `lineage_id`, that has a copy of the generations up to `generation`, and continues
        from there. With the same scores, it gives the same networks as this one.

        Name settings to change them from there on, such as `population_size=300`. Inputs and
        outputs can only be added, and `seed` and `initial_connectivity` can't change."""
        return Lineage(self._raw.fork_from(lineage_id, generation, changes))

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.id}>"


class Lineage(_Reading):
    """A lineage that is open for evolving. Every generation is saved as it is evolved, so
    there is nothing to save. Nobody else can open the lineage until it is closed: with `close`,
    at the end of a `with` block, or when Python deletes this object."""

    _current: "Generation | None" = None

    def current(self) -> "Generation":
        """The generation to score next."""
        if self._current is None:
            self._current = Generation(self._raw.current())
        return self._current

    def activate_all(self, inputs: Sequence[Sequence[float]]) -> list[list[float]]:
        """The outputs of every network of the current generation, on several cores.
        `inputs[i]` goes to the network at position `i`."""
        return self._raw.activate_all(inputs)

    def evolve(self, fitness: Sequence[float]) -> GenerationSummary:
        """Save the current generation with its fitness (one number for each network, higher is
        better), and breed the next one. If this fails, nothing has changed."""
        summary = GenerationSummary(**self._raw.evolve(fitness))
        self._current = None
        return summary

    def evolve_with(self, score: Callable[[Network], float]) -> GenerationSummary:
        """Score every network of the current generation with `score`, then `evolve`."""
        generation = self.current()
        fitness = [score(network) for network in generation]
        if self.current() is not generation:
            raise RuntimeError("the lineage was evolved while its networks were being scored")
        return self.evolve(fitness)

    def close(self) -> None:
        """Close the lineage, so that others can open it."""
        self._raw.close()
        self._current = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.close()


class LineageHistory(_Reading):
    """A lineage that is open only for reading. Its evaluated generations are read from disk, so
    it can be used while the lineage is evolved elsewhere."""


class Generation:
    """A generation of networks. `generation[i]` is the network at position `i`, and a loop goes
    over all of them."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self.number: int = raw.number()
        """The generation number, starting at 0."""

    def __len__(self) -> int:
        return len(self._raw)

    def __getitem__(self, position: int) -> Network:
        return self._raw.network(range(len(self))[position])

    def __iter__(self) -> Iterator[Network]:
        return map(self._raw.network, range(len(self)))

    @cached_property
    def individuals(self) -> "list[Individual]":
        """Every individual, by position."""
        return [Individual(self, i) for i in self._raw.individuals()]

    @cached_property
    def species(self) -> list[Species]:
        """Every species, oldest first."""
        return [Species(**s) for s in self._raw.species()]

    @cached_property
    def summary(self) -> GenerationSummary | None:
        """What evaluating it showed. `None` for the current generation, which is not evaluated
        yet."""
        summary = self._raw.summary()
        return summary and GenerationSummary(**summary)

    def best(self) -> "Individual | None":
        """The individual with the highest fitness. `None` for the current generation."""
        return self.individuals[self.summary.best_position] if self.summary else None

    def ranked(self) -> "list[Individual] | None":
        """Every individual, highest fitness first; on a tie, the lowest position first. `None`
        for the current generation."""
        if self.summary is None:
            return None
        return sorted(self.individuals, key=lambda i: i.fitness or 0.0, reverse=True)

    def champions(self, count: int) -> "list[Individual] | None":
        """The first `count` individuals of `ranked`."""
        ranked = self.ranked()
        return None if ranked is None else ranked[:count]

    def __repr__(self) -> str:
        return f"<Generation {self.number} with {len(self)} networks>"


class Individual:
    """A network of a generation, with where it comes from and how it did."""

    def __init__(self, generation: Generation, info: dict[str, Any]) -> None:
        self._generation = generation
        self.id: int = info["id"]
        """Its ID in the lineage. One that survives into the next generation keeps it."""
        self.position: int = info["position"]
        self.parents: Parents = read_parents(info["parents"])
        """The IDs of its parents: none, one or two."""
        self.species: int = info["species"]
        """The ID of its species."""
        self.fitness: float | None = info["fitness"]
        """`None` in the current generation."""

    @property
    def network(self) -> Network:
        """Its network."""
        return self._generation[self.position]

    def genome(self) -> Genome:
        """The structure of its network."""
        return Genome.read(self._generation._raw.genome(self.position))

    def __repr__(self) -> str:
        return f"<Individual {self.id}, fitness {self.fitness}>"
