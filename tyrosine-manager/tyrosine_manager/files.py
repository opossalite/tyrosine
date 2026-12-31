# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Reads the files of a Tyrosine project directly. Never writes and never locks: that is in
changes.py.

It works while a lineage is being evolved elsewhere: Tyrosine writes every file under a
temporary name and renames it into place, so a reader never sees half a file.

The formats are defined in tyrosine/src/persist.rs. Generation files store their fields
by position, so `_GENERATION`, `_STATE` and the other field lists below must follow the
field order there exactly. tests/test_files.py checks this module against the server.

Lineages, generations and genomes are returned as the same dictionaries the server sends
(`LineageSummary`, `GenerationInfo` and `GenomeView` in docs/INTERFACES.md).
"""

import bisect
import math
import os
import re
import sys
import zlib
from pathlib import Path

import msgpack

from tyrosine_manager import comments

# The newest format version of each file kind that this module understands.
_VERSIONS = {"tyrosine.lineage": 4, "tyrosine.generation": 2}
# A generation file in this version was trimmed: it has None instead of the genomes, the random
# generator and the innovation records, and one more element at the end, a checksum.
TRIMMED_VERSION = 2

_GENERATION = ("fitness", "summary", "state")
_SUMMARY = ("best_fitness", "mean_fitness", "num_species", "best_species", "best_id",
            "best_position")
_STATE = ("generation", "rng", "innovations", "next_species_id", "next_individual_id",
          "best_fitness", "last_improved_generation", "individuals", "species")
_INDIVIDUAL = ("id", "parents", "species_id", "genome")
_GENOME = ("hidden_nodes", "connections")
_CONNECTION = ("innovation", "source", "target", "weight", "enabled")
_SPECIES = ("id", "representative", "members", "created_generation", "best_fitness",
            "last_improved_generation")

_FOUNDER = ("project", "lineage", "generation", "individual", "fitness")

_PLAIN_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_GENERATION_NAME = re.compile(r"generation-([0-9]+)\.msgpack")


class FileError(Exception):
    """A file is missing, damaged, or from a version of Tyrosine this module can't read."""


class Trimmed(FileError):
    """The networks of a generation are not saved. Tyrosine can compute them again, but this
    module can't."""


def default_root():
    """Where Tyrosine keeps named projects (`Project::default_root`), or None."""

    def folder(name):
        value = os.environ.get(name, "")
        return Path(value) if os.path.isabs(value) else None

    if os.name == "nt":
        base = folder("LOCALAPPDATA")
    elif sys.platform == "darwin":
        home = folder("HOME")
        base = home and home / "Library" / "Application Support"
    else:
        home = folder("HOME")
        base = folder("XDG_DATA_HOME") or (home and home / ".local" / "share")
    return base and base / "tyrosine"


def projects(root):
    """The projects under `root`, sorted by name."""
    names = sorted(n for n in _names(Path(root) / "projects") if _PLAIN_NAME.fullmatch(n))
    found = (Project(Path(root) / "projects" / name) for name in names)
    return [project for project in found if project.exists()]


def is_name(text):
    """Whether this can be the name of a project."""
    return _PLAIN_NAME.fullmatch(text) is not None


class Project:
    """A project folder."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name

    def exists(self):
        """Whether the folder is a project: it has a `lineages` folder."""
        return (self.path / "lineages").is_dir()

    def lineage_ids(self):
        """The ID of every lineage, sorted. A folder without a lineage.msgpack is left over
        from a crash while creating a lineage, and is not one."""
        folder = self.path / "lineages"
        return sorted(n for n in _names(folder)
                      if _PLAIN_NAME.fullmatch(n) and (folder / n / "lineage.msgpack").is_file())

    def lineages(self):
        """`(id, summary, error)` for every lineage, sorted by ID. One of `summary` and
        `error` is None: a damaged lineage does not hide the others."""
        named = self._comments()
        rows = []
        for lineage_id in self.lineage_ids():
            try:
                rows.append((lineage_id, self._summary(lineage_id, named), None))
            except FileError as e:
                rows.append((lineage_id, None, e))
        return rows

    def lineage(self, lineage_id):
        """The summary of one lineage."""
        return self._summary(lineage_id, self._comments())

    def num_evaluated(self, lineage_id):
        """The number of evaluated generations. It grows while the lineage is evolved."""
        matches = map(_GENERATION_NAME.fullmatch, _names(self._folder(lineage_id) / "generations"))
        return max((int(m[1]) + 1 for m in matches if m), default=0)

    def generation(self, lineage_id, number):
        """An evaluated generation, without genomes."""
        lineage = self.lineage_file(lineage_id)
        path = self.generation_path(lineage_id, number)
        fitness, summary, state = self._generation_file(path)
        with _decoding(path):
            species = _evaluated_species(fitness, state, config_at(lineage, number))
            return {
                "number": state["generation"],
                "summary": {"generation": state["generation"], **summary},
                "individuals": [
                    {"id": i["id"], "position": position, "parents": parents(i["parents"]),
                     "species": i["species_id"], "fitness": fitness[position]}
                    for position, i in enumerate(state["individuals"])
                ],
                "species": species,
            }

    def genome(self, lineage_id, number, position):
        """The genome of the individual at `position` in an evaluated generation."""
        lineage = self.lineage_file(lineage_id)
        _, individuals, _ = self.genomes(lineage_id, number)
        with _decoding(self.generation_path(lineage_id, number)):
            genome = individuals[position]["genome"]
            config = config_before(lineage, number)
            return genome_view(config["num_inputs"], config["num_outputs"],
                               genome["hidden_nodes"], genome["connections"])

    def genomes(self, lineage_id, number):
        """`(fitness, individuals, species)` of an evaluated generation: every individual with
        its `id` and `genome` (`hidden_nodes` and `connections`, as they are in the file), and
        the positions of the members of every species."""
        path = self.generation_path(lineage_id, number)
        fitness, _, state = self._generation_file(path)
        with _decoding(path):
            if len(fitness) != len(state["individuals"]):
                raise ValueError("the number of fitness values is not the population size")
            if state["innovations"] is None:
                raise Trimmed(f"Generation {number} of {lineage_id} was trimmed, so its networks "
                              "are not saved. A program that reads it with Tyrosine gets them "
                              "back.")
            return fitness, [{"id": i["id"], "genome": _fields(_GENOME, i["genome"])}
                             for i in state["individuals"]], [
                                 s["members"] for s in state["species"]]

    def is_trimmed(self, lineage_id, number):
        """Whether the networks of an evaluated generation are not saved."""
        with _GenerationParts(self.generation_path(lineage_id, number)) as parts:
            return parts.version == TRIMMED_VERSION

    def _folder(self, lineage_id):
        if not _PLAIN_NAME.fullmatch(lineage_id):
            raise FileError(f"{lineage_id!r} is not a lineage ID")
        return self.path / "lineages" / lineage_id

    def generation_path(self, lineage_id, number):
        return self._folder(lineage_id) / "generations" / f"generation-{number:06}.msgpack"

    def lineage_file(self, lineage_id):
        """What is in the lineage.msgpack of a lineage."""
        path = self._folder(lineage_id) / "lineage.msgpack"
        with _decoding(path):
            version, body = _body(path, "tyrosine.lineage")
            if version < 4:
                raise FileError("its format is too old")
            return body

    def _comments(self):
        """The names and notes. If the file can't be read there are none: that must not hide
        the lineages."""
        try:
            return comments.read(self.path)
        except (OSError, UnicodeError):
            return {}

    def _generation_file(self, path):
        with _decoding(path):
            version, body = _body(path, "tyrosine.generation")
            fields = _fields(_GENERATION, body[:-1] if version == TRIMMED_VERSION else body)
            state = fields["state"]
            # A changing compatibility threshold is saved as one more element at the end.
            state = _fields(_STATE, state[:len(_STATE)] if len(state) == len(_STATE) + 1 else state)
            state["individuals"] = [_fields(_INDIVIDUAL, i) for i in state["individuals"]]
            state["species"] = [_fields(_SPECIES, s) for s in state["species"]]
            return fields["fitness"], _fields(_SUMMARY, fields["summary"]), state

    def _summary(self, lineage_id, named):
        file = self.lineage_file(lineage_id)
        evaluated = self.num_evaluated(lineage_id)
        newest = {"best_fitness": None, "best_species": None}
        if evaluated:
            newest = read_summary(self.generation_path(lineage_id, evaluated - 1))
        name, notes = named.get(lineage_id, ("", ""))
        with _decoding(self._folder(lineage_id) / "lineage.msgpack"):
            return {
                "id": lineage_id,
                "config": file["config"],
                "earlier_configs": file.get("earlier_configs", []),
                "num_evaluated": evaluated,
                "forked_from": file["forked_from"],
                "best_fitness": newest["best_fitness"],
                "best_species": newest["best_species"],
                "created_at": file.get("created_at"),
                "name": name,
                "notes": notes,
                "founders": [{k: f[k] for k in _FOUNDER} for f in file.get("founders", ())],
            }


class History:
    """What spans several generations of a lineage: births, families and summaries.

    What is read here never changes, also if a generation is trimmed, so it is kept.
    """

    def __init__(self, project, lineage_id):
        self._project = project
        self._lineage_id = lineage_id
        self._next_ids = {}
        self._digests = {}
        self._shares = {}  # of founders, by the number of founders and generation
        self._origins = {}  # founder shares of the newest generation in `_shares`

    def born(self, individual, last):
        """The generation `individual` was born in, looking at generations 0 to `last`.
        None if it was not born by then.

        IDs are handed out in order, and every generation saves the next free one. So an
        individual was born in the first generation whose next free ID is above its own."""
        found = bisect.bisect_right(range(last + 1), individual, key=self._next_id)
        return found if found <= last else None

    def digest(self, number):
        """`summary`, `individuals` as `(id, parent IDs)`, and `species` as `(id, size)`."""
        if number not in self._digests:
            self._digests[number] = _digest(self._path(number))
        return self._digests[number]

    def ancestry(self, individual, last):
        """`{id: life}` of every ancestor: its `parents`, and the `first` and `last`
        generation it was alive in, looking at generations 0 to `last`."""
        lives = self._lives(last)
        found = {}
        waiting = list(lives[individual]["parents"])
        while waiting:
            ancestor = waiting.pop()
            if ancestor not in found:
                found[ancestor] = lives[ancestor]
                waiting.extend(lives[ancestor]["parents"])
        return found

    def descendants(self, individual, last):
        """The same for everyone who descends from an individual."""
        family = {individual}
        found = {}
        # In order of birth, so parents come before their children.
        for i, life in self._lives(last).items():
            if not family.isdisjoint(life["parents"]):
                family.add(i)
                found[i] = life
        return found

    def founder_shares(self, count, last):
        """How much of each generation from 0 to `last` comes from each of the `count`
        founders, in individuals: a list for each generation.

        Individual `i` of generation 0 comes from founder `i % count`. A child comes from
        its parents in equal parts."""
        shares = self._shares.setdefault(count, [])
        origins = self._origins.get(count, {})
        for number in range(len(shares), last + 1):
            before, origins = origins, {}
            total = [0.0] * count
            for i, parents in self.digest(number)["individuals"]:
                if i in before:  # an elite
                    origin = before[i]
                elif number == 0:
                    origin = {i % count: 1.0}
                elif len(parents) == 1:
                    origin = before[parents[0]]
                else:
                    origin = {}
                    for parent in parents:
                        for founder, share in before[parent].items():
                            origin[founder] = origin.get(founder, 0.0) + share / 2
                origins[i] = origin
                for founder, share in origin.items():
                    total[founder] += share
            shares.append(total)
            self._origins[count] = origins
        return shares[:last + 1]

    def _lives(self, last):
        lives = {}
        for number in range(last + 1):
            for i, parents in self.digest(number)["individuals"]:
                if i in lives:
                    lives[i]["last"] = number
                else:
                    lives[i] = {"parents": parents, "first": number, "last": number}
        return lives

    def _path(self, number):
        return self._project.generation_path(self._lineage_id, number)

    def _next_id(self, number):
        if number not in self._next_ids:
            self._next_ids[number] = _next_individual_id(self._path(number))
        return self._next_ids[number]


# --- Decoding ---


class _GenerationParts:
    """Walks through a generation file, so that only the parts needed are decoded: most of
    a file is genomes. Use it in a `with` block."""

    def __init__(self, path):
        self._path = path
        self._decoding = _decoding(path)

    def __enter__(self):
        try:
            data = self._path.read_bytes()
        except OSError as e:
            raise FileError(f"{self._path}: {e.strerror}") from e
        self.data = data
        self._unpacker = msgpack.Unpacker(max_buffer_size=max(len(data), 1))
        self._unpacker.feed(data)
        self.next, self.skip = self._unpacker.unpack, self._unpacker.skip
        self.tell = self._unpacker.tell
        try:
            self.enter(4)
            kind, self.version, written_by = (self.next() for _ in range(3))
            _check_envelope(self._path, "tyrosine.generation", kind, self.version, written_by)
            self.enter(len(_GENERATION) + (self.version == TRIMMED_VERSION))
        except Exception as e:
            self.__exit__(type(e), e, None)
            raise
        return self

    def __exit__(self, kind, error, traceback):
        if isinstance(error, (msgpack.UnpackException, msgpack.OutOfData)):
            error = ValueError("incomplete")
        self._decoding.__exit__(kind, error, traceback)

    def enter(self, *lengths):
        """Go into an array, which must have one of these lengths if any are given."""
        length = self._unpacker.read_array_header()
        if lengths and length not in lengths:
            raise ValueError(f"expected {lengths[0]} fields, found {length}")
        return length

    def enter_state(self):
        # A changing compatibility threshold is saved as one more element at the end.
        self.enter(len(_STATE), len(_STATE) + 1)

    def skip_to(self, names, start, wanted):
        for _ in range(names.index(start), names.index(wanted)):
            self.skip()


def read_summary(path):
    """The summary of a generation file, without decoding the rest."""
    with _GenerationParts(path) as parts:
        parts.skip()  # fitness
        return _fields(_SUMMARY, parts.next())


def trimmed(path):
    """What a generation file holds once it is trimmed (`TrimmedGenerationFile`), or None if it
    is already."""
    with _GenerationParts(path) as parts:
        if parts.version == TRIMMED_VERSION:
            return None
        fitness, summary = parts.next(), parts.next()
        start = parts.tell()
        parts.skip()
        encoded = parts.data[start:parts.tell()]
        # Without the changing compatibility threshold, if there is one.
        state = _fields(_STATE, msgpack.unpackb(encoded)[:len(_STATE)])
        state["rng"] = state["innovations"] = None
        state["individuals"] = [_without(_INDIVIDUAL, i, "genome") for i in state["individuals"]]
        state["species"] = [_without(_SPECIES, s, "representative") for s in state["species"]]
        return [fitness, summary, list(state.values()), zlib.crc32(encoded)]


def _without(names, values, name):
    return list({**_fields(names, values), name: None}.values())


def _next_individual_id(path):
    with _GenerationParts(path) as parts:
        parts.skip_to(_GENERATION, "fitness", "state")
        parts.enter_state()
        parts.skip_to(_STATE, "generation", "next_individual_id")
        return int(parts.next())


def _digest(path):
    with _GenerationParts(path) as parts:
        parts.skip()  # fitness
        summary = _fields(_SUMMARY, parts.next())
        parts.enter_state()
        parts.skip_to(_STATE, "generation", "individuals")
        individuals, species = [], []
        for _ in range(parts.enter()):
            parts.enter(len(_INDIVIDUAL))
            individuals.append((parts.next(), tuple(parts.next())))
            parts.skip_to(_INDIVIDUAL, "species_id", "genome")
            parts.skip()
        for _ in range(parts.enter()):
            parts.enter(len(_SPECIES))
            species_id = parts.next()
            parts.skip()  # representative
            species.append((species_id, len(parts.next())))
            parts.skip_to(_SPECIES, "created_generation", "last_improved_generation")
            parts.skip()
        return {"summary": summary, "individuals": individuals, "species": species}


class _decoding:
    """Turns the errors that damaged data causes into a FileError naming the file."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        pass

    def __exit__(self, kind, error, traceback):
        if isinstance(error, (KeyError, IndexError, TypeError, ValueError, AttributeError,
                              ZeroDivisionError)):
            raise FileError(f"{self.path}: damaged ({error!r})") from error


def _names(folder):
    """The names in a folder, without temporary files and other hidden ones."""
    try:
        return [n for n in os.listdir(folder) if not n.startswith(".") and ".tmp-" not in n]
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as e:
        raise FileError(f"{folder}: {e.strerror}") from e


def _body(path, kind):
    """`(format version, body)` of a file, after checking what the envelope says it is."""
    try:
        data = path.read_bytes()
    except OSError as e:
        raise FileError(f"{path}: {e.strerror}") from e
    try:
        envelope = msgpack.unpackb(data)
    except Exception as e:  # msgpack raises many unrelated types
        raise FileError(f"{path}: damaged ({e!r})") from e
    if isinstance(envelope, dict):
        envelope = [envelope[k] for k in ("kind", "format_version", "tyrosine_version", "body")]
    found, version, written_by, body = envelope
    _check_envelope(path, kind, found, version, written_by)
    return version, body


def _check_envelope(path, kind, found, version, written_by):
    if found != kind:
        raise FileError(f"{path}: expected a {kind} file, found {found!r}")
    if not 1 <= version <= _VERSIONS[kind]:
        raise FileError(f"{path}: written by Tyrosine {written_by} in format version {version}; "
                        f"this program reads up to version {_VERSIONS[kind]}")


def _fields(names, values):
    """Name the values of a positional record. Any other number of them means that the
    format changed, so it is an error rather than a guess."""
    if len(values) != len(names):
        raise ValueError(f"expected {len(names)} fields, found {len(values)}")
    return dict(zip(names, values))


def genome_view(num_inputs, num_outputs, hidden_nodes, connections):
    """A genome as the server sends it (`GenomeView`)."""
    first_output = num_inputs + 1
    first_hidden = first_output + num_outputs
    nodes = [{"id": 0, "kind": "Bias"}]
    nodes += [{"id": n, "kind": "Input"} for n in range(1, first_output)]
    nodes += [{"id": n, "kind": "Output"} for n in range(first_output, first_hidden)]
    nodes += [{"id": n, "kind": "Hidden"} for n in hidden_nodes]
    return {"nodes": nodes, "connections": [_fields(_CONNECTION, c) for c in connections]}


def parents(ids):
    if not ids:
        return "None"
    return {"One": ids[0]} if len(ids) == 1 else {"Two": list(ids)}


# --- What the files don't store ---
#
# A species' share and offspring are not in the files. The code below repeats
# `Population::allocate` (population.rs) and selection.rs, operation by operation, so the
# results are bit-identical.


def _sum(values):
    """Adds from left to right, like Rust. Python's own sum() rounds differently: since
    3.12 it corrects for rounding errors."""
    total = 0.0
    for value in values:
        total += value
    return total


def sort_key(x):
    """Sorts like Rust's `f64::total_cmp` for finite values: -0.0 is below 0.0."""
    return (x, math.copysign(1.0, x))


def _best_first(indices, value):
    """Sorted by `value`, highest first; ties keep their order."""
    return sorted(indices, key=lambda i: sort_key(value(i)), reverse=True)


def config_at(file, generation):
    """The settings that the offspring of a generation were made with, from what is in the
    lineage.msgpack. A fork can change them; the earlier ones are kept, oldest first."""
    return config_before(file, generation + 1)


def config_before(file, generation):
    """The settings a generation was made with. Its size and the inputs and outputs of its
    networks follow from these."""
    return next((e["config"] for e in file.get("earlier_configs", ())
                 if generation <= e["before"]), file["config"])


def _evaluated_species(fitness, state, config):
    """The species of a generation, with the effects of evaluating it."""
    if len(fitness) != len(state["individuals"]):
        raise ValueError("the number of fitness values is not the population size")
    generation = state["generation"]
    ranked = [_best_first(sorted(s["members"]), lambda i: fitness[i]) for s in state["species"]]

    best_so_far = state["best_fitness"]
    population_improved = state["last_improved_generation"]
    species = []
    scores = _rank_scores(fitness)
    for s, members in zip(state["species"], ranked):
        best = fitness[members[0]]
        improved = s["best_fitness"] is None or best > s["best_fitness"]
        if best_so_far is None or best > best_so_far:
            best_so_far, population_improved = best, generation
        species.append({
            "id": s["id"],
            "members": s["members"],
            "created_generation": s["created_generation"],
            "best_fitness": best if improved else s["best_fitness"],
            "last_improved_generation": generation if improved else s["last_improved_generation"],
            "mean_fitness": _sum(fitness[m] for m in s["members"]) / len(members),
            "share": _sum(scores[m] for m in members) / len(members),
        })

    by_best = _best_first(range(len(species)), lambda k: fitness[ranked[k][0]])
    limit = config["population_stagnation_limit"]
    if limit is not None and generation - population_improved >= limit:
        eligible = by_best[:2]
    else:
        limit = config["species_stagnation_limit"]
        eligible = [k for k, s in enumerate(species)
                    if k == by_best[0] or limit is None
                    or generation - s["last_improved_generation"] < limit]
    shares = [s["share"] if k in eligible else 0.0 for k, s in enumerate(species)]
    for s, offspring in zip(species, _apportion(shares, config["population_size"])):
        s["offspring"] = offspring
    return species


def _rank_scores(fitness):
    n = len(fitness)
    order = sorted(range(n), key=lambda i: sort_key(fitness[i]))
    scores = [0.0] * n
    start = 0
    while start < n:
        end = start + 1
        while end < n and fitness[order[end]] == fitness[order[start]]:
            end += 1
        for i in order[start:end]:
            scores[i] = (start + 1 + end) / 2.0 / n
        start = end
    return scores


def _apportion(shares, total):
    if not _sum(shares) > 0.0:
        shares = [1.0] * len(shares)
    share_sum = _sum(shares)
    quotas = [total * s / share_sum for s in shares]
    slots = [math.floor(q) for q in quotas]
    priority = sorted(range(len(shares)),
                      key=lambda i: (-(quotas[i] - math.floor(quotas[i])), -shares[i], i))
    missing = total - sum(slots)
    for k in range(missing):
        slots[priority[k % len(priority)]] += 1
    # Rounding can, in rare cases, hand out a slot or two too many.
    for i in reversed(priority):
        if missing >= 0:
            break
        taken = min(slots[i], -missing)
        slots[i] -= taken
        missing += taken
    return slots
