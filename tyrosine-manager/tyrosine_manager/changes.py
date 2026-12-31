# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Everything that changes the files of a project: creating, forking, trimming and deleting
lineages.
Also shared files, which only the manager knows.

This follows the commit protocol described in tyrosine/src/lineage.rs. A folder is a lineage
once it has a lineage.msgpack, so that file is written last and deleted first. Whoever
changes a lineage holds the lock on its lineage.lock, which Tyrosine respects too.

What is written must be what Tyrosine reads. The formats are defined in
tyrosine/src/persist.rs, and tests/test_changes.py opens the results with Tyrosine.
"""

import contextlib
import copy
import functools
import itertools
import math
import os
import shutil
import time

import msgpack

from tyrosine_manager import __version__, files

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_SHARED = "tyrosine.shared"
_SHARED_VERSION = 2

# Shared files come from other people, so what they claim is checked before memory or time
# is spent on it. Real files are far below these limits.
_MOST_GENES = 50_000_000
_MOST_WORK = 20_000_000_000


class Problem(Exception):
    """Something could not be done. The text is for the user."""


def _problems(function):
    """Turns the errors of files into Problems."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except OSError as e:
            where = f"{e.filename}: " if e.filename else ""
            raise Problem(f"{where}{e.strerror or e}") from e
        except files.FileError as e:
            raise Problem(str(e)) from e

    return wrapper


# --- Settings ---

_DEFAULTS = {
    "num_inputs": 1,
    "num_outputs": 1,
    "population_size": 150,
    "seed": 0,
    "species_weight_coefficient": 0.4,
    "species_compatibility_threshold": 3.0,
    "target_species": None,
    "species_normalize_min_connections": 20,
    "initial_connectivity": "Full",
    "weight_init_range": 2.0,
    "weight_mutation_rate": 0.8,
    "weight_perturb_rate": 0.9,
    "weight_perturb_range": 3.0,
    "weight_limit": 5.0,
    "add_node_rate": 0.03,
    "add_connection_rate": 0.05,
    "connection_toggle_rate": 0.0,
    "disable_inherit_rate": 0.75,
    "mutate_only_rate": 0.25,
    "interspecies_mating_rate": 0.001,
    "species_stagnation_limit": 15,
    "population_stagnation_limit": None,
    "survival_rate": 0.2,
    "elitism_min_species_size": 6,
    "trim_history": True,
}
REQUIRED = ("num_inputs", "num_outputs")  # the values above are only a start for the form
# Settings that None turns off. All but `weight_limit` are whole numbers from 1.
CAN_BE_OFF = {"target_species", "species_normalize_min_connections", "weight_limit",
              "species_stagnation_limit", "population_stagnation_limit",
              "elitism_min_species_size"}
_NOT_NEGATIVE = {"species_weight_coefficient", "weight_perturb_range"}
_POSITIVE = {"species_compatibility_threshold", "weight_init_range", "weight_limit"}


# These only affect generation 0, so a fork can't change them.
FIXED_IN_FORKS = ("seed", "initial_connectivity")


def default_config():
    """The configuration Tyrosine uses if you change nothing (`LineageConfig::new(1, 1)`)."""
    return copy.deepcopy(_DEFAULTS)


def check(config):
    """Raise Problem if Tyrosine would refuse this configuration (`LineageConfig::validate`).
    Otherwise return it complete, with every number in the type Tyrosine stores."""
    for name in config:
        if name not in _DEFAULTS:
            raise Problem(f"There is no setting {name}.")
    for name in REQUIRED:
        if name not in config:
            raise Problem(f"The setting {name} is missing.")
    checked = {}
    for name, default in _DEFAULTS.items():
        value = config.get(name, default)
        if name == "initial_connectivity":
            if isinstance(value, dict) and list(value) == ["Partial"]:
                value = {"Partial": _number(name, value["Partial"], float)}
                _require(0.0 <= value["Partial"] <= 1.0, name, "from 0 to 1", value["Partial"])
            else:
                _require(value in ("Full", "None"), name, "Full, Partial or None", value)
        elif isinstance(default, bool):
            _require(isinstance(value, bool), name, "true or false", value)
        elif value is None and name in CAN_BE_OFF:
            pass
        elif name in CAN_BE_OFF and name != "weight_limit":
            value = _number(name, value, int)
            _require(value >= 1, name, "at least 1", value)
            _require(name != "target_species" or value < 2**32, name, "below 2^32", value)
        elif isinstance(default, int):
            value = _number(name, value, int)
        else:
            value = _number(name, value, float)
            if name == "survival_rate":
                _require(0.0 < value <= 1.0, name, "above 0 and at most 1", value)
            elif name in _NOT_NEGATIVE:
                _require(math.isfinite(value) and value >= 0.0, name, "0 or more", value)
            elif name in _POSITIVE:
                _require(math.isfinite(value) and value > 0.0, name, "above 0", value)
            else:  # a chance
                _require(0.0 <= value <= 1.0, name, "from 0 to 1", value)
        checked[name] = value
    if checked["population_size"] < 1:
        raise Problem("The population must have at least 1 network.")
    if checked["num_outputs"] < 1:
        raise Problem("A network needs at least one output.")
    if checked["num_inputs"] + checked["num_outputs"] >= (2**32 - 1) // 2:
        raise Problem("There are too many inputs or outputs.")
    return checked


def _require(condition, name, wanted, value):
    if not condition:
        raise Problem(f"{name} must be {wanted}, not {value}.")


def _number(name, value, kind):
    if isinstance(value, bool) or not isinstance(value, (int, float) if kind is float else int):
        raise Problem(f"{name} must be a {'whole ' if kind is int else ''}number, not {value!r}.")
    if kind is int and not 0 <= value < 2**64:
        raise Problem(f"{name} must be from 0 to 2^64 - 1.")
    return kind(value)


# --- Lineages ---


@_problems
def create(project, lineage_id, config, picks=(), data=None):
    """Create a lineage: from `picks`, from the shared file `data`, or
    from random networks."""
    config = check(config)
    founders = []
    if data is not None:
        shared = _read_shared(data)
        _check_size(shared, config["population_size"])
        founders = _founders(_shared_candidates(shared), config)
    elif picks:
        founders = _founders(_candidates(picks), config)
    file = {
        "lineage_id": lineage_id,
        "config": config,
        "forked_from": None,
        "created_at": int(time.time()),
    }
    if founders:
        file["founders"] = founders
    with _new_lineage(project, lineage_id) as folder:
        _write_lineage(folder, file)


@_problems
def fork(project, lineage_id, fork_id, generation, config=None):
    """Create a lineage, called `fork_id`, that continues after a generation of another one.
    With `config`, it has these settings from there on (`Lineage::fork_from_with`)."""
    file = project.lineage_file(lineage_id)
    project.generation(lineage_id, generation)  # refuse a damaged one before writing anything
    current = fork_config(file, generation)
    config = current if config is None else check(config)
    for name in FIXED_IN_FORKS:
        if config[name] != current[name]:
            raise Problem(f"A fork can't change {name}, which only affects generation 0.")
    for name in REQUIRED:
        if config[name] < current[name]:
            raise Problem(f"A fork can't have fewer {name}: {config[name]} instead of "
                          f"{current[name]}.")
    # Like `Core::fork_from` in Rust.
    trim = config.get("trim_history", _DEFAULTS["trim_history"])
    made_with = {**files.config_before(file, generation), "trim_history": trim}
    earlier = [e for e in file.pop("earlier_configs", ()) if e["before"] < generation]
    if made_with != {**config, "trim_history": trim}:
        earlier.append({"config": made_with, "before": generation})
    if earlier:
        file["earlier_configs"] = earlier
    with _new_lineage(project, fork_id) as folder:
        for number in range(generation + 1):
            path = project.generation_path(lineage_id, number)
            body = files.trimmed(path) if trim and not is_kept(number, generation) else None
            _write(folder / "generations" / path.name,
                   path.read_bytes() if body is None else _encode_trimmed(body))
        _write_lineage(folder, {
            **file, "lineage_id": fork_id, "config": config, "created_at": int(time.time()),
            "forked_from": {"lineage": lineage_id, "generation": generation}})


def fork_config(file, generation):
    """The settings a fork has unless they are changed: those of the generation it starts from.
    But trimming is about the whole lineage, so that is as it is now."""
    return {**files.config_at(file, generation),
            "trim_history": file["config"].get("trim_history", _DEFAULTS["trim_history"])}


def is_kept(generation, newest):
    """Whether trimming keeps a generation in full when `newest` is the newest evaluated one:
    `is_kept` in lineage.rs."""
    return (generation % 10 ** min(len(str(generation)) - 1, 3) == 0
            or newest - generation < 10)


@_problems
def trim(project, lineage_id, progress=lambda done, total: True):
    """Trim an existing lineage, and turn on `trim_history` so that Tyrosine keeps it that way.

    `progress` is called before each generation, and stops it by returning False. What was
    trimmed by then stays so, which is fine: every generation still works. Returns whether it
    was finished."""
    if lineage_id not in project.lineage_ids():
        raise Problem(f"There is no lineage {lineage_id}.")
    folder = project.path / "lineages" / lineage_id
    with _lock(folder):
        file = project.lineage_file(lineage_id)
        evaluated = project.num_evaluated(lineage_id)
        numbers = [n for n in range(evaluated) if not is_kept(n, evaluated - 1)]
        for done, number in enumerate(numbers):
            if not progress(done, len(numbers)):
                return False
            path = project.generation_path(lineage_id, number)
            body = files.trimmed(path)
            if body is not None:
                _write(path, _encode_trimmed(body))
        file["config"]["trim_history"] = True
        _write_lineage(folder, file)
    return True


@_problems
def delete(project, lineage_id):
    """Delete a lineage for good. A damaged one too."""
    if lineage_id not in project.lineage_ids():
        raise Problem(f"There is no lineage {lineage_id}.")
    folder = project.path / "lineages" / lineage_id
    with _lock(folder):
        # Somebody else may have deleted it before we had the lock.
        if not (folder / "lineage.msgpack").is_file():
            raise Problem(f"There is no lineage {lineage_id}.")
        (folder / "lineage.msgpack").unlink()  # the commit
        _flush_folder(folder)
    # The lineage is gone. If this fails, only a folder nobody looks at is left.
    shutil.rmtree(folder, ignore_errors=True)


@contextlib.contextmanager
def _new_lineage(project, lineage_id):
    """The folder of a new lineage, locked. Writing its lineage.msgpack is up to the caller; if
    that does not happen, the folder is deleted again. Like `claim` in Rust."""
    if not files.is_name(lineage_id):
        raise Problem("Choose an ID for the new lineage: 1 to 64 letters, digits, - or _.")
    folder = project.path / "lineages" / lineage_id

    def must_be_free():
        if (folder / "lineage.msgpack").exists():
            raise Problem(f"There is already a lineage {lineage_id}.")
    must_be_free()
    folder.mkdir(parents=True, exist_ok=True)
    ours = False
    try:
        with _lock(folder):
            must_be_free()  # another program may have created it before we had the lock
            ours = True
            # A crash while forking or deleting leaves generations without a lineage.msgpack.
            if (folder / "generations").exists():
                shutil.rmtree(folder / "generations")
            yield folder
    except BaseException:
        if ours and not (folder / "lineage.msgpack").exists():
            shutil.rmtree(folder, ignore_errors=True)
        raise


@contextlib.contextmanager
def _lock(folder):
    """Hold the lock of a lineage: the same one as `File::try_lock` in Rust."""
    handle = os.open(folder / "lineage.lock", os.O_RDWR | os.O_CREAT, 0o666)
    try:
        try:
            if os.name == "nt":
                msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as e:
            raise Problem("The lineage is open in a program that evolves it. Close it there "
                          "first.") from e
        yield
    finally:
        os.close(handle)  # this releases it


def _write_lineage(folder, file):
    """The commit of a new lineage, or of a change to its settings."""
    _write(folder / "lineage.msgpack", _encode("tyrosine.lineage", 4, file))


def _encode(kind, version, body):
    return msgpack.packb({"kind": kind, "format_version": version,
                          "tyrosine_version": f"manager {__version__}", "body": body})


def _encode_trimmed(body):
    """A trimmed generation file. Like Tyrosine's, it stores the envelope by position too."""
    return msgpack.packb(["tyrosine.generation", files.TRIMMED_VERSION, f"manager {__version__}",
                          body])


def _write(path, data):
    """Write a file completely or not at all, and wait until it is on the disk."""
    path.parent.mkdir(exist_ok=True)
    # Tyrosine deletes what is left of such a file after a crash.
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-manager")
    try:
        with open(temporary, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    _flush_folder(path.parent)


def _flush_folder(folder):
    if os.name != "nt":  # Windows can't, and does not need it
        handle = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)


# --- Starting from chosen networks ---
#
# A candidate is a network that will be a founder, still with the numbering of its source:
# `source` (numbers mean the same within one), `num_inputs`, `num_outputs`, `hidden`,
# `connections` as (innovation, source, target, weight, enabled), and `record`, which says
# where it came from.


@_problems
def suggest_config(picks):
    """Suggested settings for a lineage that starts from `picks`:

    - As many inputs and outputs as the picks with the most. Fewer are not possible.
    - 10 individuals for each pick, at least 150, and the same number for each. With fewer
      than 6, evolution can lose a pick at once, because only species with at least
      `elitism_min_species_size` members keep their best network unchanged.
    - A compatibility threshold no larger than the smallest distance between two picks, so
      that they stay in different species at first (but at least 1).
    """
    candidates = _candidates(picks)
    config = default_config()
    for name in REQUIRED:
        config[name] = max(c[name] for c in candidates)
    size = max(config["population_size"], 10 * len(picks))
    config["population_size"] = -(-size // len(picks)) * len(picks)
    genomes = [connections for _, connections in _merge(candidates, config)]
    threshold = config["species_compatibility_threshold"]
    for i, a in enumerate(genomes):
        for b in genomes[:i]:
            threshold = min(threshold, _distance(a, b, config))
    config["species_compatibility_threshold"] = max(threshold, 1.0)
    return config


def _candidates(picks):
    found = []
    for species, pick in enumerate(picks):
        file = pick.project.lineage_file(pick.lineage)
        fitness, individuals, _ = pick.project.genomes(pick.lineage, pick.generation)
        position = next((k for k, i in enumerate(individuals) if i["id"] == pick.individual), None)
        if position is None:
            raise Problem(f"Individual {pick.individual} is not in generation {pick.generation} "
                          f"of {pick.lineage}.")
        found.append(_candidate(
            (pick.project.path.resolve(), pick.lineage),
            files.config_before(file, pick.generation), individuals[position]["genome"],
            {"project": pick.project.path.resolve().name, "lineage": pick.lineage,
             "generation": pick.generation, "individual": pick.individual,
             "fitness": fitness[position], "species": species}))
    return found


def _candidate(source, config, genome, record):
    hidden, connections = genome["hidden_nodes"], [tuple(c) for c in genome["connections"]]
    try:
        _check_genome(config["num_inputs"], config["num_outputs"], hidden, connections)
    except (ValueError, TypeError) as e:
        raise Problem(f"Individual {record['individual']} is corrupt: {e}.") from e
    return {"source": source, "num_inputs": config["num_inputs"],
            "num_outputs": config["num_outputs"], "hidden": hidden, "connections": connections,
            "record": record}


def _founders(candidates, config):
    """The founders to store in a new lineage."""
    if len(candidates) > config["population_size"]:
        raise Problem(f"A population of {config['population_size']} can't start from "
                      f"{len(candidates)} individuals.")
    return [{**c["record"], "genome": {"hidden_nodes": hidden, "connections": connections}}
            for c, (hidden, connections) in zip(candidates, _merge(candidates, config))]


def _merge(candidates, config):
    """`(hidden nodes, connections)` of every candidate, renumbered for one new lineage.

    Innovation numbers and hidden nodes are numbered separately in each lineage, so the same
    number can mean unrelated things in two of them. Afterwards genes from the same source
    still line up, and genes from different sources only where they connect the same inputs
    and outputs directly.

    Inputs and outputs keep their order: the inputs of a smaller network become the first
    inputs of the new lineage, and its outputs the first outputs."""
    num_inputs, num_outputs = config["num_inputs"], config["num_outputs"]
    for c in candidates:
        if c["num_inputs"] > num_inputs or c["num_outputs"] > num_outputs:
            raise Problem(f"Individual {c['record']['individual']} has {c['num_inputs']} inputs "
                          f"and {c['num_outputs']} outputs. The new lineage needs at least as "
                          "many.")
    next_node = num_inputs + num_outputs + 1
    innovations = {}  # (source node, target node): innovation number
    merged = [None] * len(candidates)
    by_source = {}
    for k, c in enumerate(candidates):
        by_source.setdefault(c["source"], []).append(k)
    for same in by_source.values():
        shift = num_inputs - candidates[same[0]]["num_inputs"]
        # New numbers for the hidden nodes, in the order of the old ones.
        nodes = {}
        for node in sorted({n for k in same for n in candidates[k]["hidden"]}):
            nodes[node] = next_node
            next_node += 1
        if next_node >= 2**32:
            raise Problem("There are too many inputs, outputs or nodes.")

        def new_node(node, nodes=nodes, shift=shift, k=same[0]):
            if node in nodes:
                return nodes[node]
            return node if node <= candidates[k]["num_inputs"] else node + shift

        # New innovation numbers, in the order of the old ones. So a network adds up its
        # inputs in the same order as before, and its outputs stay exactly the same (except
        # for direct connections that an earlier source already had).
        genes = {}
        for k in same:
            for innovation, source, target, _, _ in candidates[k]["connections"]:
                if genes.setdefault(innovation, (source, target)) != (source, target):
                    raise Problem(f"Innovation {innovation} does not mean the same connection "
                                  "in every network.")
        for _, (source, target) in sorted(genes.items()):
            innovations.setdefault((new_node(source), new_node(target)), len(innovations))
        for k in same:
            connections = []
            for _, source, target, weight, enabled in candidates[k]["connections"]:
                pair = new_node(source), new_node(target)
                connections.append((innovations[pair], *pair, weight, enabled))
            connections.sort(key=lambda c: c[0])
            merged[k] = [nodes[n] for n in candidates[k]["hidden"]], connections
    return merged


def _distance(a, b, config):
    """How different two networks are: `Genome::distance`."""
    a, b = {c[0]: c[3] for c in a}, {c[0]: c[3] for c in b}
    shared = sorted(a.keys() & b.keys())
    difference = 0.0
    for innovation in shared:
        difference += abs(a[innovation] - b[innovation])
    larger = max(len(a), len(b))
    least = config["species_normalize_min_connections"]
    n = 1.0 if least is None or larger < least else float(larger)
    return ((len(a) + len(b) - 2 * len(shared)) / n
            + config["species_weight_coefficient"] * (difference / len(shared) if shared else 0.0))


def _check_genome(num_inputs, num_outputs, hidden, connections):
    """Raise ValueError unless this is a network Tyrosine accepts (`Genome::from_record`)."""
    first_hidden = num_inputs + num_outputs + 1
    if any(type(n) is not int or not first_hidden <= n < 2**32 for n in hidden) or any(
            a >= b for a, b in itertools.pairwise(hidden)):
        raise ValueError("its hidden nodes are not numbered correctly")
    nodes = {*range(first_hidden), *hidden}
    pairs = set()
    targets = {}
    last = -1
    for innovation, source, target, weight, enabled in connections:
        if type(innovation) is not int or not last < innovation < 2**64:
            raise ValueError("its connections are not numbered correctly")
        last = innovation
        if type(source) is not int or type(target) is not int or type(enabled) is not bool:
            raise ValueError(f"connection {innovation} is not one")
        if source not in nodes or target not in nodes or target <= num_inputs:
            raise ValueError(f"connection {innovation} joins nodes that it can't")
        if (source, target) in pairs:
            raise ValueError(f"connection {innovation} is there twice")
        if type(weight) is not float or not math.isfinite(weight):
            raise ValueError(f"the weight of connection {innovation} is not a number")
        pairs.add((source, target))
        targets.setdefault(source, []).append(target)
    # Take away nodes that nothing leads to, until none are left. What stays is a circle.
    incoming = dict.fromkeys(nodes, 0)
    for _, target in pairs:
        incoming[target] += 1
    ready = [n for n, count in incoming.items() if count == 0]
    removed = 0
    while ready:
        removed += 1
        for target in targets.get(ready.pop(), ()):
            incoming[target] -= 1
            if incoming[target] == 0:
                ready.append(target)
    if removed != len(nodes):
        raise ValueError("its connections form a circle")


# --- Shared files ---


@_problems
def share(project, lineage_id, generation, individual=None):
    """The contents of a file to give to someone else: one individual, or a generation. It
    says nothing about this computer, not even the name of the project."""
    file = project.lineage_file(lineage_id)
    fitness, individuals, species = project.genomes(lineage_id, generation)
    shared = []
    for k, members in enumerate(species):
        for m in members:
            if individual in (None, individuals[m]["id"]):
                shared.append({"id": individuals[m]["id"], "fitness": fitness[m],
                               "species": k if individual is None else 0,
                               "genome": individuals[m]["genome"]})
    if not shared:
        raise Problem(f"Individual {individual} is not in generation {generation} of "
                      f"{lineage_id}.")
    return _encode(_SHARED, _SHARED_VERSION, {
        "config": files.config_before(file, generation), "lineage": lineage_id, "generation": generation,
        "individuals": shared})


@_problems
def shared_config(data):
    """The settings in a shared file: those the shared generation was made with."""
    return _read_shared(data)["config"]


@_problems
def preview(data):
    """What is in a shared file: `(configuration, [(where it came from, genome)])`."""
    shared = _read_shared(data)
    config = shared["config"]
    return config, [
        (c["record"], files.genome_view(config["num_inputs"], config["num_outputs"],
                                        c["hidden"], c["connections"]))
        for c in _shared_candidates(shared)]


def _read_shared(data):
    """The checked contents of a shared file, with a complete `config`."""
    try:
        envelope = msgpack.unpackb(data)
        if envelope["kind"] != _SHARED:
            raise ValueError("it is another kind of file")
        version = envelope["format_version"]
        if type(version) is not int or version < 1 or type(envelope["tyrosine_version"]) is not str:
            raise ValueError("it has no version")
        if version != _SHARED_VERSION:
            age = "a newer" if version > _SHARED_VERSION else "an older"
            raise Problem(f"The shared file is from {age} version of the manager.")
        body = envelope["body"]
        shared = {"lineage": body["lineage"], "generation": body["generation"],
                  "individuals": [
                      {"id": i["id"], "fitness": float(i["fitness"]), "species": i["species"],
                       "genome": {name: i["genome"][name]
                                  for name in ("hidden_nodes", "connections")}}
                      for i in body["individuals"]]}
        config = body["config"]
        if type(config) is not dict:
            raise ValueError("it has no settings")
        individuals = shared["individuals"]
        if not individuals:
            raise ValueError("it holds no individuals")
        if type(shared["lineage"]) is not str or any(
                type(n) is not int or not 0 <= n < 2**64
                for n in (shared["generation"], *(i["id"] for i in individuals))):
            raise ValueError("it does not say where it comes from")
        if not all(math.isfinite(i["fitness"]) for i in individuals):
            raise ValueError("a fitness is not finite")
        species = {i["species"] for i in individuals}
        if any(type(s) is not int for s in species) or species != set(range(len(species))):
            raise ValueError("its species are not numbered without gaps")
        for i in individuals:
            len(i["genome"]["hidden_nodes"]), len(i["genome"]["connections"])
    except Problem:
        raise
    except Exception as e:  # msgpack raises many unrelated types
        raise Problem(f"The shared file is corrupt: {e or type(e).__name__}.") from e
    shared["config"] = check(config)
    _check_size(shared, shared["config"]["population_size"])
    return shared


def _check_size(shared, population_size):
    """Refuse sizes that would use up the memory or take forever."""
    config, individuals = shared["config"], shared["individuals"]
    fixed = config["num_inputs"] + config["num_outputs"] + 1
    largest, work = fixed, 0
    for i in individuals:
        nodes = fixed + len(i["genome"]["hidden_nodes"])
        connections = len(i["genome"]["connections"])
        largest = max(largest, nodes + connections)
        work += nodes * (connections + 1)
    # Generation 0 holds a copy of some network for every member of the population.
    if largest * max(len(individuals), population_size) > _MOST_GENES or work > _MOST_WORK:
        raise Problem("The shared networks or the population are too large.")


def _shared_candidates(shared):
    config = shared["config"]
    try:
        return [_candidate(None, config, i["genome"],
                           {"project": "", "lineage": shared["lineage"],
                            "generation": shared["generation"], "individual": i["id"],
                            "fitness": i["fitness"], "species": i["species"]})
                for i in shared["individuals"]]
    except (TypeError, ValueError) as e:
        raise Problem(f"The shared file is corrupt: {e}.") from e
