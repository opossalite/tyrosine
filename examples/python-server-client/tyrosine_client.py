# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A small client for tyrosine-server. Copy this file into your project.

Its only dependency is the `msgpack` package. It mirrors the Rust library:

    with Client() as c:
        project = c.project("xor")
        lineage = project.create_lineage(2, 1, population_size=150, seed=1)
        summary = lineage.evolve_with(inputs, score)
        history = project.inspect_lineage(lineage.id)   # read-only, never locks
        best = history.generation(0).best()
        best.genome()

It is also the reference for writing a client in another language; the protocol, in
short:

* A frame is a 4-byte big-endian length followed by that many bytes of MessagePack.
* Structs are maps with field names. An enum variant with data is a map with one entry,
  {"Request": {...}}; a variant without data is just its name, "Current".
* Map keys are strings, except in an ancestry's `ancestors`, keyed by individual ID.
* The client sends {"Hello": ...} first, then {"Request": {"id": n, "op": ...}}, one at a
  time. Each is answered by {"Response": {"id": n, "result": {"Ok": reply} | {"Err": error}}}.

The full list of operations is in docs/USER_GUIDE.md.
"""

import contextlib
import os
import socket
import struct
import subprocess
import tempfile
import time

import msgpack

PROTOCOL_VERSION = 5


def default_socket():
    """Where the server listens unless told otherwise (the same rule as the server)."""
    if os.name == "nt":
        return "tyrosine"  # the named pipe \\.\pipe\tyrosine
    directory = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    return os.path.join(directory, "tyrosine.sock")


class ServerError(Exception):
    """A request failed.

    `layer` is "Protocol" (the request was out of place, e.g. `no_open_lineage`) or
    "Application" (Tyrosine itself refused, e.g. `fitness_length`). `code` is stable:
    match on it, not on the message.
    """

    def __init__(self, error):
        super().__init__(f"{error['layer']}/{error['code']}: {error['message']}")
        self.layer = error["layer"]
        self.code = error["code"]


class Client:
    """One connection to the server. A connection has at most one open lineage."""

    def __init__(self, socket_name=None, client_name="python"):
        socket_name = socket_name or default_socket()
        if os.name == "nt":
            self._stream = open(rf"\\.\pipe\{socket_name}", "r+b", buffering=0)
        else:
            sock = socket.socket(socket.AF_UNIX)
            sock.connect(socket_name)
            self._stream = sock.makefile("rwb", buffering=0)
        self._next_id = 1
        self._open = None  # the Lineage object that is open in this session
        self._send({"Hello": {"protocol_version": PROTOCOL_VERSION, "client_name": client_name}})
        welcome = self._receive()
        if "Welcome" not in welcome:
            raise ServerError(welcome["Response"]["result"]["Err"])
        self.server_version = welcome["Welcome"]["server_version"]

    def close(self):
        """Close the connection. The open lineage is closed with it, and a temporary
        lineage is deleted."""
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def projects(self):
        """The names of all projects, sorted."""
        return self.call("ListProjects")["Projects"]

    def project(self, name):
        """The project called `name` (a named folder of lineages on the server). Sends
        nothing: the project is created with its first lineage."""
        return Project(self, name)

    def default_config(self):
        """A configuration with every setting at its default, for 1 input and 1 output."""
        return self.call("DefaultConfig")["Config"]

    def temporary_lineage(self, lineage_id, num_inputs, num_outputs, **settings):
        """Like `Project.create_lineage`, but the lineage is deleted when this connection
        closes."""
        config = {"num_inputs": num_inputs, "num_outputs": num_outputs, **settings}
        self.call({"CreateTemporaryLineage": {"lineage": lineage_id, "config": config}})
        return self._opened(Lineage(self, None, lineage_id))

    def call(self, op):
        """Send one operation and return its reply, or raise ServerError."""
        request_id = self._next_id
        self._next_id += 1
        self._send({"Request": {"id": request_id, "op": op}})
        response = self._receive()["Response"]
        if "Err" in response["result"]:
            raise ServerError(response["result"]["Err"])
        assert response["id"] == request_id
        return response["result"]["Ok"]

    def _opened(self, lineage):
        self._open = lineage
        return lineage

    def _send(self, message):
        payload = msgpack.packb(message, use_bin_type=True)
        self._stream.write(struct.pack(">I", len(payload)) + payload)

    def _receive(self):
        (length,) = struct.unpack(">I", self._read_exactly(4))
        # strict_map_key=False: an ancestry's `ancestors` map has integer keys (IDs).
        return msgpack.unpackb(self._read_exactly(length), raw=False, strict_map_key=False)

    def _read_exactly(self, count):
        data = b""
        while len(data) < count:
            chunk = self._stream.read(count - len(data))
            if not chunk:
                raise ConnectionError("the server closed the connection")
            data += chunk
        return data


class Project:
    """A named project on the server."""

    def __init__(self, client, name):
        self._client = client
        self.name = name

    def lineages(self):
        """A summary of every lineage: id, config, num_evaluated, forked_from,
        best_fitness, best_species, created_at, founders. Raises `project_not_found` if
        there is no such project yet."""
        return self._client.call({"ListLineages": {"project": self.name}})["Lineages"]

    def lineage_exists(self, lineage_id):
        """Whether the project has a lineage with this ID. False if there is no project."""
        op = {"LineageExists": {"project": self.name, "lineage": lineage_id}}
        return self._client.call(op)["Exists"]

    def create_lineage(self, lineage_id, num_inputs, num_outputs, **settings):
        """Create a lineage and open it. You choose its ID: 1 to 64 letters, digits, `-` or
        `_`. Fails with `lineage_exists` if there is one with this ID already.
        `settings` are any others by name, such as `population_size=300, seed=7`. Anything
        missing keeps its default (see `Client.default_config`)."""
        config = {"num_inputs": num_inputs, "num_outputs": num_outputs, **settings}
        self._client.call({"CreateLineage": {"project": self.name, "lineage": lineage_id,
                                             "config": config}})
        return self._client._opened(Lineage(self._client, self.name, lineage_id))

    def delete_lineage(self, lineage_id):
        """Delete a lineage for good. Fails with `lineage_busy` if it is open anywhere."""
        self._client.call({"DeleteLineage": {"project": self.name, "lineage": lineage_id}})

    def lineage(self, lineage_id):
        """Open a saved lineage to continue it. Fails with `lineage_busy` if another
        session has it open."""
        self._client.call({"OpenLineage": {"project": self.name, "lineage": lineage_id}})
        return self._client._opened(Lineage(self._client, self.name, lineage_id))

    def inspect_lineage(self, lineage_id):
        """A saved lineage, to read and fork. Sends nothing, and never locks."""
        return LineageHistory(self._client, self.name, lineage_id)


class _Reading:
    """The read methods shared by Lineage and LineageHistory."""

    def _ref(self):
        raise NotImplementedError

    def info(self):
        """id, config, num_evaluated, forked_from, best_fitness, best_species."""
        return self._client.call({"Info": {"lineage": self._ref()}})["Lineage"]

    def num_evaluated(self):
        """How many generations have been evaluated; also the current generation's
        number."""
        return self.info()["num_evaluated"]

    def generation(self, number):
        """An evaluated generation."""
        op = {"Generation": {"lineage": self._ref(), "generation": number}}
        return Generation(self, self._client.call(op)["Generation"])

    def latest(self):
        """The newest evaluated generation, or None if there is none yet."""
        count = self.num_evaluated()
        return self.generation(count - 1) if count else None

    def ancestry(self, individual_id, generations_back=None):
        """The ancestors of an individual: a dict with `individual`, `parents`,
        `first_generation`, `last_generation` and `ancestors` (id → parents and the
        generations it lived in). `generations_back` limits how far back it goes."""
        op = {"Ancestry": {"lineage": self._ref(), "individual": individual_id,
                           "generations_back": generations_back}}
        return self._client.call(op)["Ancestry"]

    def descendants(self, individual_id):
        """The IDs of an individual's descendants, in order of first appearance."""
        op = {"Descendants": {"lineage": self._ref(), "individual": individual_id}}
        return self._client.call(op)["Descendants"]

    def fork_from(self, lineage_id, generation, **changes):
        """A new lineage, called `lineage_id`, whose first generations are copies of 0..=`generation` of this
        one; it continues from `generation + 1`. The session now has the fork open.

        To change settings from there on, name them: `fork_from("b", 10, add_node_rate=0.1,
        species_stagnation_limit=None)`. `None` turns one off. Inputs and outputs can only be
        added, and `seed` and `initial_connectivity` can't change."""
        op = {"ForkLineage": {"source": self._ref(), "generation": generation,
                              "lineage": lineage_id, "changes": changes}}
        self._client.call(op)
        return self._client._opened(Lineage(self._client, self._project(), lineage_id))

    def _genome(self, generation, position):
        op = {"Genome": {"lineage": self._ref(), "generation": generation, "position": position}}
        return self._client.call(op)["Genome"]


class Lineage(_Reading):
    """The lineage open in this session. Opening another one closes it."""

    def __init__(self, client, project, lineage_id):
        self._client = client
        self.project = project  # None for a temporary lineage
        self.id = lineage_id
        self._size = None

    def _ref(self):
        if self._client._open is not self:
            raise RuntimeError(f"lineage {self.id} is no longer open in this session")
        return "Open"

    def _project(self):
        return self.project

    def current(self):
        """The current generation, not evaluated yet."""
        self._ref()
        return Generation(self, self._client.call("Current")["Generation"])

    def activate(self, position, row):
        """Activate the network at `position` of the current generation. Returns its
        list of outputs."""
        self._ref()
        op = {"Activate": {"position": position, "inputs": [float(x) for x in row]}}
        return _rows(self._client.call(op))[0]

    def activate_all(self, rows):
        """Activate every network of the current generation: `rows[i]` is the input of
        the network at position i. Returns one list of outputs per network."""
        self._ref()
        flat = [float(x) for row in rows for x in row]
        return _rows(self._client.call({"ActivateAll": {"inputs": flat}}))

    def evolve(self, fitness):
        """Save the fitness of the current generation (one value per individual, higher
        is better) and breed the next. Returns the summary of the generation that was
        scored: generation, best_fitness, mean_fitness, num_species, best_species,
        best_id, best_position."""
        self._ref()
        op = {"Evolve": {"fitness": [float(f) for f in fitness]}}
        return self._client.call(op)["Summary"]

    def evolve_with(self, inputs, score):
        """One generation the easy way, when every network is tried on the same inputs
        (a dataset, test cases).

        Every network is activated on each row of `inputs`. Then `score(outputs)` is
        called once per network, where `outputs[k]` is that network's output list for
        `inputs[k]`, and returns its fitness (higher is better). Returns the summary from
        `evolve`, plus `best_outputs`: the best network's outputs for `inputs`.

        It takes one server call per input row, not one per network, so it stays fast.
        """
        size = self._population()
        per_row = [self.activate_all([row] * size) for row in inputs]
        fitness = [float(score([outputs[i] for outputs in per_row])) for i in range(size)]
        summary = self.evolve(fitness)
        summary["best_outputs"] = [outputs[summary["best_position"]] for outputs in per_row]
        return summary

    def close(self):
        """Close the lineage. It stays saved (unless temporary) and can be opened again."""
        if self._client._open is self:
            self._client.call("CloseLineage")
            self._client._open = None

    def _population(self):
        if self._size is None:
            self._size = self.info()["config"]["population_size"]
        return self._size


class LineageHistory(_Reading):
    """A saved lineage, read without opening it."""

    def __init__(self, client, project, lineage_id):
        self._client = client
        self.project = project
        self.id = lineage_id

    def _ref(self):
        return {"Saved": {"project": self.project, "lineage": self.id}}

    def _project(self):
        return self.project


class Generation:
    """One generation: `number`, `summary` (None for the current generation),
    `individuals` and `species` (lists of dicts). `g[i]` is the Individual at position i.
    Networks stay on the server."""

    def __init__(self, lineage, info):
        self._lineage = lineage
        self.number = info["number"]
        self.summary = info["summary"]
        self.individuals = info["individuals"]
        self.species = info["species"]

    def __len__(self):
        return len(self.individuals)

    def __getitem__(self, position):
        return Individual(self, self.individuals[position])

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def best(self):
        """The individual with the highest fitness (None for the current generation)."""
        return self[self.summary["best_position"]] if self.summary else None

    def ranked(self):
        """Every individual, highest fitness first; on a tie, the lower position first, so
        `ranked()[0]` is `best()`. None for the current generation."""
        if self.summary is None:
            return None
        # sorted() is stable, so equal fitness keeps position order.
        return sorted(self, key=lambda i: -i.fitness)

    def champions(self, count):
        """The first `count` individuals of `ranked()`: all of them if `count` is at least
        the population size. None for the current generation."""
        ranked = self.ranked()
        return None if ranked is None else ranked[:count]


class Individual:
    """An individual: `id`, `position`, `parents`, `species`, `fitness`."""

    def __init__(self, generation, view):
        self._generation = generation
        self.id = view["id"]
        self.position = view["position"]
        self.parents = view["parents"]  # "None", {"One": id} or {"Two": [a, b]}
        self.species = view["species"]
        self.fitness = view["fitness"]

    def genome(self):
        """Its genome (nodes and connections), fetched from the server."""
        g = self._generation
        return g._lineage._genome(g.number, self.position)


def _rows(reply):
    outputs = reply["Outputs"]
    rows, values = outputs["rows"], outputs["values"]
    width = len(values) // rows if rows else 0
    return [values[i * width:(i + 1) * width] for i in range(rows)]


@contextlib.contextmanager
def spawned_server(binary="tyrosine-server", root=None):
    """Start a private server for the duration of a `with` block, and yield its socket
    name. Without `root`, lineages are kept in a temporary directory that is deleted
    afterwards. Handy for scripts and tests; for real work, run the server yourself."""
    with tempfile.TemporaryDirectory() as scratch:
        name = (f"tyrosine-{os.getpid()}" if os.name == "nt"
                else os.path.join(scratch, "tyrosine.sock"))
        root = root or os.path.join(scratch, "data")
        server = subprocess.Popen([binary, "--root", root, "--socket", name])
        try:
            for _ in range(200):
                if server.poll() is not None:
                    raise RuntimeError(f"{binary} exited early with status {server.returncode}")
                try:
                    Client(name, client_name="probe").close()
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError(f"could not connect to {binary}")
            yield name
        finally:
            server.terminate()
            server.wait()
