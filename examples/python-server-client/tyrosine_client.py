# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A small client for tyrosine-server. Copy this file into your project.

Its only dependency is the `msgpack` package. It is also the reference for writing a
client in another language; the protocol, in short:

* A frame is a 4-byte big-endian length followed by that many bytes of MessagePack.
* Structs are maps with field names. An enum variant with data is a map with one entry,
  {"Request": {...}}; a variant without data is just its name, "Info".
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

PROTOCOL_VERSION = 1


def default_socket():
    """Where the server listens unless told otherwise (the same rule as the server)."""
    if os.name == "nt":
        return "tyrosine"  # the named pipe \\.\pipe\tyrosine
    directory = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    return os.path.join(directory, "tyrosine.sock")


class ServerError(Exception):
    """A request failed.

    `layer` is "Protocol" (the request was out of place, e.g. `no_open_run`) or
    "Application" (Tyrosine itself refused, e.g. `fitness_length`). `code` is stable:
    match on it, not on the message. For `persistence` errors, `committed` says whether
    the operation took effect anyway (True: do not resubmit; False: safe to retry); it is
    None for every other error.
    """

    def __init__(self, error):
        super().__init__(f"{error['layer']}/{error['code']}: {error['message']}")
        self.layer = error["layer"]
        self.code = error["code"]
        self.committed = error.get("committed")


class Client:
    """One connection to the server. A connection has at most one open run at a time."""

    def __init__(self, socket_name=None, client_name="python"):
        socket_name = socket_name or default_socket()
        if os.name == "nt":
            self._stream = open(rf"\\.\pipe\{socket_name}", "r+b", buffering=0)
        else:
            sock = socket.socket(socket.AF_UNIX)
            sock.connect(socket_name)
            self._stream = sock.makefile("rwb", buffering=0)
        self._next_id = 1
        self._send({"Hello": {"protocol_version": PROTOCOL_VERSION, "client_name": client_name}})
        welcome = self._receive()
        if "Welcome" not in welcome:
            raise ServerError(welcome["Response"]["result"]["Err"])
        self.server_version = welcome["Welcome"]["server_version"]

    def close(self):
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- Projects ---------------------------------------------------------------------

    def create_project(self, name):
        """Create an empty project (a named folder of runs on the server). Rarely
        needed: `create_run` creates its project. Raises ServerError with code
        `project_exists` if there already is one."""
        self.call({"CreateProject": {"name": name}})

    def list_projects(self):
        """The names of all projects, sorted."""
        return self.call("ListProjects")["Projects"]

    # --- Runs -------------------------------------------------------------------------

    def create_run(self, project, num_inputs, num_outputs, population_size=150, seed=0,
                   neat=None):
        """Create a run in `project` and open it; returns its ID ("000001", ...). Keep
        the ID: it is how the run is resumed. Every evaluated generation is saved. `neat`
        holds NEAT settings by name (anything missing keeps its default)."""
        config = _config(num_inputs, num_outputs, population_size, seed, neat)
        return self.call({"CreateRun": {"project": project, "config": config}})["RunId"]

    def create_run_in_memory(self, num_inputs, num_outputs, population_size=150, seed=0,
                             neat=None):
        """Create a run that is never saved and ends with this connection."""
        config = _config(num_inputs, num_outputs, population_size, seed, neat)
        return self.call({"CreateRunInMemory": {"config": config}})["RunId"]

    def open_run(self, project, run_id):
        """Open a saved run to continue it."""
        self.call({"OpenRun": {"project": project, "id": run_id}})

    def fork_run(self, project, run_id, generation):
        """Start a new run from a saved generation of another; returns the new ID."""
        op = {"ForkRun": {"project": project, "run": run_id, "generation": generation}}
        return self.call(op)["RunId"]

    def close_run(self):
        """Close the open run (it stays saved and can be opened again)."""
        self.call("CloseRun")

    # --- The evolution loop -----------------------------------------------------------

    def evolve_with(self, inputs, score):
        """Run one generation the easy way, when every network is tried on the same
        inputs (a dataset, test cases).

        Every network is activated on each row of `inputs`. Then `score(outputs)` is
        called once per network, where `outputs[k]` is that network's output list for
        `inputs[k]`, and returns its fitness (higher is better). The fitness values are
        sent with `evolve`. Returns a dict about the generation that was scored:
        `generation`, `best_fitness`, `mean_fitness`, `num_species`, and for the best
        network `best_outputs` (its outputs for `inputs`) and `best_genome`.

        It takes one server call per input row, not one per network, so it stays fast.
        """
        info = self.info()
        size = info["config"]["population_size"]
        per_row = [self.activate_all([row] * size) for row in inputs]
        fitness = [float(score([outputs[i] for outputs in per_row])) for i in range(size)]
        best = max(range(size), key=lambda i: fitness[i])  # the first one, if several tie
        total = 0.0
        for f in fitness:  # in order, like the server, so the mean matches the saved one
            total += f
        report = {
            "generation": info["generation"],
            "best_fitness": fitness[best],
            "mean_fitness": total / size,
            "num_species": info["num_species"],
            "best_outputs": [outputs[best] for outputs in per_row],
            "best_genome": self.genome(best),
        }
        self.evolve(fitness)
        return report

    def activate_all(self, rows):
        """Activate every network: `rows[i]` is the input of the network at position i.
        Returns one list of outputs per network."""
        flat = [float(x) for row in rows for x in row]
        return self._rows(self.call({"ActivateAll": {"inputs": flat}}))

    def activate(self, position, row):
        """Activate one network, the one at `position`. Returns its list of outputs."""
        op = {"Activate": {"position": position, "inputs": [float(x) for x in row]}}
        return self._rows(self.call(op))[0]

    def evolve(self, fitness):
        """Save the fitness of the current generation (one value per individual, higher
        is better) and breed the next generation."""
        self.call({"Evolve": {"fitness": [float(f) for f in fitness]}})

    def finish(self, fitness):
        """Save the fitness of the current generation without breeding, and close the run.
        Use it instead of `evolve` for the last generation. The run can be opened and
        continued later."""
        self.call({"Finish": {"fitness": [float(f) for f in fitness]}})

    # --- Looking at the open run ------------------------------------------------------

    def info(self):
        return self.call("Info")["Info"]

    def individuals(self):
        return self.call("Individuals")["Individuals"]

    def genome(self, position):
        return self.call({"Genome": {"position": position}})["Genome"]

    def species(self):
        return self.call("Species")["Species"]

    # --- Saved runs (no open run needed) ----------------------------------------------

    def list_runs(self, project):
        """Summaries of the runs in a project."""
        return self.call({"ListRuns": {"project": project}})["Runs"]

    def list_generations(self, project, run_id):
        """The saved generation numbers of a run."""
        return self.call({"ListGenerations": {"project": project, "run": run_id}})["Generations"]

    def generation(self, project, run_id, generation):
        """Everything saved about one generation: summary, individuals, genomes, species."""
        op = {"Generation": {"project": project, "run": run_id, "generation": generation}}
        return self.call(op)["Generation"]

    def lineage(self, project, run_id, individual_id):
        """The ancestors and descendants of an individual."""
        op = {"Lineage": {"project": project, "run": run_id, "individual": individual_id}}
        return self.call(op)["Lineage"]

    # --- The wire -----------------------------------------------------------------------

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

    @staticmethod
    def _rows(reply):
        outputs = reply["Outputs"]
        rows, values = outputs["rows"], outputs["values"]
        width = len(values) // rows if rows else 0
        return [values[i * width:(i + 1) * width] for i in range(rows)]

    def _send(self, message):
        payload = msgpack.packb(message, use_bin_type=True)
        self._stream.write(struct.pack(">I", len(payload)) + payload)

    def _receive(self):
        (length,) = struct.unpack(">I", self._read_exactly(4))
        return msgpack.unpackb(self._read_exactly(length), raw=False)

    def _read_exactly(self, count):
        data = b""
        while len(data) < count:
            chunk = self._stream.read(count - len(data))
            if not chunk:
                raise ConnectionError("the server closed the connection")
            data += chunk
        return data


def _config(num_inputs, num_outputs, population_size, seed, neat):
    return {
        "num_inputs": num_inputs,
        "num_outputs": num_outputs,
        "population_size": population_size,
        "seed": seed,
        "neat": neat or {},
    }


@contextlib.contextmanager
def spawned_server(binary="tyrosine-server", root=None):
    """Start a private server for the duration of a `with` block, and yield its socket
    name. Without `root`, runs are kept in a temporary directory that is deleted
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
