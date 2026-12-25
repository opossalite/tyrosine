# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.


"""Everything that changes files goes through tyrosine-server, so that the library's rules
and locks apply.

The manager starts a server of its own when it first needs one, and stops it at the end.
It does not get in the way of a server you run yourself: what protects a lineage is a lock
on its files, not which server is asked.

A server only knows the projects in one folder. So this one gets a temporary folder with a
link to every project it is asked about, wherever that is.
"""

import os
import shutil
import tempfile
from pathlib import Path

try:
    from tyrosine_client import Client, ServerError, spawned_server
except ImportError as e:
    raise ImportError("The Tyrosine client for Python is missing. Install the folder "
                      "examples/python-server-client of the Tyrosine repository.") from e

_NAME = "tyrosine-server" + (".exe" if os.name == "nt" else "")


class Problem(Exception):
    """Something could not be done. The text is for the user."""


def find_program():
    """The path of tyrosine-server, or None: TYROSINE_SERVER, then what is installed."""
    return (os.environ.get("TYROSINE_SERVER") or shutil.which(_NAME)
            or shutil.which(_NAME, path=Path.home() / ".cargo" / "bin"))


def _link(link, folder):
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(folder), str(link))  # unlike a link, needs no rights
    else:
        link.symlink_to(folder, target_is_directory=True)


class Server:
    def __init__(self, program=None):
        self._program = program
        self._root = None
        self._spawned = None
        self._client = None
        self._links = {}  # project folder: its name on the server

    def default_config(self):
        return self._call("DefaultConfig")["Config"]

    def suggest_config(self, picks):
        return self._call({"SuggestConfig": {"picks": self._picks(picks)}})["Config"]

    def shared_config(self, data):
        return self._call({"SharedConfig": {"data": data}})["Config"]

    def create(self, project, config, picks=(), data=None):
        """Create a lineage and return its ID: from `picks`, from the shared file `data`, or
        random. It is closed again at once, so that another program can open it."""
        op = {"project": self._link(project), "config": config}
        if data is not None:
            op = {"Import": {**op, "data": data}}
        elif picks:
            op = {"CreateLineageFrom": {**op, "picks": self._picks(picks)}}
        else:
            op = {"CreateLineage": op}
        return self._closed(self._call(op))

    def fork(self, project, lineage_id, generation):
        """Fork a lineage after a generation, and return the ID of the fork."""
        return self._closed(self._call({"ForkLineage": {
            "source": self._saved(project, lineage_id), "generation": generation}}))

    def delete(self, project, lineage_id):
        self._call({"DeleteLineage": {"project": self._link(project), "lineage": lineage_id}})

    def set_label(self, project, lineage_id, name, notes):
        self._call({"SetLabel": {"project": self._link(project), "lineage": lineage_id,
                                 "name": name, "notes": notes}})

    def share(self, project, lineage_id, generation, individual=None):
        """The contents of a shared file."""
        return self._call({"Share": {"lineage": self._saved(project, lineage_id),
                                     "generation": generation, "individual": individual}})["Shared"]

    def preview(self, data):
        """What is in a shared file: `(summary, [(founder, genome)])`. The library checks
        the file, by making a lineage from it in a project that is thrown away."""
        self._call({"Import": {"project": "preview", "data": data, "config": None}})
        try:
            summary = self._call({"Info": {"lineage": "Open"}})["Lineage"]
            positions = {i["id"]: i["position"]
                         for i in self._call("Current")["Generation"]["individuals"]}
            found = []
            for k, founder in enumerate(summary["founders"]):
                genome = self._call({"Genome": {"lineage": "Open", "generation": 0,
                                                "position": positions[k]}})["Genome"]
                found.append((founder, genome))
            return summary, found
        finally:
            self._call("CloseLineage")
            self._call({"DeleteLineage": {"project": "preview", "lineage": summary["id"]}})

    def close(self):
        """Stop the server and delete the temporary folder. Never the projects."""
        if self._client:
            self._client.close()
            self._client = None
        if self._spawned:
            self._spawned.__exit__(None, None, None)
            self._spawned = None
        if self._root:
            for link in (self._root / "projects").iterdir():
                if link.name in self._links.values():
                    link.rmdir() if os.name == "nt" else link.unlink()
            self._links.clear()
            shutil.rmtree(self._root, ignore_errors=True)
            self._root = None

    def _closed(self, reply):
        self._call("CloseLineage")
        return reply["LineageId"]

    def _saved(self, project, lineage_id):
        return {"Saved": {"project": self._link(project), "lineage": lineage_id}}

    def _picks(self, picks):
        return [{"project": self._link(p.project), "lineage": p.lineage,
                 "generation": p.generation, "individual": p.individual} for p in picks]

    def _link(self, project):
        self._connect()
        folder = project.path.resolve()
        if folder not in self._links:
            name = f"p{len(self._links)}"
            try:
                _link(self._root / "projects" / name, folder)
            except OSError as e:
                raise Problem(f"Can't use {folder}: {e}") from e
            self._links[folder] = name
        return self._links[folder]

    def _connect(self):
        if self._client:
            return
        program = self._program or find_program()
        if not program:
            raise Problem(f"{_NAME} was not found. It is needed for everything that changes "
                          "files. Install it (see the README), or set TYROSINE_SERVER to its "
                          "path.")
        self.close()
        self._root = Path(tempfile.mkdtemp(prefix="tyrosine-manager-"))
        (self._root / "projects").mkdir()
        try:
            self._spawned = spawned_server(str(program), str(self._root))
            self._client = Client(self._spawned.__enter__(), client_name="tyrosine-manager")
            self._client.call("DefaultConfig")
        except ServerError as e:
            self.close()
            raise Problem(f"{program} is too old for this manager: {e}") from e
        except (OSError, RuntimeError) as e:
            self._spawned = self._spawned if self._client else None
            self.close()
            raise Problem(f"Can't start {program}: {e}") from e

    def _call(self, op):
        self._connect()
        try:
            return self._client.call(op)
        except ServerError as e:
            if e.code == "lineage_busy":
                raise Problem("The lineage is open in a program that evolves it. Close it there "
                              "first.") from e
            text = str(e).split(": ", 1)[-1]
            raise Problem(text[:1].upper() + text[1:] + ".") from e
        except (OSError, EOFError) as e:
            self.close()  # the next call starts a new one
            raise Problem(f"The connection to {_NAME} was lost. Try again.") from e
