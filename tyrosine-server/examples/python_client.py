#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Evolve a network that computes XOR, using tyrosine-server from Python.

This is a complete client in about 100 lines, and the reference for writing one in another
language. The only dependency is the `msgpack` package (`pip install msgpack`).

Usage:
    python3 python_client.py --server target/release/tyrosine-server
        Starts the server itself (with a temporary root), runs XOR, and stops it.
    python3 python_client.py --socket /path/to/tyrosine.sock
        Uses a server that is already running.

The exit status is 0 if XOR was solved, 1 if not.

The protocol, in short:
  * A frame is a 4-byte big-endian length followed by that many bytes of MessagePack.
  * Structs are maps with field names. An enum variant with data is a map with one entry,
    {"Request": {...}}; a variant without data is just its name, "Info".
  * The client sends {"Hello": ...}, then {"Request": {"id": n, "op": ...}} one at a time.
    Each is answered by {"Response": {"id": n, "result": {"Ok": reply} | {"Err": error}}}.
"""

import argparse
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time

import msgpack

PROTOCOL_VERSION = 1
CASES = [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)]
POPULATION = 150


class ServerError(Exception):
    """A request failed. `code` is stable ("fitness_length", "run_busy", ...).

    For `persistence` errors, `committed` says whether the operation took effect anyway
    (True: do not resubmit; False: safe to retry). It is None for every other error.
    """

    def __init__(self, error):
        super().__init__(f"{error['layer']}/{error['code']}: {error['message']}")
        self.code = error["code"]
        self.committed = error.get("committed")


class Client:
    def __init__(self, stream):
        self.stream = stream  # a file-like object opened for reading and writing, unbuffered
        self.next_id = 1
        self._send({"Hello": {"protocol_version": PROTOCOL_VERSION, "client_name": "python"}})
        welcome = self._receive()
        if "Welcome" not in welcome:
            raise ServerError(welcome["Response"]["result"]["Err"])

    def call(self, op):
        """Send one operation and return its reply, or raise ServerError."""
        request_id = self.next_id
        self.next_id += 1
        self._send({"Request": {"id": request_id, "op": op}})
        response = self._receive()["Response"]
        assert response["id"] == request_id
        if "Err" in response["result"]:
            raise ServerError(response["result"]["Err"])
        return response["result"]["Ok"]

    def _send(self, message):
        payload = msgpack.packb(message, use_bin_type=True)
        self.stream.write(struct.pack(">I", len(payload)) + payload)

    def _receive(self):
        (length,) = struct.unpack(">I", self._read_exactly(4))
        return msgpack.unpackb(self._read_exactly(length), raw=False)

    def _read_exactly(self, count):
        data = b""
        while len(data) < count:
            chunk = self.stream.read(count - len(data))
            if not chunk:
                raise ConnectionError("the server closed the connection")
            data += chunk
        return data


def connect(socket_name):
    if os.name == "nt":  # a named pipe (untested here)
        return Client(open(rf"\\.\pipe\{socket_name}", "r+b", buffering=0))
    sock = socket.socket(socket.AF_UNIX)
    sock.connect(socket_name)
    return Client(sock.makefile("rwb", buffering=0))


def solve_xor(client, seed, max_generations):
    config = {
        "num_inputs": 2,
        "num_outputs": 1,
        "population_size": POPULATION,
        "seed": seed,
        "neat": {},  # empty: every setting takes its default
    }
    client.call({"CreateRun": {"config": config, "persistent": False}})

    for _ in range(max_generations):
        error = [0.0] * POPULATION  # total error of each individual over the four cases
        correct = [True] * POPULATION
        for inputs, target in CASES:
            # Every individual gets the same input: one row per individual, flattened.
            reply = client.call({"Activate": {"inputs": inputs * POPULATION}})
            outputs = reply["Outputs"]["values"]  # one output per individual
            for i, out in enumerate(outputs):
                error[i] += abs(out - target)
                correct[i] = correct[i] and ((out > 0.5) == (target > 0.5))

        generation = client.call("Info")["Info"]["generation"]
        if any(correct):
            return generation
        fitness = [(4.0 - e) ** 2 for e in error]
        client.call({"Evolve": {"fitness": fitness}})
    return None


def wait_for_socket(path, server):
    for _ in range(100):
        if server.poll() is not None:
            sys.exit("the server exited early")
        try:
            return connect(path)
        except OSError:
            time.sleep(0.05)
    sys.exit("could not connect to the server")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--socket", help="socket path of a running server")
    parser.add_argument("--server", help="path of the tyrosine-server binary to start")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--generations", type=int, default=300)
    args = parser.parse_args()

    server = None
    with tempfile.TemporaryDirectory() as scratch:
        try:
            if args.server:
                name = os.path.join(scratch, "tyrosine.sock")
                server = subprocess.Popen(
                    [args.server, "--root", os.path.join(scratch, "runs"), "--socket", name]
                )
                client = wait_for_socket(name, server)
            else:
                client = connect(args.socket)
            generation = solve_xor(client, args.seed, args.generations)
        finally:
            if server is not None:
                server.terminate()
                server.wait()

    if generation is None:
        print(f"XOR was not solved within {args.generations} generations")
        return 1
    print(f"XOR solved in generation {generation}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
