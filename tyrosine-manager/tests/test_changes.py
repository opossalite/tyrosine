# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Checks that Tyrosine accepts what the manager writes, and refuses what it refuses."""

import copy
import itertools
import shutil
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import msgpack

from support import SERVER, Client, ServerError, score_randomly, spawned_server
from tyrosine_manager import changes, files
from tyrosine_manager.basket import Pick
from tyrosine_manager.changes import Problem
from tyrosine_manager.network import Network

GROWING = {"add_node_rate": 0.4, "add_connection_rate": 0.4}


class ChangesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.root)
        server = spawned_server(SERVER, str(cls.root))
        cls.client = Client(server.__enter__())
        cls.addClassCleanup(server.__exit__, None, None, None)
        cls.addClassCleanup(cls.client.close)
        for name, inputs, outputs in (("small", 3, 2), ("large", 5, 1)):
            for seed in (1, 2):
                lineage = cls.client.project(name).create_lineage(
                    f"00000{seed}", inputs, outputs, population_size=40, seed=seed, **GROWING)
                score_randomly(lineage, 20, seed, lambda r: r.random())
                lineage.close()
        cls.small, cls.large = (cls.project(n) for n in ("small", "large"))

    @classmethod
    def project(cls, name):
        return files.Project(cls.root / "projects" / name)

    def new_project(self):
        """An empty one, for this test only."""
        project = self.project(self.id().rsplit(".", 1)[-1])
        (project.path / "lineages").mkdir(parents=True)
        self.addCleanup(shutil.rmtree, project.path)
        return project

    def pick(self, project, lineage_id="000001", generation=19, position=0):
        individual = project.generation(lineage_id, generation)["individuals"][position]
        config = project.lineage(lineage_id)["config"]
        return Pick(project, lineage_id, generation, individual["id"], individual["fitness"],
                    config["num_inputs"], config["num_outputs"])

    def genome(self, pick):
        individuals = pick.project.generation(pick.lineage, pick.generation)["individuals"]
        position = next(i["position"] for i in individuals if i["id"] == pick.individual)
        return pick.project.genome(pick.lineage, pick.generation, position)

    def start(self, project, lineage_id):
        """Generation 0 as Tyrosine makes it: `[(individual, genome)]` in order of ID."""
        with closing(self.client.project(project.name).lineage(lineage_id)) as lineage:
            return sorted(((i, i.genome()) for i in lineage.current()), key=lambda i: i[0].id)

    # --- Settings ---

    def test_default_settings(self):
        theirs = self.client.default_config()
        self.assertEqual(repr(changes.default_config()), repr(theirs))  # the types too
        self.assertEqual(changes.check(theirs), theirs)

    def test_settings_are_checked_like_in_tyrosine(self):
        ids = itertools.count()

        def accepted_by_both(change):
            config = changes.default_config()
            config["population_size"] = 5
            change(config)
            try:
                lineage = f"config-{next(ids)}"
                reply = self.client.call({"CreateTemporaryLineage": {"lineage": lineage,
                                                                    "config": config}})
                self.client.call("CloseLineage")
                theirs = bool(reply)
            except ServerError as e:
                self.assertEqual(e.code, "invalid_config")
                theirs = False
            try:
                changes.check(config)
                ours = True
            except Problem:
                ours = False
            self.assertEqual(ours, theirs, config)
            return ours

        accepted = refused = 0
        top = ("num_inputs", "num_outputs", "population_size", "seed")  # below
        for name in changes.default_config():
            if name in top:
                continue
            if name == "initial_connectivity":
                values = ["None", {"Partial": 0.0}, {"Partial": 1.0}, {"Partial": 1.1}]
            elif name == "target_species":
                values = [None, 0, 1, 2**32 - 1]
            elif name == "trim_history":
                values = [True, False]
            elif name == "weight_limit":
                values = [None, -0.1, 0.0, 1e-9, 1.1, float("nan"), float("inf")]
            elif name in changes.CAN_BE_OFF:
                values = [None, 0, 1, 1000]
            else:
                values = [-0.1, 0.0, 1e-9, 1.0, 1.1, float("nan"), float("inf")]
            for value in values:
                with self.subTest(name=name, value=value):
                    good = accepted_by_both(lambda c, n=name, v=value: c.update({n: v}))
                    accepted += good
                    refused += not good
        for name, value, good in (("num_inputs", 0, True), ("num_outputs", 0, False),
                                  ("population_size", 0, False), ("seed", 2**64 - 1, True),
                                  ("num_inputs", 2**31, False)):
            self.assertEqual(accepted_by_both(lambda c, n=name, v=value: c.update({n: v})), good)
        self.assertFalse(accepted_by_both(lambda c: c.update(add_nodes=0.1)))
        for wrong in (1, None, "true"):
            with self.assertRaisesRegex(Problem, "trim_history must be true or false"):
                changes.check({**changes.default_config(), "trim_history": wrong})
        self.assertTrue(accepted_by_both(lambda c: c.pop("add_node_rate")))
        for name in ("num_inputs", "num_outputs"):
            with self.assertRaisesRegex(Problem, name):
                changes.check({k: v for k, v in changes.default_config().items() if k != name})
        self.assertGreater(min(accepted, refused), 40)

    # --- Starting from picks ---

    def test_founders_from_unrelated_lineages(self):
        project = self.new_project()
        picks = [self.pick(self.small), self.pick(self.large), self.pick(self.small, "000002"),
                 self.pick(self.small)]  # picking one twice is fine
        config = changes.suggest_config(picks)
        self.assertEqual([config[k] for k in ("num_inputs", "num_outputs", "population_size")],
                         [5, 2, 152])
        self.assertTrue(1.0 <= config["species_compatibility_threshold"] <= 3.0)
        lineage_id = "one"
        changes.create(project, lineage_id, config, picks)
        start = self.start(project, lineage_id)
        inputs = [0.4, -0.9, 0.2, 1.5, -0.3]
        for individual, _ in start:
            self.assertEqual(individual.species, individual.id % 4)
        for pick, (_, genome) in zip(picks, start):
            # What it gave before; its missing inputs and outputs are added at the end.
            before = Network(self.genome(pick)).activate(inputs[:pick.num_inputs])
            now = Network(genome).activate(inputs)
            for a, b in zip(now, before + [0.0] * (2 - len(before)), strict=True):
                self.assertAlmostEqual(a, b, delta=1e-12)
        self.assertEqual([f["project"] for f in project.lineage(lineage_id)["founders"]],
                         ["small", "large", "small", "small"])
        # The same again gives the same lineage, and it evolves.
        again = "two"
        changes.create(project, again, config, picks)
        self.assertEqual([g for _, g in self.start(project, again)], [g for _, g in start])
        score_randomly(self.client.project(project.name).lineage(again), 10, 1,
                       lambda r: r.random())
        self.assertEqual(self.client.project(project.name).lineages()[1]["num_evaluated"], 10)

    def test_genes_from_one_lineage_still_line_up(self):
        project = self.new_project()
        picks = [self.pick(self.small, position=p) for p in (0, 39)]
        old = [self.genome(p) for p in picks]
        lineage_id = "walker"
        changes.create(project, lineage_id, changes.suggest_config(picks), picks)
        new = [genome for _, genome in self.start(project, lineage_id)[:2]]

        def shared(genomes):
            a, b = ({c["innovation"] for c in g["connections"]} for g in genomes)
            return len(a & b)
        self.assertEqual(shared(new), shared(old))
        self.assertGreater(shared(old), 6)
        for a, b in zip(old, new):  # exactly the same: the order of the genes is kept
            self.assertEqual(Network(a).activate([0.123, -4.5, 0.77]),
                             Network(b).activate([0.123, -4.5, 0.77]))

    def test_impossible_picks_leave_nothing_behind(self):
        project = self.new_project()
        picks = [self.pick(self.small), self.pick(self.large)]
        config = changes.suggest_config(picks)
        for change, wrong in (({"num_inputs": 4}, picks), ({"num_outputs": 1}, picks),
                              ({"population_size": 1}, picks),
                              ({}, [picks[0]._replace(individual=10**6)]),
                              ({}, [picks[0]._replace(generation=20)]),
                              ({}, [picks[0]._replace(lineage="000009")])):
            with self.assertRaises(Problem):
                changes.create(project, "walker", {**config, **change}, wrong)
        self.assertEqual(list((project.path / "lineages").iterdir()), [])

    # --- Shared files ---

    def test_a_shared_generation(self):
        project = self.new_project()
        data = changes.share(self.small, "000001", 9)
        config = changes.shared_config(data)
        self.assertEqual(config, self.small.lineage("000001")["config"])
        lineage_id = "walker"
        changes.create(project, lineage_id, config, data=data)
        source = self.small.generation("000001", 9)
        start = self.start(project, lineage_id)
        groups = [s["members"] for s in source["species"]]
        for individual, genome in start:
            self.assertEqual(individual.id, individual.position)
            self.assertIn(individual.id, groups[individual.species])
            self.assertEqual(
                Network(genome).activate([0.1, -4.5, 0.7]),
                Network(self.small.genome("000001", 9, individual.id)).activate([0.1, -4.5, 0.7]))
        with self.assertRaisesRegex(Problem, "can't start from"):
            changes.create(project, "small", {**config, "population_size": 39}, data=data)

    def test_damaged_shared_files(self):
        project = self.new_project()
        data = changes.share(self.small, "000001", 9, self.pick(self.small, generation=9).individual)
        refused = 0
        for position in range(len(data)):
            damaged = bytearray(data)
            damaged[position] ^= (1, 0x80, 0xFF)[position % 3]
            try:
                changes.preview(bytes(damaged))
                config = changes.shared_config(bytes(damaged))
                lineage_id = f"damaged-{position}"
                changes.create(project, lineage_id, config, data=bytes(damaged))
            except Problem:
                refused += 1
            else:
                self.start(project, lineage_id)  # Tyrosine accepts what we accept
        self.assertGreater(refused, len(data) // 4)

        def refuse(message, change):
            envelope = msgpack.unpackb(data)
            change(envelope, envelope["body"])
            with self.assertRaisesRegex(Problem, message):
                changes.preview(msgpack.packb(envelope))
        connections = lambda b: b["individuals"][0]["genome"]["connections"]
        refuse("newer", lambda e, b: e.update(format_version=3))
        refuse("older", lambda e, b: e.update(format_version=1))
        refuse("another kind", lambda e, b: e.update(kind="tyrosine.lineage"))
        refuse("too large", lambda e, b: b["config"].update(population_size=2**40))
        refuse("too large", lambda e, b: b["config"].update(num_inputs=2**30))
        refuse("no individuals", lambda e, b: b.update(individuals=[]))
        refuse("finite", lambda e, b: b["individuals"][0].update(fitness=float("nan")))
        refuse("gaps", lambda e, b: b["individuals"][0].update(species=1))
        refuse("not a number", lambda e, b: connections(b)[0].__setitem__(3, float("inf")))
        refuse("circle", lambda e, b: b["individuals"][0].update(genome={
            "hidden_nodes": [6, 7],
            "connections": [[0, 6, 7, 1.0, True], [1, 7, 6, 1.0, True]]}))

    # --- Files and locks ---

    def test_forks(self):
        lineage_id = "ours"
        changes.fork(self.small, "000001", lineage_id, 11)
        self.addCleanup(changes.delete, self.small, lineage_id)
        theirs = self.client.project("small").inspect_lineage("000001").fork_from("theirs", 11)
        self.addCleanup(changes.delete, self.small, theirs.id)
        self.assertEqual([i.genome() for i in theirs.current()],
                         [g for _, g in sorted(self.start(self.small, lineage_id),
                                               key=lambda i: i[0].position)])
        ours, theirs = (self.small.lineage(i) for i in (lineage_id, theirs.id))
        self.assertLess(theirs["created_at"] - ours["created_at"], 60)
        for summary in (ours, theirs):
            del summary["id"], summary["created_at"]
        self.assertEqual(ours, theirs)
        with self.assertRaises(Problem):
            changes.fork(self.small, "000001", "late", 20)

    def from_picks(self, project, lineage_id, generation):
        first = project.generation(lineage_id, generation)["individuals"][0]
        picks = [Pick(project, lineage_id, generation, first["id"], first["fitness"], 2, 1)]
        changes.create(project, "picked", changes.suggest_config(picks), picks)
        return "picked"

    def test_forks_with_other_settings(self):
        project = self.new_project()
        client = self.client.project(project.name)
        source = client.create_lineage("source", 2, 1, population_size=40, seed=3).id
        score_randomly(client.lineage(source), 8, 1, lambda r: r.random())
        # Fork a fork: at a later generation, where the settings changed, and before that.
        steps = [(source, 4, {"species_stagnation_limit": 2, "target_species": 4}),
                 (None, 6, {"species_compatibility_threshold": 0.5}),
                 (None, 6, {"species_compatibility_threshold": 3.0, "weight_limit": None}),
                 (None, 4, {}), (None, 2, {"add_node_rate": 0.5}),
                 (None, 3, {"population_size": 60}),
                 (None, 5, {"num_inputs": 4, "num_outputs": 2, "add_connection_rate": 0.9}),
                 (None, 5, {"num_inputs": 5, "population_size": 30})]
        previous = source
        for step, (origin, generation, changed) in enumerate(steps):
            origin = origin or previous
            theirs = client.inspect_lineage(origin).fork_from(f"theirs-{step}", generation,
                                                              **changed)
            config = files.config_at(project.lineage_file(origin), generation)
            ours = f"ours-{step}"
            changes.fork(project, origin, ours, generation, {**config, **changed})
            a, b = (project.lineage_file(i) for i in (ours, theirs.id))
            for file in (a, b):
                del file["lineage_id"], file["created_at"]
            self.assertEqual(a, b)
            self.assertEqual([i.genome() for i in theirs.current()],
                             [i.genome() for i in client.lineage(ours).current()])
            score_randomly(client.lineage(theirs.id), 4, 2, lambda r: r.random())
            # The species of every generation are shown as the library has them.
            history = client.inspect_lineage(theirs.id)
            for number in range(project.num_evaluated(theirs.id)):
                theirs_then = history.generation(number)
                self.assertEqual(project.generation(theirs.id, number)["species"],
                                 theirs_then.species)
                self.assertEqual(project.genome(theirs.id, number, 7), theirs_then[7].genome())
            previous = theirs.id
        # The networks of generation 5 have the inputs and outputs from before the last fork,
        # also when they are picked or shared.
        shared = changes.share(project, previous, 5)
        self.assertEqual(changes.shared_config(shared)["num_inputs"], 2)
        changes.create(project, "shared", changes.shared_config(shared), data=shared)
        for made in ("shared", self.from_picks(project, previous, 5)):
            self.assertEqual(client.lineage(made).info()["config"]["num_inputs"], 2)
        count = len(project.lineage_ids())
        for refused in ({"seed": 4}, {"num_inputs": 1}, {"population_size": 0},
                        {"survival_rate": 0.0}):
            with self.assertRaises(Problem):
                changes.fork(project, source, "refused", 4,
                             {**project.lineage_file(source)["config"], **refused})
        self.assertEqual(len(project.lineage_ids()), count)

    # --- Trimming ---

    def body(self, project, lineage_id, number):
        path = project.generation_path(lineage_id, number)
        return msgpack.unpackb(path.read_bytes())[3]

    def genomes(self, client, lineage_id, numbers):
        history = client.inspect_lineage(lineage_id)
        return [[i.genome() for i in history.generation(n)][::9] for n in numbers]

    def test_trimming_an_existing_lineage(self):
        project = self.new_project()
        client = self.client.project(project.name)
        settings = {"population_size": 40, "seed": 5, "target_species": 6, **GROWING}
        for name, trim in (("walker", False), ("theirs", True)):
            score_randomly(client.create_lineage(name, 3, 1, trim_history=trim, **settings),
                           115, 1, lambda r: r.random())
        numbers = [0, 11, 57, 99, 101, 104, 114]
        before = self.genomes(client, "walker", numbers)
        shown = [project.generation("walker", n) for n in range(115)]
        size = lambda: sum(p.stat().st_size for p in project.generation_path("walker", 0)
                           .parent.iterdir())
        full = size()
        with closing(client.lineage("walker")), self.assertRaisesRegex(Problem, "open in a"):
            changes.trim(project, "walker")
        # Stopped halfway, it works, and is not said to be trimmed.
        self.assertFalse(changes.trim(project, "walker", lambda done, total: done < 30))
        self.assertFalse(project.lineage("walker")["config"]["trim_history"])
        self.assertEqual(self.genomes(client, "walker", numbers), before)
        steps = []
        self.assertTrue(changes.trim(project, "walker", lambda *step: steps.append(step) or True))
        self.assertEqual((steps[0], steps[-1]), ((0, 85), (84, 85)))
        self.assertLess(size() * 3, full)
        self.assertEqual(project.lineage("walker")["config"], project.lineage("theirs")["config"])
        # Exactly what Tyrosine writes, and nothing changed for a reader.
        for number in range(115):
            self.assertEqual(self.body(project, "walker", number),
                             self.body(project, "theirs", number), number)
            self.assertEqual(project.generation("walker", number), shown[number])
        self.assertEqual(self.genomes(client, "walker", numbers), before)
        # Tyrosine continues it, and trims it further.
        for name in ("walker", "theirs"):
            score_randomly(client.lineage(name), 3, 2, lambda r: r.random())
        self.client.call("CloseLineage")
        self.assertTrue(project.is_trimmed("walker", 107))
        self.assertEqual(self.body(project, "walker", 117), self.body(project, "theirs", 117))
        for missing in ("nobody", "../x"):
            with self.assertRaisesRegex(Problem, "There is no lineage"):
                changes.trim(project, missing)

    def test_which_generations_are_kept(self):  # the same as in lineage.rs
        self.assertEqual([n for n in range(23_456) if changes.is_kept(n, 23_455)],
                         [*range(10), *range(10, 100, 10), *range(100, 1000, 100),
                          *range(1000, 23_001, 1000), *range(23_446, 23_456)])

    def test_forks_and_trimming(self):
        project = self.new_project()
        client = self.client.project(project.name)
        source = client.create_lineage("source", 2, 1, population_size=30, seed=3).id
        score_randomly(client.lineage(source), 45, 1, lambda r: r.random())
        self.client.call("CloseLineage")
        changes.trim(project, source)
        config = project.lineage(source)["config"]
        full = {**config, "trim_history": False}
        for k, (generation, changed) in enumerate((
                (44, None), (25, None), (25, full), (31, {**config, "num_inputs": 4}))):
            ours, theirs = f"ours-{k}", f"theirs-{k}"
            changes.fork(project, source, ours, generation, changed)
            wanted = {} if changed is None else {n: v for n, v in changed.items()
                                                 if v != config[n]}
            lineage = client.inspect_lineage(source).fork_from(theirs, generation, **wanted)
            expected = [i.genome() for i in lineage.current()]
            self.assertEqual([i.genome() for i in client.lineage(ours).current()], expected)
            a, b = (project.lineage_file(i) for i in (ours, theirs))
            for file in (a, b):
                del file["lineage_id"], file["created_at"]
            self.assertEqual(a, b)
            for number in range(generation):
                self.assertEqual(self.body(project, ours, number),
                                 self.body(project, theirs, number))
            score_randomly(client.lineage(ours), 2, 1, lambda r: r.random())
        # Networks that are not there can't be picked or shared.
        with self.assertRaisesRegex(Problem, "was trimmed"):
            changes.share(project, source, 25)
        with self.assertRaisesRegex(Problem, "was trimmed"):
            self.from_picks(project, source, 25)

    def test_a_fork_keeps_its_founders(self):
        project = self.new_project()
        picks = [self.pick(self.small), self.pick(self.large)]
        source, fork = "source", "fork"
        changes.create(project, source, changes.suggest_config(picks), picks)
        score_randomly(self.client.project(project.name).lineage(source), 2, 1,
                       lambda r: r.random())
        changes.fork(project, source, fork, 0)
        self.assertEqual(project.lineage(fork)["founders"], project.lineage(source)["founders"])
        self.client.project(project.name).lineage(fork).close()

    def test_locks(self):
        project = self.new_project()
        lineage_id = "walker"
        changes.create(project, lineage_id, changes.default_config())
        remote = self.client.project(project.name)
        folder = project.path / "lineages" / lineage_id
        # A program has it open.
        with closing(remote.lineage(lineage_id)), \
                self.assertRaisesRegex(Problem, "open in a program"):
            changes.delete(project, lineage_id)
        # The manager is busy with it.
        with changes._lock(folder), self.assertRaises(ServerError) as raised:
            remote.lineage(lineage_id)
        self.assertEqual(raised.exception.code, "lineage_busy")
        changes.delete(project, lineage_id)
        self.assertFalse(folder.exists())
        for missing in (lineage_id, "../x", ""):
            with self.assertRaisesRegex(Problem, "There is no lineage"):
                changes.delete(project, missing)
        # A damaged one can be deleted.
        changes.create(project, lineage_id, changes.default_config())
        (folder / "lineage.msgpack").write_bytes(b"garbage")
        changes.delete(project, lineage_id)
        self.assertFalse(folder.exists())

    def test_ids(self):
        project = self.new_project()
        lineages = project.path / "lineages"
        create = lambda name: changes.create(project, name, changes.default_config())
        for bad in ("", "a/b", "..", "a b", "x" * 65):
            with self.assertRaisesRegex(Problem, "Choose an ID"):
                create(bad)
        self.assertFalse(lineages.exists() and list(lineages.iterdir()))
        create("walker")
        before = (lineages / "walker" / "lineage.msgpack").read_bytes()
        with self.assertRaisesRegex(Problem, "already a lineage walker"):
            create("walker")
        self.assertEqual((lineages / "walker" / "lineage.msgpack").read_bytes(), before)
        with self.assertRaises(ServerError) as raised:
            self.client.project(project.name).create_lineage("walker", 1, 1)
        self.assertEqual(raised.exception.code, "lineage_exists")
        # What a crash left: a folder with generations, but no lineage.
        (lineages / "left" / "generations").mkdir(parents=True)
        (lineages / "left" / "generations" / "generation-000000.msgpack").write_bytes(b"old")
        with changes._lock(lineages / "left"), \
                self.assertRaisesRegex(Problem, "open in a program"):
            create("left")
        self.assertTrue((lineages / "left" / "generations").exists())  # not ours to delete
        create("left")
        self.assertEqual(project.num_evaluated("left"), 0)

    def test_a_crash_leaves_no_lineage(self):
        project = self.new_project()
        source = "source"
        changes.create(project, source, changes.default_config())
        score_randomly(self.client.project(project.name).lineage(source), 3, 1,
                       lambda r: r.random())
        self.client.call("CloseLineage")
        before = sorted(project.path.rglob("*"))
        real = changes.os.replace
        for writes in range(4):  # three generations, then lineage.msgpack
            with mock.patch.object(changes.os, "replace",
                                   side_effect=[mock.DEFAULT] * writes
                                   + [OSError(28, "No space left on device")],
                                   wraps=real), \
                    self.assertRaisesRegex(Problem, "No space left"):
                changes.fork(project, source, "fork", 2)
            self.assertEqual(sorted(project.path.rglob("*")), before)
        changes.fork(project, source, "fork", 2)
        self.assertEqual(project.lineage_ids(), ["fork", "source"])

    def test_checking_does_not_change_the_settings(self):
        config = changes.default_config()
        before = copy.deepcopy(config)
        changes.check(config)
        self.assertEqual(config, before)


if __name__ == "__main__":
    unittest.main()
