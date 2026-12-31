# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Checks the file reader against the library itself, through tyrosine-server.

Uses the server in TYROSINE_SERVER, or the one in target/release.
"""

import shutil
import tempfile
import unittest

import msgpack

from support import SERVER, Client, score_randomly, spawned_server, xor
from tyrosine_manager import changes, files
from tyrosine_manager.basket import Pick


class AgainstTheServer(unittest.TestCase):
    """Every lineage, generation and genome must equal what the server answers."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.root)
        server = spawned_server(SERVER, cls.root)
        name = server.__enter__()
        cls.addClassCleanup(server.__exit__, None, None, None)
        cls.client = Client(name)
        cls.addClassCleanup(cls.client.close)

        p = cls.client.project("main")
        xor(p.create_lineage("000001", 2, 1, seed=1), 30)
        # Uneven values, so any difference in the order of additions shows.
        score_randomly(p.create_lineage("000002", 3, 2, population_size=97, seed=2**64 - 1,
                                        target_species=8),
                       25, 1, lambda r: r.uniform(-1e3, 1e-3))
        # Few distinct values: many ties, and both zeros.
        score_randomly(p.create_lineage("000003", 2, 2, population_size=50, seed=3,
                                        species_compatibility_threshold=1.0),
                       25, 2, lambda r: r.choice([-0.0, 0.0, 0.1, 0.3]))
        # Stagnation of species, then of the population.
        stagnating = {"species_compatibility_threshold": 0.8, "species_stagnation_limit": 2}
        score_randomly(p.create_lineage("000004", 2, 1, population_size=80, seed=4, **stagnating),
                       25, 3, lambda r: r.random())
        score_randomly(p.create_lineage("000005", 2, 1, population_size=80, seed=5,
                                        species_compatibility_threshold=0.8, species_stagnation_limit=None,
                                        population_stagnation_limit=3),
                       25, 4, lambda r: r.random())
        score_randomly(p.create_lineage("000006", 1, 1, population_size=1, seed=6), 3, 5, lambda r: r.random())
        score_randomly(p.inspect_lineage("000002").fork_from("000007", 9), 3, 6, lambda r: r.random())
        p.create_lineage("000008", 4, 3, population_size=10).close()  # nothing evaluated yet
        # Trimmed while it evolves, also with a changing threshold.
        score_randomly(p.create_lineage("000010", 3, 2, population_size=40, seed=10,
                                        target_species=5, trim_history=True),
                       34, 8, lambda r: r.random())
        cls.remote = p
        cls.local = files.projects(cls.root)[0]
        picks = [Pick(cls.local, i, g, cls.local.generation(i, g)["summary"]["best_id"], 0.0, 0, 0)
                 for i, g in (("000001", 29), ("000002", 3))]
        founded = "000009"
        changes.create(cls.local, founded, changes.suggest_config(picks), picks)
        score_randomly(p.lineage(founded), 12, 7, lambda r: r.random())

    def ids(self):
        return self.local.lineage_ids()

    def test_projects_and_lineages(self):
        self.assertEqual([p.name for p in files.projects(self.root)], self.client.projects())
        self.assertEqual(len(self.ids()), 10)
        rows = self.local.lineages()

        def unnamed(summaries):  # the library knows no names
            return [{k: v for k, v in s.items() if k not in ("name", "notes")} for s in summaries]

        self.assertEqual(unnamed(s for _, s, _ in rows), self.remote.lineages())
        self.assertEqual([i for i, _, _ in rows], self.ids())
        self.assertEqual(unnamed(self.local.lineage(i) for i in self.ids()),
                         self.remote.lineages())

    def test_every_generation(self):
        stagnated = 0
        for lineage_id in self.ids():
            for number in range(self.local.num_evaluated(lineage_id)):
                with self.subTest(lineage=lineage_id, generation=number):
                    ours = self.local.generation(lineage_id, number)
                    theirs = self.client.call({"Generation": {
                        "lineage": {"Saved": {"project": "main", "lineage": lineage_id}},
                        "generation": number}})["Generation"]
                    # repr, unlike ==, tells -0.0 from 0.0.
                    self.assertEqual(ours, theirs)
                    self.assertEqual(repr(ours["summary"]), repr(theirs["summary"]))
                    stagnated += any(s["offspring"] == 0 for s in ours["species"])
        self.assertGreater(stagnated, 10, "the stagnation rules were hardly tested")

    def test_genomes(self):
        for lineage_id in self.ids():
            last = self.local.num_evaluated(lineage_id) - 1
            if last < 0:
                continue
            theirs = self.remote.inspect_lineage(lineage_id).generation(last)
            for individual in theirs:
                self.assertEqual(self.local.genome(lineage_id, last, individual.position),
                                 individual.genome())

    def test_trimmed_generations(self):
        trimmed = [n for n in range(34) if self.local.is_trimmed("000010", n)]
        self.assertEqual(trimmed, [*range(11, 20), *range(21, 24)])
        with self.assertRaisesRegex(files.Trimmed, "Generation 15 of 000010 was trimmed"):
            self.local.genome("000010", 15, 0)
        self.assertEqual(self.local.genome("000010", 20, 3),
                         self.remote.inspect_lineage("000010").generation(20)[3].genome())

    def test_births(self):
        elites = 0
        for lineage_id in self.ids():
            evaluated = self.local.num_evaluated(lineage_id)
            history = self.remote.inspect_lineage(lineage_id)
            births = files.History(self.local, lineage_id)
            first_seen = {}
            for number in range(evaluated):
                for individual in history.generation(number):
                    born = first_seen.setdefault(individual.id, number)
                    elites += born < number
                    self.assertEqual(births.born(individual.id, number), born)
            if evaluated:
                self.assertIsNone(births.born(max(first_seen) + 1, evaluated - 1))
        self.assertGreater(elites, 10)

    def test_families_and_digests(self):
        for lineage_id in self.ids():
            last = self.local.num_evaluated(lineage_id) - 1
            remote = self.remote.inspect_lineage(lineage_id)
            history = files.History(self.local, lineage_id)
            for number in range(last + 1):
                generation = self.local.generation(lineage_id, number)
                digest = history.digest(number)
                self.assertEqual({"generation": number, **digest["summary"]},
                                 generation["summary"])
                self.assertEqual(digest["species"],
                                 [(s["id"], len(s["members"])) for s in generation["species"]])
            for number in range(0, last + 1, 6):
                for position in {0, self.local.lineage(lineage_id)["config"]["population_size"] - 1}:
                    individual = self.local.generation(lineage_id, number)["individuals"][position]
                    theirs = remote.ancestry(individual["id"])["ancestors"]
                    self.assertEqual(
                        {i: {"parents": files.parents(life["parents"]),
                             "first_generation": life["first"], "last_generation": life["last"]}
                         for i, life in history.ancestry(individual["id"], last).items()}, theirs)
                    self.assertEqual(list(history.descendants(individual["id"], last)),
                                     remote.descendants(individual["id"]))


    def test_founder_shares(self):
        history = files.History(self.local, "000009")
        size = self.local.lineage("000009")["config"]["population_size"]
        shares = history.founder_shares(2, 11)
        self.assertEqual(len(shares), 12)
        self.assertEqual(shares[0], [size / 2, size / 2])
        for generation in shares:
            self.assertAlmostEqual(sum(generation), size)
        # By hand, from the ancestry the server gives.
        remote = self.remote.inspect_lineage("000009")

        def share(individual, ancestry):
            def of(i):
                parents = ancestry["ancestors"][i]["parents"] if i != individual \
                    else ancestry["parents"]
                if parents == "None":
                    return float(i % 2 == 0)
                ids = [parents["One"]] if "One" in parents else parents["Two"]
                return sum(map(of, ids)) / len(ids)
            return of(individual)

        first = sum(share(i.id, remote.ancestry(i.id)) for i in remote.generation(6))
        self.assertAlmostEqual(first, shares[6][0])
        # Later generations, one at a time, as in a live view.
        again = files.History(self.local, "000009")
        for last in range(12):
            grown = again.founder_shares(2, last)
        self.assertEqual(grown, shares)


class DamagedFiles(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        with spawned_server(SERVER, self.folder) as name, Client(name) as client:
            for seed in (1, 2):
                lineage = client.project("p").create_lineage(f"00000{seed}", 2, 1,
                                                             population_size=5, seed=seed)
                lineage.evolve([1.0, 2.0, 3.0, 4.0, 5.0])
        self.project = files.projects(self.folder)[0]
        self.lineage = self.project.path / "lineages" / "000001"
        self.generation = self.lineage / "generations" / "generation-000000.msgpack"

    def change(self, path, change):
        envelope = msgpack.unpackb(path.read_bytes())
        change(envelope)
        path.write_bytes(msgpack.packb(envelope))

    def refused(self, containing):
        with self.assertRaisesRegex(files.FileError, containing):
            self.project.generation("000001", 0)

    def test_newer_versions_are_refused(self):
        self.change(self.generation, lambda e: e.__setitem__(1, 3))
        self.refused("format version 3")
        self.change(self.lineage / "lineage.msgpack", lambda e: e.update(format_version=5))
        (first, summary, error), second = self.project.lineages()
        self.assertEqual((first, summary), ("000001", None))
        self.assertIn("format version 5", str(error))
        self.assertIsNotNone(second[1], "one bad lineage must not hide the others")

    def test_another_layout_is_refused(self):
        self.change(self.generation, lambda e: e[3][2][8][0].append(1))
        self.refused("fields")

    def test_other_damage(self):
        whole = self.generation.read_bytes()
        for damaged in (b"", b"garbage", whole[:-5], b"\x05", b"\x94\x01\x02\x03\x04"):
            self.generation.write_bytes(damaged)
            self.refused("")
            if damaged != whole[:-5]:  # the counter is before the missing part
                with self.assertRaises(files.FileError):
                    files.History(self.project, "000001").born(0, 0)
        shutil.copy(self.lineage / "lineage.msgpack", self.generation)
        self.refused("expected a tyrosine.generation")
        self.generation.unlink()
        self.refused("generation-000000")
        with self.assertRaises(files.FileError):
            self.project.lineage("../000001")

    def test_too_old(self):
        self.change(self.lineage / "lineage.msgpack", lambda e: e.update(format_version=3))
        with self.assertRaisesRegex(files.FileError, "too old"):
            self.project.lineage("000001")

    def test_leftovers_are_ignored(self):
        (self.project.path / "lineages" / "000003").mkdir()  # a crash while creating
        (self.project.path / "lineages" / ".deleted-000004").mkdir()
        (self.lineage / "generations" / ".generation-000001.msgpack.tmp-1-1").touch()
        self.assertEqual(self.project.lineage_ids(), ["000001", "000002"])
        self.assertEqual(self.project.num_evaluated("000001"), 1)
        self.assertEqual(len(self.project.lineages()), 2)


if __name__ == "__main__":
    unittest.main()
