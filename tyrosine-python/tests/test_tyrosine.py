# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import pickle
import threading
import unittest
from multiprocessing import get_context
from typing import get_type_hints

import numpy as np

import tyrosine
from tyrosine import Changes, Config, Project, Settings, TyrosineError

CASES = [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)]


def xor(network):
    error = sum(abs(network.activate(inputs)[0] - target) for inputs, target in CASES)
    return max(0.0, 4.0 - error) ** 2


class Test(unittest.TestCase):
    def setUp(self):
        self.project = Project.temporary()

    def lineage(self, generations=0, lineage_id="walker", **settings):
        settings = {"population_size": 30, "seed": 7} | settings
        lineage = self.project.create_lineage(lineage_id, 2, 1, **settings)
        for _ in range(generations):
            lineage.evolve_with(xor)
        return lineage

    def assert_code(self, code, call, *args, **kwargs):
        with self.assertRaises(TyrosineError) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)

    def test_results_are_those_of_the_rust_library(self):
        # `examples/rust-library` prints the same: solved in generation 22 by individual 3244.
        lineage = self.project.create_lineage("xor", 2, 1, seed=1)
        for _ in range(100):
            summary = lineage.evolve_with(xor)
            if all((summary.best.activate(i)[0] > 0.5) == (t > 0.5) for i, t in CASES):
                break
        self.assertEqual(summary.generation, 22)
        self.assertEqual(summary.best_id, 3244)

    def test_settings(self):
        defaults = tyrosine.default_config()
        self.assertEqual(set(get_type_hints(Config)), set(defaults))
        self.assertEqual(set(get_type_hints(Changes)), set(defaults))
        self.assertEqual(set(defaults) - set(get_type_hints(Settings)),
                         {"num_inputs", "num_outputs"})

        changes = {"target_species": 5, "weight_limit": None,
                   "initial_connectivity": {"Partial": 0.5}}
        lineage = self.lineage(**changes)
        shape = {"num_inputs": 2, "num_outputs": 1, "population_size": 30, "seed": 7}
        self.assertEqual(lineage.config, defaults | shape | changes)
        # The settings of a lineage make another one.
        same = self.project.create_lineage("same", **lineage.config)
        self.assertEqual(same.config, lineage.config)

        create = self.project.create_lineage
        self.assertIn("`sede`", self.assert_code("invalid_config", create, "new", 2, 1, sede=1))
        self.assertIn("seed", self.assert_code("invalid_config", create, "new", 2, 1, seed=None))
        self.assertIn("add_node_rate",
                      self.assert_code("invalid_config", create, "new", 2, 1,
                                       add_node_rate="high"))
        self.assert_code("invalid_config", create, "new", 2, 0)

    def test_generations(self):
        self.assertIsNone(self.lineage(lineage_id="new").latest())
        lineage = self.lineage(5)
        self.assertEqual(lineage.latest().number, 4)
        self.assertEqual(self.project.inspect_lineage("walker").latest().number, 4)
        current = lineage.current()
        self.assertEqual((current.number, len(current)), (5, 30))
        self.assertIsNone(current.summary)
        self.assertIsNone(current.best())
        self.assertIsNone(current.ranked())
        self.assertIsNone(current.champions(3))
        self.assertIsNone(current.individuals[0].fitness)
        self.assertIsNone(current.species[0].offspring)

        generation = lineage.generation(4)
        best = generation.best()
        self.assertEqual(best.id, generation.summary.best_id)
        self.assertEqual(best.fitness, max(i.fitness for i in generation.individuals))
        self.assertEqual(best.network, generation.summary.best)
        self.assertEqual(xor(best.network), best.fitness)
        ranked = generation.ranked()
        self.assertEqual([i.id for i in generation.champions(3)], [i.id for i in ranked[:3]])
        self.assertEqual(ranked[0].id, best.id)
        self.assertEqual(sum(s.offspring for s in generation.species), 30)

        self.assertEqual(list(generation), [i.network for i in generation.individuals])
        self.assertEqual(generation[-1], generation[29])
        with self.assertRaises(IndexError):
            generation[30]
        kinds = [node.kind for node in best.genome().nodes]
        self.assertEqual(kinds[:4], ["Bias", "Input", "Input", "Output"])
        self.assertTrue(any(c.enabled for c in best.genome().connections))
        self.assert_code("generation_not_found", lineage.generation, 5)

    def test_family(self):
        lineage = self.lineage(6)
        best = lineage.generation(5).best()
        ancestry = lineage.ancestry(best.id)
        self.assertEqual(ancestry.parents, best.parents)
        for parent in best.parents:
            self.assertIn(parent, ancestry.ancestors)
            self.assertIn(best.id, lineage.descendants(parent))
        self.assertIn(ancestry.in_generation(0)[0], ancestry.ancestors)
        near = lineage.ancestry(best.id, generations_back=1)
        self.assertLess(len(near.ancestors), len(ancestry.ancestors))
        self.assert_code("individual_not_found", lineage.ancestry, 10**9)

    def test_forks(self):
        lineage = self.lineage(6)
        same = lineage.fork_from("same", 2)
        for _ in range(3):
            same.evolve_with(xor)
        self.assertEqual(list(same.generation(5)), list(lineage.generation(5)))
        self.assertEqual((same.forked_from.lineage, same.forked_from.generation), (lineage.id, 2))
        self.assertIsNone(lineage.forked_from)

        other = lineage.fork_from("other", 2, population_size=40, num_inputs=3,
                                  weight_limit=None)
        self.assertEqual(len(other.current()), 40)
        self.assertEqual(other.current()[0].num_inputs, 3)
        self.assertEqual(other.config_at(1), lineage.config)
        self.assertEqual(other.config_at(2), other.config)
        self.assertEqual(other.summary().earlier_configs[0].before, 2)
        self.assert_code("invalid_config", lineage.fork_from, "new", 2, seed=8)
        self.assert_code("lineage_exists", lineage.fork_from, "same", 2)

    def test_ids(self):
        self.assertFalse(self.project.lineage_exists("walker"))
        self.assert_code("lineage_not_found", self.project.lineage, "walker")
        with self.lineage(2) as lineage:
            self.assertEqual(lineage.id, "walker")
        self.assertTrue(self.project.lineage_exists("walker"))
        self.assert_code("lineage_exists", self.project.create_lineage, "walker", 2, 1)
        self.assertEqual(self.project.lineage("walker").num_evaluated(), 2)
        self.assert_code("invalid_lineage_id", self.project.create_lineage, "a/b", 2, 1)

    def test_opening_and_closing(self):
        with self.lineage(2) as lineage:
            self.assert_code("lineage_busy", self.project.lineage, lineage.id)
            self.assert_code("lineage_busy", self.project.delete_lineage, lineage.id)
            history = self.project.inspect_lineage(lineage.id)
            self.assertEqual(history.num_evaluated(), 2)
            lineage.evolve_with(xor)
            self.assertEqual(history.num_evaluated(), 3)
        for use in (lineage.current, lineage.num_evaluated, lambda: lineage.evolve([0.0] * 30)):
            with self.assertRaises(ValueError):
                use()
        lineage.close()  # again does nothing

        with self.project.lineage(lineage.id) as again:
            self.assertEqual(again.current().number, 3)
        [summary] = self.project.lineages()
        self.assertEqual((summary.id, summary.num_evaluated), (lineage.id, 3))
        self.project.delete_lineage(lineage.id)
        self.assertEqual(self.project.lineages(), [])
        self.assert_code("lineage_not_found", self.project.lineage, lineage.id)

    def test_projects(self):
        path = self.project.path
        self.lineage(1).close()
        self.assertEqual(len(Project.open(path).lineages()), 1)
        self.assertEqual(len(Project.open(str(path)).lineages()), 1)
        self.assert_code("invalid_project_name", Project.named, "a/b")
        self.project = None
        self.assertFalse(path.exists())

    def test_wrong_input_changes_nothing(self):
        lineage = self.lineage(1)
        self.assert_code("fitness_length", lineage.evolve, [1.0])
        self.assert_code("non_finite_fitness", lineage.evolve, [float("nan")] * 30)
        self.assert_code("input_length", lineage.current()[0].activate, [1.0])
        self.assert_code("batch_length", lineage.activate_all, [[1.0, 0.0]])
        with self.assertRaises(ZeroDivisionError):
            lineage.evolve_with(lambda network: 1 / 0)
        self.assertEqual(lineage.current().number, 1)

        def evolves(network):
            lineage.evolve([0.0] * 30)
            return 0.0
        with self.assertRaises(RuntimeError):
            lineage.evolve_with(evolves)

    def test_numpy_and_batches(self):
        lineage = self.lineage()
        rows = np.random.default_rng(1).random((30, 2))
        outputs = lineage.activate_all(rows)
        self.assertEqual(outputs, [n.activate(r) for n, r in zip(lineage.current(), rows)])
        summary = lineage.evolve(np.array(outputs)[:, 0])
        self.assertEqual(summary.best_fitness, max(o[0] for o in outputs))

    def test_other_processes_and_threads(self):
        lineage = self.lineage()
        expected = [xor(network) for network in lineage.current()]
        with get_context("spawn").Pool(2) as pool:
            self.assertEqual(pool.map(xor, lineage.current()), expected)
        network = lineage.current()[0]
        self.assertEqual(pickle.loads(pickle.dumps(network)), network)

        others = [self.lineage(lineage_id=f"other-{n}") for n in range(4)]

        def evolve(lineage):
            for _ in range(5):
                lineage.evolve_with(xor)
        threads = [threading.Thread(target=evolve, args=(o,)) for o in others]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for other in others:
            self.assertEqual(other.current()[0], others[0].current()[0])


if __name__ == "__main__":
    unittest.main()
