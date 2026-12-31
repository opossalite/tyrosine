# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests of the generation table and the species view, on real lineages."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from support import SERVER, Client, score_randomly, spawned_server, xor
from tyrosine_manager.app import Window
from tyrosine_manager.lineage_page import IndividualTable
from tyrosine_manager.links import INDIVIDUAL, LINKS, parent_ids
from tyrosine_manager.network import Network, layout, to_dot

app = QApplication.instance() or QApplication([])
ID, FITNESS, SPECIES, PARENTS, BORN, POSITION = range(6)


class LineagePageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.root)
        server = spawned_server(SERVER, cls.root)
        cls.socket = server.__enter__()
        cls.client = Client(cls.socket)
        cls.addClassCleanup(server.__exit__, None, None, None)
        cls.addClassCleanup(cls.client.close)
        cls.remote = cls.client.project("p")
        lineage = cls.remote.create_lineage("000001", 2, 1, population_size=60, seed=1)
        xor(lineage, 20)
        score_randomly(lineage, 3, 1, lambda r: r.choice([-0.0, 0.0, 1.0]))
        lineage.close()
        cls.remote.create_lineage("000002", 2, 1).close()

    def setUp(self):
        self.window = Window(self.root)
        self.window.show()
        self.window.open_lineage(0)
        self.page = self.window.page
        self.assertIs(self.window.content.currentWidget(), self.page)

    def ids(self):
        return [i["id"] for i in self.page.individuals.rows]

    def test_sorted_like_ranked(self):
        history = self.remote.inspect_lineage("000001")
        for number in range(self.page.spin.maximum() + 1):
            self.page.spin.setValue(number)
            generation = history.generation(number)
            # The server's order: highest first, 0.0 above -0.0, then by position.
            self.assertEqual(self.ids()[0], generation.summary["best_id"])
            fitness = [i["fitness"] for i in self.page.individuals.rows]
            self.assertEqual(fitness, sorted(fitness, reverse=True))
        for column in range(6):
            for order in Qt.SortOrder:
                self.page.table.sortByColumn(column, order)
                self.assertEqual(len(set(self.ids())), 60)

    def test_every_parent_link_lands_on_the_parent(self):
        for number in range(self.page.spin.maximum() + 1):
            self.page.show_generation(number)
            for row, individual in enumerate(self.page.individuals.rows):
                links = self.page.individuals.index(row, PARENTS).data(LINKS)
                self.assertEqual([t[1] for _, t in links], parent_ids(individual))
                for _, (_, parent, generation) in links:
                    alive = self.page.project.generation("000001", generation)["individuals"]
                    self.assertIn(parent, [i["id"] for i in alive])
        self.page.show_generation(12)
        start = self.ids()[0]
        self.page.select(start)
        links = self.page.individuals.index(0, PARENTS).data(LINKS)
        self.page.follow(links[0][1])
        self.assertEqual(self.page.current, links[0][1][1])
        self.assertEqual(self.page.spin.value(), links[0][1][2])
        self.page.back.click()
        self.assertEqual((self.page.spin.value(), self.page.current), (12, start))
        self.assertFalse(self.page.back.isEnabled())

    def test_clicking_a_link(self):
        self.page.show_generation(12)
        row = next(r for r, i in enumerate(self.page.individuals.rows) if len(parent_ids(i)) == 2)
        self.page.table.scrollTo(self.page.individuals.index(row, 0))
        rect = self.page.table.visualRect(self.page.individuals.index(row, PARENTS))
        second = parent_ids(self.page.individuals.rows[row])[1]
        first_width = self.page.table.fontMetrics().horizontalAdvance(
            f"{parent_ids(self.page.individuals.rows[row])[0]}, ")
        QTest.mouseClick(self.page.table.viewport(), Qt.MouseButton.LeftButton,
                         pos=QPoint(rect.left() + first_width + 8, rect.center().y()))
        self.assertEqual(self.page.current, second)

    def test_species(self):
        self.page.show_generation(15)
        generation = self.page.generation
        groups = self.page._groups()
        self.assertEqual(groups[0].data(0, Qt.ItemDataRole.UserRole),
                         str(generation["summary"]["best_species"]))
        shown = {}
        for group in groups:
            rows = [group.child(k) for k in range(group.childCount())]
            shown[int(group.data(0, Qt.ItemDataRole.UserRole))] = {
                int(r.data(0, INDIVIDUAL)) for r in rows}
            fitness = [float(r.text(FITNESS)) for r in rows]
            self.assertEqual(fitness, sorted(fitness, reverse=True))
        individuals = generation["individuals"]
        self.assertEqual(shown, {s["id"]: {individuals[m]["id"] for m in s["members"]}
                                 for s in generation["species"]})
        wanted = individuals[0]["species"]
        self.page.follow(("species", wanted))
        self.assertIs(self.page.tabs.currentWidget(), self.page.species)
        self.assertIn(f"Species {wanted} ", self.page.species.currentItem().text(0))

    def test_elites_are_marked(self):
        self.page.show_generation(15)
        before = {i["id"] for i in self.page.project.generation("000001", 14)["individuals"]}
        marked = {i["id"] for r, i in enumerate(self.page.individuals.rows)
                  if "★" in self.page.individuals.index(r, BORN).data()}
        self.assertEqual(marked, {i for i in self.ids() if i in before})
        self.assertTrue(marked)

    def test_search(self):
        self.page.show_generation(20)
        for wanted in (5, self.ids()[3]):
            self.page.search.setText(str(wanted))
            self.page.search.returnPressed.emit()
            self.assertEqual(self.page.current, wanted)
        self.page.find(10**9)
        self.assertIn("no individual", self.window.statusBar().currentMessage())

    def test_position_column_and_empty_lineage(self):
        self.window.show_position(False)
        self.assertTrue(self.page.table.isColumnHidden(IndividualTable.POSITION))
        self.page.closed.emit()
        self.assertIs(self.window.content.currentWidget(), self.window.list_page)
        self.window.open_lineage(1)
        self.assertIs(self.window.content.currentWidget(), self.window.list_page)
        self.assertIn("no evaluated", self.window.statusBar().currentMessage())

    def test_individual(self):
        self.page.show_generation(18)
        for wanted in self.ids()[::7]:
            self.page.select(wanted)
            self.page.tabs.setCurrentWidget(self.page.individual)
            view = self.page.individual
            self.assertEqual(view.individual["id"], wanted)
            genome = self.page.project.genome("000001", 18, view.individual["position"])
            drawn = view.drawing.connections
            self.assertEqual(set(drawn), {c["innovation"] for c in genome["connections"]})
            for c in genome["connections"]:
                dashed = drawn[c["innovation"]].pen().style() == Qt.PenStyle.DashLine
                self.assertEqual(dashed, not c["enabled"])
            self.assertEqual(view.genes.rowCount(), len(genome["connections"]))
            places = layout(genome)
            self.assertEqual(len(set(places.values())), len(genome["nodes"]))
            for c in genome["connections"]:
                self.assertLess(places[c["source"]][0], places[c["target"]][0])

    def test_dot(self):
        def connection(innovation, source, target, weight, enabled=True):
            return {"innovation": innovation, "source": source, "target": target,
                    "weight": weight, "enabled": enabled}

        genome = {"nodes": [{"id": i, "kind": k} for i, k in
                            enumerate(("Bias", "Input", "Input", "Output", "Hidden"))],
                  "connections": [connection(0, 1, 4, 1.0), connection(1, 2, 3, -0.5),
                                  connection(2, 4, 3, 0.25), connection(3, 1, 3, 2.0, False)]}
        text = to_dot(genome)
        for line in ('n0 [label="bias", shape=box];', 'n3 [label="out 0", shape=doublecircle];',
                     'n4 [label="h4", shape=circle];', "{ rank=min; n1; n2; }", "{ rank=max; n3; }",
                     'n2 -> n3 [label="-0.500", color="#c04020", fontcolor="#c04020"];',
                     ('n1 -> n3 [label="2.000", color="#999999", fontcolor="#999999", '
                      "style=dashed];")):
            self.assertIn(f"  {line}\n", text)
        self.assertEqual(text.count("->"), 4)

        view = self.page.individual
        view.show_individual({"id": 5, "fitness": 1.0, "species": 0, "born": 0, "parents": "None"},
                             genome)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network.dot"
            with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                view._export()
            self.assertEqual(path.read_text(encoding="utf-8"), text)

    def test_family(self):
        self.page.show_generation(18)
        self.page.tabs.setCurrentWidget(self.page.individual)
        view = self.page.individual
        view.tabs.setCurrentIndex(1)
        history = self.remote.inspect_lineage("000001")
        theirs = history.ancestry(self.page.current)["ancestors"]
        self.assertEqual({i for i, _ in view.ancestors.rows}, set(theirs))
        self.assertEqual([i for i, _ in view.descendants.rows],
                         history.descendants(self.page.current))
        target = view.ancestors.index(3, 0).data(LINKS)[0][1]
        view.followed.emit(target)
        self.assertEqual((self.page.current, self.page.spin.value()), target[1:])
        self.assertEqual(view.individual["id"], target[1])
        self.assertEqual({i for i, _ in view.ancestors.rows},
                         set(history.ancestry(target[1])["ancestors"]))

    def test_playground_computes_the_network(self):
        # The current generation's networks, computed by the library.
        with Client(self.socket) as client:
            lineage = client.project("p").lineage("000001")
            inputs = [0.35, -2.5]
            for individual, expected in zip(lineage.current(), lineage.activate_all([inputs] * 60)):
                outputs = Network(individual.genome()).activate(inputs)
                self.assertAlmostEqual(outputs[0], expected[0], places=12)
        self.page.tabs.setCurrentWidget(self.page.individual)
        view = self.page.individual.playground
        for box, value in zip(view.boxes, inputs):
            box.setValue(value)
        genome = self.page.project.genome("000001", self.page.spin.value(),
                                          self.page.individual.individual["position"])
        self.assertEqual(view.results[0].text(), f"{Network(genome).activate(inputs)[0]:.6f}")

    def test_overview(self):
        self.page.tabs.setCurrentWidget(self.page.overview)
        overview = self.page.overview
        generations = [self.page.project.generation("000001", g)
                       for g in range(self.page.spin.maximum() + 1)]
        self.assertEqual([dict(overview.fitness.lines)[n] for n in ("Best", "Mean")],
                         [[g["summary"][k] for g in generations]
                          for k in ("best_fitness", "mean_fitness")])
        for g, generation in enumerate(generations):
            shown = {name: sizes[g] for name, sizes in overview.species.layers if sizes[g]}
            self.assertEqual(shown, {f"Species {s['id']}": len(s["members"])
                                     for s in generation["species"]})
        chart = overview.fitness
        QTest.mouseClick(chart, Qt.MouseButton.LeftButton, pos=QPoint(round(chart.x(9)), 60))
        self.assertEqual(self.page.spin.value(), 9)
        self.assertIs(self.page.tabs.currentWidget(), self.page.table)

    def test_refresh_stays_here(self):
        self.page.show_generation(7)
        self.window.refresh()
        self.assertIs(self.window.content.currentWidget(), self.page)
        self.assertEqual(self.page.spin.value(), 7)


if __name__ == "__main__":
    unittest.main()
