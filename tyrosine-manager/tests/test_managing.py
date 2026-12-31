# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.


"""Tests of everything that changes files: creating, naming, forking, deleting, picking and
sharing. Also of the live view."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import msgpack
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from support import SERVER, Client, score_randomly, spawned_server, xor
from tyrosine_manager import changes, files
from tyrosine_manager.app import Window
from tyrosine_manager.config_form import ConfigForm, from_toml, to_toml

app = QApplication.instance() or QApplication([])


class ManagingTest(unittest.TestCase):
    """`client` is the user's own program, with a server of its own."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.folder)
        self.root = self.folder / "root"
        server = spawned_server(SERVER, str(self.root))
        self.client = Client(server.__enter__())
        self.addCleanup(server.__exit__, None, None, None)
        self.addCleanup(self.client.close)
        self.window = self.new_window(self.root)
        self.problems = []
        self.window.tell = lambda problem: self.problems.append(str(problem))

    def new_window(self, root):
        window = Window(root)
        self.addCleanup(window.close)
        window.show()
        return window

    def evolved(self, project, generations=4, **settings):
        lineage = self.client.project(project).create_lineage(
            "000001", **{"num_inputs": 2, "num_outputs": 1, "population_size": 30, "seed": 1, **settings})
        score_randomly(lineage, generations, 1, lambda r: r.random())
        lineage.close()
        self.window.refresh()
        return lineage.id

    def fill(self, dialog, project, lineage_id="000001", **settings):
        dialog.project.setEditText(project)
        dialog.lineage_id.setText(lineage_id)
        for name, value in settings.items():
            dialog.form.settings[name].set(value)

    def ids(self):
        return [row[0] for row in self.window.lineages.rows]

    def show_project(self, name):
        projects = self.window._known_projects()
        self.window.projects.setCurrentRow([p.name for p in projects].index(name))

    def open_page(self, project, lineage_id):
        self.show_project(project)
        self.window.show_lineages()
        self.window.open_lineage(self.ids().index(lineage_id))
        page = self.window.page
        self.assertIs(self.window.content.currentWidget(), page)
        return page

    def test_a_created_lineage_can_be_evolved_at_once(self):
        dialog = self.window.new_lineage()
        self.fill(dialog, "new-one", "walker", num_inputs=2, num_outputs=1, population_size=60, seed=5)
        dialog.form.settings["add_node_rate"].set(0.25)
        dialog.form.settings["initial_connectivity"].set({"Partial": 0.75})
        dialog.form.settings["target_species"].set(7)
        dialog.accept()
        self.assertFalse(dialog.isVisible(), dialog.problem.text())
        self.assertEqual((self.window.project().name, self.ids()), ("new-one", ["walker"]))
        self.assertEqual(self.window.selected_id(), "walker")
        lineage = self.client.project("new-one").lineage("walker")  # not locked
        config = lineage.info()["config"]
        self.assertEqual(config["initial_connectivity"], {"Partial": 0.75})
        self.assertEqual(config["add_node_rate"], 0.25)
        self.assertEqual(config["target_species"], 7)
        self.assertEqual(config["seed"], 5)
        xor(lineage, 2)

    def test_the_form_says_what_is_wrong(self):
        dialog = self.window.new_lineage()
        for project, settings, problem in (
            ("", {}, "project"), ("../x", {}, "project"),
            ("p", {"num_inputs": "two"}, "Inputs must be a whole number"),
            ("p", {"seed": -1}, "Seed"), ("p", {"population_size": 0}, "Population"),
            ("p", {"num_inputs": 2, "num_outputs": 0}, "output"),  # the library's own check
        ):
            self.fill(dialog, project, **{"num_inputs": 1, "num_outputs": 1,
                                          "population_size": 10, "seed": 1, **settings})
            dialog.accept()
            self.assertTrue(dialog.isVisible())
            self.assertIn(problem, dialog.problem.text())
        dialog.form.settings["num_outputs"].set(1)
        dialog.form.settings["add_node_rate"].set(2.0)
        dialog.accept()
        self.assertIn("add_node_rate", dialog.problem.text())
        dialog.form.settings["add_node_rate"].set(0.1)
        self.evolved("p")
        for lineage_id, problem in (("", "Choose an ID"), ("a b", "Choose an ID"),
                                    ("000001", "already a lineage 000001")):
            dialog.lineage_id.setText(lineage_id)
            dialog.accept()
            self.assertIn(problem, dialog.problem.text())
        dialog.reject()

    def test_settings_files(self):
        config = changes.default_config()
        for name in ("target_species", "initial_connectivity"):
            self.assertIn(name, config)
        config.update(num_inputs=3, seed=2**63 - 1, target_species=4,
                      initial_connectivity={"Partial": 0.25}, weight_limit=1e-7)
        self.assertEqual(from_toml(to_toml(config), config), config)
        form = ConfigForm(config)
        self.assertEqual(form.config(), config)
        for name, value in form.config().items():
            self.assertIs(type(value), type(config[name]), name)
        required = "num_inputs = 1\nnum_outputs = 1\n"
        self.assertEqual(from_toml(required, config), {**config, "num_inputs": 1})
        for bad in ("x", "num_inputs = 1", required + "sede = 1", required + "[neat]\nadd_node_rate = 0.1"):
            with self.assertRaises(ValueError):
                from_toml(bad, config)
        with self.assertRaises(ValueError):
            to_toml({**config, "seed": 2**63})
        off = {**config, **dict.fromkeys(changes.CAN_BE_OFF)}
        self.assertEqual(from_toml(to_toml(off), config), off)
        form.set(off)
        self.assertEqual(form.config(), off)
        # Off by default, with a good value once switched on.
        config = changes.default_config()
        form = ConfigForm(config)
        self.assertEqual(form.config(), config)
        for name, value in (("target_species", 10), ("connection_toggle_rate", 0.01)):
            form.settings[name].check.setChecked(True)
            self.assertEqual(form.config()[name], value)
        config.update(target_species=4, connection_toggle_rate=0.05, trim_history=False)
        form.set(config)
        self.assertEqual(form.config(), config)
        # From the dialog, and back.
        dialog = self.window.new_lineage()
        path = self.folder / "settings.toml"
        path.write_text(to_toml(config))
        dialog.load(path)
        self.assertEqual(dialog.form.config(), config)
        path.unlink()
        dialog.save(path)
        self.assertEqual(from_toml(path.read_text(), config), config)
        dialog.load(self.folder / "missing.toml")
        self.assertIn("missing.toml", dialog.problem.text())
        dialog.reject()

    def test_deleting(self):
        self.evolved("p")
        fork = self.client.project("p").inspect_lineage("000001").fork_from("000002", 1)
        fork.close()
        self.show_project("p")
        self.window.show_lineages()
        origin = lambda: [self.window.lineages.index(r, 8).data() for r in range(2)]
        self.assertEqual(origin(), ["", "Fork of 000001, generation 1"])

        def delete(lineage_id, button="Delete"):
            self.window.select_lineage(lineage_id)
            box = self.window.delete()
            self.assertIn(lineage_id, box.text())
            next(b for b in box.buttons() if button in b.text()).click()
        delete("000001", "Cancel")
        self.assertEqual(self.ids(), ["000001", "000002"])
        evolving = self.client.project("p").lineage("000001")
        delete("000001")
        self.assertIn("open in a program", self.problems.pop())
        self.assertEqual(self.ids(), ["000001", "000002"])
        evolving.close()
        delete("000001")
        self.assertEqual((self.ids(), self.problems), (["000002"], []))
        self.assertEqual(self.window.lineages.index(0, 8).data(),
                         "Fork of 000001 (deleted), generation 1")
        # The ID is used again: the fork is older than that lineage.
        path = self.root / "projects" / "p" / "lineages" / "000002" / "lineage.msgpack"
        file = msgpack.unpackb(path.read_bytes())
        file["body"]["created_at"] -= 10
        path.write_bytes(msgpack.packb(file))
        shutil.copytree(self.root / "projects" / "p" / "lineages" / "000002",
                        self.root / "projects" / "p" / "lineages" / "000001")
        file["body"].update(created_at=file["body"]["created_at"] + 5, forked_from=None,
                            lineage_id="000001")
        (path.parents[1] / "000001" / "lineage.msgpack").write_bytes(msgpack.packb(file))
        self.window.show_lineages()
        self.assertEqual(origin(), ["", "Fork of 000001 (deleted), generation 1"])

    def test_trimming(self):
        self.evolved("p", 30, trim_history=False)
        self.show_project("p")
        self.window.select_lineage("000001")

        def trim(button):
            box = self.window.trim()
            next(b for b in box.buttons() if button in b.text()).click()
        project = files.Project(self.root / "projects" / "p")
        trim("Cancel")
        self.assertFalse(project.is_trimmed("000001", 12))
        trim("Trim")
        self.assertEqual(self.problems, [])
        self.assertTrue(project.is_trimmed("000001", 12))
        self.assertTrue(project.lineage("000001")["config"]["trim_history"])

        page = self.open_page("p", "000001")
        page.tabs.setCurrentWidget(page.individual)
        view = page.individual
        self.assertGreater(view.genes.rowCount(), 0)
        page.spin.setValue(12)
        self.assertIn("trimmed", page.summary.text())
        self.assertIn(str(page.current), view.title.text())
        self.assertIn("not saved", view.title.text())
        self.assertEqual((view.genes.rowCount(), view._export_button.isEnabled()), (0, False))
        view.tabs.setCurrentWidget(view._family)
        self.assertGreater(view.ancestors.rowCount(), 0)
        self.window.pick()
        self.assertEqual(self.window.basket.list.count(), 0)
        dialog = self.window.fork()  # stays trimmed unless that is changed
        self.assertTrue(dialog.form.settings["trim_history"].value())
        dialog.lineage_id.setText("fork")
        dialog.accept()
        self.assertEqual(self.client.project("p").lineage("fork").current().number, 13)
        page = self.open_page("p", "000001")
        page.spin.setValue(10)
        self.assertNotIn("trimmed", page.summary.text())
        self.assertGreater(view.genes.rowCount(), 0)

    def test_names_and_forks(self):
        self.evolved("p")
        self.show_project("p")
        self.window.select_lineage("000001")
        for name in ("<b>fast</b> walker", ""):
            dialog = self.window.edit_label()
            dialog.name.setText(name)
            dialog.notes.setPlainText("one\ntwo")
            dialog.accept()
            self.assertEqual(self.window.lineages.index(0, 1).data(), name)
            self.assertEqual(files.Project(self.root / "projects" / "p").lineage("000001")["notes"],
                             "one\ntwo")
        page = self.open_page("p", "000001")
        page.spin.setValue(2)
        dialog = self.window.fork()
        dialog.lineage_id.setText("walker-2")
        self.assertFalse(dialog.form.settings["seed"].widget.isEnabled())
        dialog.form.settings["add_node_rate"].set(2.0)
        dialog.accept()
        self.assertIn("add_node_rate", dialog.problem.text())
        self.assertEqual(self.ids(), ["000001"])
        dialog.form.settings["add_node_rate"].set(0.5)
        dialog.form.settings["species_stagnation_limit"].set(None)
        dialog.accept()
        self.assertEqual((self.ids(), self.window.selected_id()), (["000001", "walker-2"], "walker-2"))
        self.assertEqual(self.client.project("p").lineage("walker-2").current().number, 3)
        info = files.Project(self.root / "projects" / "p").lineage("walker-2")
        self.assertEqual((info["config"]["add_node_rate"],
                          info["config"]["species_stagnation_limit"]), (0.5, None))
        self.assertEqual(self.window.lineages.index(1, 8).data(),
                         "Fork of 000001, generation 2, other settings")

    def test_a_lineage_from_picks(self):
        self.evolved("one")
        self.evolved("two", num_inputs=4, seed=2)
        # The last one is in a folder of its own, that no server knows.
        shutil.move(self.root / "projects" / "two", self.folder / "two")
        self.window.refresh()
        self.assertTrue(self.window.open_folder(self.folder / "two"))
        best = {}
        for project in ("one", "two"):
            page = self.open_page(project, "000001")
            best[project] = page.current
            for _ in range(2):  # the second time changes nothing
                self.window.pick()
        self.assertEqual(self.window.basket.list.count(), 2)

        dialog = self.window.new_from_basket()
        config = dialog.form.config()
        self.assertEqual((config["num_inputs"], config["population_size"]), (4, 150))
        self.fill(dialog, "mixed", num_inputs=3)
        dialog.accept()
        self.assertIn("Inputs must be at least 4", dialog.problem.text())
        self.assertFalse(dialog.advice.isVisible())
        self.fill(dialog, "mixed", num_inputs=5, population_size=11)
        self.assertTrue(dialog.advice.isVisible())
        dialog.accept()
        self.assertFalse(dialog.isVisible(), dialog.problem.text())
        self.assertEqual(self.window.lineages.index(0, 8).data(), "2 individuals")

        lineage = self.client.project("mixed").lineage("000001")
        score_randomly(lineage, 8, 3, lambda r: r.random())
        founders = lineage.info()["founders"]
        self.assertEqual([(f["project"], f["individual"]) for f in founders],
                         [(p, best[p]) for p in ("one", "two")])
        page = self.open_page("mixed", "000001")
        page.tabs.setCurrentWidget(page.founders)
        table = page.founders.table
        self.assertEqual(table.rowCount(), 2)
        shares = [float(table.item(r, 5).text().split()[0]) for r in range(2)]
        self.assertAlmostEqual(sum(shares), 100, delta=0.2)
        here = [float(table.item(r, 4).text()) for r in range(2)]
        self.assertEqual(here, sorted(here, reverse=True))
        first = table.item(0, 0).text()
        table.activated.emit(table.model().index(0, 0))
        self.assertEqual((page.generation["number"], str(page.current)), (0, first))
        # Other lineages don't have that tab.
        page = self.open_page("one", "000001")
        self.assertFalse(page.tabs.isTabVisible(page.tabs.indexOf(page.founders)))

        # Deleting a lineage drops what was picked from it.
        self.window.show_lineages()
        self.window.select_lineage("000001")
        box = self.window.delete()
        next(b for b in box.buttons() if "Delete" in b.text()).click()
        self.assertEqual([p.project.name for p in self.window.basket.picks], ["two"])
        self.window.basket.empty.click()
        self.assertIsNone(self.window.new_from_basket())
        self.assertTrue((self.folder / "two" / "lineages" / "000001").is_dir())

    def test_sharing(self):
        self.evolved("private-name", num_inputs=3)
        page = self.open_page("private-name", "000001")
        individual, everyone = self.folder / "i.tyrosine", self.folder / "all.tyrosine"
        self.window.share_to(individual, 3, page.current)
        self.window.share_to(everyone, 3)
        self.assertEqual(self.problems, [])
        for path in (individual, everyone):
            self.assertNotIn(b"private", path.read_bytes())

        # Someone else, with nothing of their own.
        other = self.new_window(self.folder / "other")
        other.tell = self.problems.append
        for path, count in ((individual, 1), (everyone, 30)):
            shown = other.open_shared(path)
            self.assertEqual(self.problems, [])
            self.assertEqual(len(shown.individuals), count)
            self.assertEqual(shown.list.count(), count)
            self.assertIn(str(page.current), shown.list.item(0).text())  # the best one
            self.assertEqual(len(shown.playground.boxes), 3)
            before = [r.text() for r in shown.playground.results]
            shown.playground.boxes[0].setValue(0.8)
            shown.playground.boxes[1].setValue(-0.6)
            self.assertNotEqual([r.text() for r in shown.playground.results], before)
            with mock.patch.object(other, "_new", wraps=other._new) as new:
                shown.accept()
            new.assert_called_once()
            dialog = other.findChildren(type(self.window.new_lineage()))[-1]
            dialog.project.setEditText("mine")
            dialog.lineage_id.setText("000001" if count == 1 else "000002")
            if count > 1:
                dialog.form.settings["population_size"].set(20)
                dialog.accept()
                self.assertIn("at least 30", dialog.problem.text())
                dialog.form.settings["population_size"].set(30)
            dialog.accept()
            self.assertFalse(dialog.isVisible(), dialog.problem.text())
        self.assertEqual([r[0] for r in other.lineages.rows], ["000001", "000002"])
        self.assertEqual(other.lineages.index(1, 8).data(), "30 individuals from a file")
        with spawned_server(SERVER, str(self.folder / "other")) as name, Client(name) as client:
            score_randomly(client.project("mine").lineage("000002"), 2, 1, lambda r: r.random())

        # Dropping the file on the window opens it too.
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(str(individual))])
        with mock.patch.object(other, "open_shared") as opened:
            other.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, data,
                                       Qt.MouseButton.LeftButton,
                                       Qt.KeyboardModifier.NoModifier))
            app.processEvents()
        opened.assert_called_once()

        whole = individual.read_bytes()
        for bad in (b"", b"garbage", whole[:-3]):
            individual.write_bytes(bad)
            self.assertIsNone(other.open_shared(individual))
            self.assertIn("corrupt", str(self.problems.pop()))
        self.assertIsNone(other.open_shared(self.folder / "missing.tyrosine"))
        self.assertEqual([r[0] for r in other.lineages.rows], ["000001", "000002"])

    def test_live(self):
        self.evolved("p", 3)
        page = self.open_page("p", "000001")
        lineage = self.client.project("p").lineage("000001")
        page.tabs.setCurrentWidget(page.overview)
        page.spin.setValue(1)
        self.assertEqual(page.overview.fitness.count, 3)

        def grow(generations):
            score_randomly(lineage, generations, generations, lambda r: r.random())
            page._next_poll = 0
            self.window.poll()
        grow(4)
        self.assertEqual(page.overview.fitness.count, 7)
        self.assertEqual((page.generation["number"], page.spin.maximum()), (1, 6))
        page.newest.setChecked(True)
        self.assertEqual(page.generation["number"], 6)
        grow(2)
        self.assertEqual((page.generation["number"], page.overview.table.rowCount()), (8, 9))

        # By itself, in the list too.
        self.window.show_lineages()
        score_randomly(lineage, 1, 9, lambda r: r.random())
        for _ in range(40):
            if self.window.lineages.index(0, 2).data() == "10":
                break
            QTest.qWait(100)
        self.assertEqual(self.window.lineages.index(0, 2).data(), "10")

        # Deleted and made again by another program while it is shown.
        page = self.open_page("p", "000001")
        lineage.close()
        self.client.project("p").delete_lineage("000001")
        self.evolved("p", 2, seed=77)
        page._next_poll = 0
        self.window.poll()
        self.assertEqual((page.spin.maximum(), page.info["config"]["seed"]), (1, 77))
        self.client.project("p").delete_lineage("000001")
        page._next_poll = 0
        self.window.poll()
        self.assertIs(self.window.content.currentWidget(), self.window.list_page)


if __name__ == "__main__":
    unittest.main()
