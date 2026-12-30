# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests of the window, without a display."""

import shutil
import tempfile
import unittest
from pathlib import Path

import msgpack
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import support  # noqa: F401  (finds the client, and needs no display)
from tyrosine_manager.app import Window

app = QApplication.instance() or QApplication([])


def write_lineage(project, lineage_id, seed, forked_from=None, version=4):
    folder = project / "lineages" / lineage_id
    (folder / "generations").mkdir(parents=True)
    config = {"num_inputs": 2, "num_outputs": 1, "population_size": 150, "seed": seed}
    body = {"lineage_id": lineage_id, "config": config, "forked_from": forked_from}
    (folder / "lineage.msgpack").write_bytes(msgpack.packb(
        {"kind": "tyrosine.lineage", "format_version": version, "tyrosine_version": "0",
         "body": body}))


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.root)

    def cells(self, window, column):
        model = window.lineages
        return [model.data(model.index(r, column)) for r in range(model.rowCount())]

    def test_lists_projects_and_lineages(self):
        write_lineage(self.root / "projects" / "a", "000001", 2**64 - 1)
        write_lineage(self.root / "projects" / "a", "000002", 5,
                      {"lineage": "000001", "generation": 7})
        write_lineage(self.root / "projects" / "a", "000003", 1, version=99)
        (self.root / "projects" / "b" / "lineages").mkdir(parents=True)
        window = Window(self.root)
        self.assertEqual([window.projects.item(i).text() for i in range(2)], ["a", "b"])
        self.assertEqual(self.cells(window, 0), ["000001", "000002", "000003"])
        self.assertEqual(self.cells(window, 7), [str(2**64 - 1), "5", ""])
        self.assertEqual(self.cells(window, 8), ["", "Fork of 000001, generation 7", ""])
        self.assertEqual(self.cells(window, 2)[2], "can't be read")
        tip = window.lineages.data(window.lineages.index(2, 0), Qt.ItemDataRole.ToolTipRole)
        self.assertIn("format version 99", tip)

        # By number, not as text; what has no value stays last.
        for order, expected in ((Qt.SortOrder.AscendingOrder, ["000002", "000001", "000003"]),
                                (Qt.SortOrder.DescendingOrder, ["000001", "000002", "000003"])):
            window.table.sortByColumn(7, order)
            self.assertEqual(self.cells(window, 0), expected)
        window.table.sortByColumn(0, Qt.SortOrder.DescendingOrder)
        self.assertEqual(self.cells(window, 0), ["000003", "000002", "000001"])
        for column in range(window.lineages.columnCount()):
            window.table.sortByColumn(column, Qt.SortOrder.AscendingOrder)

        window.projects.setCurrentRow(1)
        self.assertIn("no lineages", window.message.text())
        write_lineage(self.root / "projects" / "b", "000001", 1)
        window.refresh()
        self.assertEqual(window.project().name, "b")
        self.assertEqual(self.cells(window, 0), ["000001"])

    def test_opens_a_folder(self):
        window = Window(self.root)
        self.assertIn("No projects", window.message.text())
        self.assertFalse(window.open_folder(self.root))
        write_lineage(self.root / "elsewhere", "000001", 1)
        for _ in range(2):
            self.assertTrue(window.open_folder(self.root / "elsewhere"))
            self.assertEqual(window.projects.count(), 1)
        self.assertEqual(self.cells(window, 0), ["000001"])


if __name__ == "__main__":
    unittest.main()
