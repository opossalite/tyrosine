# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.


"""Where the individuals of a lineage come from, if it was started from picked or shared
ones."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tyrosine_manager import files
from tyrosine_manager.charts import StackChart
from tyrosine_manager.links import number


def origin(founder):
    place = f"{founder['project']}/{founder['lineage']}" if founder["project"] else "a shared file"
    return f"{founder['individual']} from {place}"


class FoundersView(QWidget):
    """`followed` is emitted with a link to a founder, `clicked` with a generation."""

    followed = Signal(object)
    clicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.table = QTableWidget(0, 6)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.activated.connect(self._activated)
        self.chart = StackChart("Where each generation comes from, in individuals")
        self.chart.clicked.connect(self.clicked)
        hint = QLabel("The founders in the order of their fitness in generation 0, where they were "
                      "all scored by the same program for the first time. A child of two parents "
                      "counts as half from each.")
        hint.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(hint)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.chart, 1)

    def show_founders(self, founders, fitness, shares):
        """`fitness` of each founder in generation 0, and `shares` by generation."""
        last = len(shares) - 1
        self.table.setHorizontalHeaderLabels(
            ["ID here", "Was", "Generation there", "Fitness there", "Fitness here",
             f"Share of generation {last}"])
        self.chart.show_layers([(f"{k}: was {origin(f)}", [s[k] for s in shares])
                                for k, f in enumerate(founders)], "Other founders")
        order = sorted(range(len(founders)), key=lambda k: files.sort_key(fitness[k]),
                       reverse=True)
        size = sum(shares[last])
        self.table.setRowCount(len(order))
        for row, k in enumerate(order):
            f = founders[k]
            texts = (str(k), origin(f), str(f["generation"]), number(f["fitness"]),
                     number(fitness[k]), f"{100 * shares[last][k] / size:.1f} %")
            for column, text in enumerate(texts):
                self.table.setItem(row, column, QTableWidgetItem(text))
            colour = QPixmap(12, 12)
            colour.fill(self.chart.color(self.chart.slots[k]))
            self.table.item(row, 0).setIcon(QIcon(colour))
            self.table.item(row, 0).setData(Qt.ItemDataRole.UserRole, k)
        self.table.resizeColumnsToContents()

    def _activated(self, index):
        k = self.table.item(index.row(), 0).data(Qt.ItemDataRole.UserRole)
        self.followed.emit(("individual", k, 0))
