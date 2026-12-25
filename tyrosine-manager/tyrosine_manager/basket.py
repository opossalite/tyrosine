# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.


"""The individuals picked from any lineages to start a new one with."""

from typing import NamedTuple

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from tyrosine_manager.files import Project
from tyrosine_manager.links import number


class Pick(NamedTuple):
    project: Project
    lineage: str
    generation: int
    individual: int
    fitness: float
    num_inputs: int
    num_outputs: int

    def key(self):
        return self.project.path, self.lineage, self.individual


def describe(picks):
    """What to know before mixing these."""
    inputs, outputs = max(p.num_inputs for p in picks), max(p.num_outputs for p in picks)
    text = (f"{len(picks)} picked individual{'' if len(picks) == 1 else 's'}. Each one starts "
            "its own species, with mutated copies of itself. Nobody is scored yet: your program "
            "does that first.")
    if len(picks) > 1:
        text += (" Input 1 must mean the same thing to every one of them, and so on; the same "
                 "goes for the outputs.")
    small = [p for p in picks if (p.num_inputs, p.num_outputs) != (inputs, outputs)]
    if small:
        text += "\nSmaller than the largest: " + ", ".join(
            f"{p.individual} from {p.project.name}/{p.lineage} ({p.num_inputs} inputs, "
            f"{p.num_outputs} outputs)" for p in small)
        text += (". Their inputs and outputs become the first ones. The others are not connected "
                 "until evolution connects them.")
    return text


class Basket(QWidget):
    """`wanted` is emitted to create a lineage from the picks."""

    wanted = Signal()

    def __init__(self):
        super().__init__()
        self.picks = []
        self.title = QLabel()
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.new = QPushButton("New lineage from these…")
        self.new.clicked.connect(self.wanted)
        self.remove = QPushButton("Remove")
        self.remove.clicked.connect(self.remove_selected)
        self.empty = QPushButton("Remove all")
        self.empty.clicked.connect(lambda: self.keep(lambda _: False))
        row = QHBoxLayout()
        row.addWidget(self.remove)
        row.addWidget(self.empty)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.new)
        layout.addLayout(row)
        self._show()

    def add(self, pick):
        """False if it was already picked."""
        if any(p.key() == pick.key() for p in self.picks):
            return False
        self.picks.append(pick)
        self._show()
        return True

    def remove_selected(self):
        rows = {index.row() for index in self.list.selectedIndexes()}
        self.picks = [p for k, p in enumerate(self.picks) if k not in rows]
        self._show()

    def keep(self, wanted):
        self.picks = [p for p in self.picks if wanted(p)]
        self._show()

    def _show(self):
        self.title.setText(f"Picked individuals ({len(self.picks)})")
        self.list.clear()
        for p in self.picks:
            self.list.addItem(f"{p.individual} · {p.project.name}/{p.lineage}")
            self.list.item(self.list.count() - 1).setToolTip(
                f"Generation {p.generation}, fitness {number(p.fitness)}, {p.num_inputs} inputs, "
                f"{p.num_outputs} outputs\n{p.project.path}")
        for button in (self.new, self.remove, self.empty):
            button.setEnabled(bool(self.picks))
