# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""One individual: its network, genes and family, and a way to try it."""

from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from tyrosine_manager.links import LINKS, NO_PARENT, SEPARATOR, LinkDelegate, number, parent_ids
from tyrosine_manager.network import Network, NetworkView, names, to_dot

_STEPS = 100  # slider steps from 0 to 1


class FamilyTable(QAbstractTableModel):
    """Ancestors or descendants. Only the visible rows are drawn, so there can be many."""

    TITLES = ("ID", "Parents", "Born", "Last alive")

    def __init__(self):
        super().__init__()
        self.rows = []

    def show(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=NO_PARENT):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=NO_PARENT):
        return 0 if parent.isValid() else len(self.TITLES)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.TITLES[section]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        individual, life = self.rows[index.row()]
        column = index.column()
        if role == LINKS:
            if column == 0:
                return [(str(individual), ("individual", individual, life["first"]))]
            if column == 1:
                return [(str(p), ("individual", p, life["first"] - 1)) for p in life["parents"]]
        if role == Qt.ItemDataRole.DisplayRole:
            parents = SEPARATOR.join(map(str, life["parents"]))
            return (str(individual), parents, str(life["first"]), str(life["last"]))[column]
        return None


class Playground(QScrollArea):
    """A slider for every input, and the outputs they give."""

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.boxes, self.results = [], []
        self._network = None

    def show_genome(self, genome):
        self._network = Network(genome)
        name = names(genome)
        # Keep the values when the next network has the same inputs, to compare them.
        old = [b.value() for b in self.boxes]
        if len(old) != len(self._network.inputs):
            old = [0.0] * len(self._network.inputs)
        content, grid = QWidget(), QGridLayout()
        content.setLayout(grid)
        self.boxes, self.results = [], []
        for row, (node, value) in enumerate(zip(self._network.inputs, old)):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(-_STEPS, _STEPS)
            slider.setAccessibleName(name[node])
            box = QDoubleSpinBox()
            box.setRange(-1e9, 1e9)
            box.setDecimals(4)
            box.setSingleStep(0.1)
            box.setAccessibleName(name[node])
            slider.valueChanged.connect(lambda v, box=box: box.setValue(v / _STEPS))
            box.valueChanged.connect(lambda v, slider=slider: self._typed(slider, v))
            box.setValue(value)
            for column, widget in enumerate((QLabel(name[node]), slider, box)):
                grid.addWidget(widget, row, column)
            self.boxes.append(box)
        for k, node in enumerate(self._network.outputs):
            result = QLabel()
            result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            row = len(self.boxes) + k
            grid.addWidget(QLabel(f"<b>{name[node]}</b>"), row, 0)
            grid.addWidget(result, row, 1, 1, 2)
            self.results.append(result)
        hint = QLabel("The sliders go from -1 to 1. Type a number to go further.")
        hint.setWordWrap(True)
        grid.addWidget(hint, grid.rowCount(), 0, 1, 3)
        grid.setRowStretch(grid.rowCount(), 1)
        self.setWidget(content)
        self._compute()

    def _typed(self, slider, value):
        slider.blockSignals(True)
        slider.setValue(round(max(-1.0, min(1.0, value)) * _STEPS))
        slider.blockSignals(False)
        self._compute()

    def _compute(self):
        if len(self.results) == len(self._network.outputs):
            outputs = self._network.activate([b.value() for b in self.boxes])
            for result, value in zip(self.results, outputs):
                result.setText(f"{value:.6f}")


class IndividualView(QWidget):
    """Shows an individual. `family_wanted` is emitted when its family has to be read,
    which can take a moment in a long lineage."""

    followed = Signal(object)
    family_wanted = Signal()

    def __init__(self):
        super().__init__()
        self.individual = None
        self._family_shown = False
        self.title = QLabel()
        self.title.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.title.linkActivated.connect(self._title_link)
        self.drawing = NetworkView()
        self._genome = None
        export = self._export_button = QPushButton("Export as DOT…")
        export.setToolTip("Save the network as text that Graphviz can draw")
        export.clicked.connect(self._export)
        picture = QWidget()
        layout = QVBoxLayout(picture)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.drawing, 1)
        layout.addWidget(export, 0, Qt.AlignmentFlag.AlignLeft)
        self.genes = QTableWidget(0, 5)
        self.genes.setHorizontalHeaderLabels(["Innovation", "From", "To", "Weight", "Enabled"])
        self.genes.verticalHeader().hide()
        self.genes.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.genes.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.playground = Playground()

        links = LinkDelegate(self)
        links.clicked.connect(self.followed)
        self.ancestors, self.descendants = FamilyTable(), FamilyTable()
        self.family_titles = (QLabel(), QLabel())
        family = QWidget()
        layout = QVBoxLayout(family)
        for title, model in zip(self.family_titles, (self.ancestors, self.descendants)):
            table = QTableView()
            table.setModel(model)
            table.setItemDelegate(links)
            table.verticalHeader().hide()
            table.horizontalHeader().setStretchLastSection(True)
            layout.addWidget(title)
            layout.addWidget(table)
        self.tabs = QTabWidget()
        for widget, name in ((self.genes, "Genes"), (family, "Family"),
                             (self.playground, "Try it")):
            self.tabs.addTab(widget, name)
        self._family = family
        self.tabs.currentChanged.connect(lambda _: self._want_family())

        splitter = QSplitter()
        splitter.addWidget(picture)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([560, 380])
        layout = QVBoxLayout(self)
        layout.addWidget(self.title)
        layout.addWidget(splitter, 1)

    def show_individual(self, individual, genome):
        """`genome` is None if the generation was trimmed: then there is only the family."""
        self.individual, self._genome = individual, genome
        self._export_button.setEnabled(genome is not None)
        trimmed = genome is None
        genome = genome or {"nodes": [], "connections": []}
        parents = " and ".join(f"<a href='{p}'>{p}</a>" for p in parent_ids(individual))
        parents = f"from {parents}" if parents else "no parents"
        hidden = sum(n["kind"] == "Hidden" for n in genome["nodes"])
        enabled = sum(c["enabled"] for c in genome["connections"])
        self.title.setText(
            f"<b>Individual {individual['id']}</b> · fitness {number(individual['fitness'])} · "
            f"species {individual['species']} · born in generation {individual['born']}, {parents} "
            + ("· its network is not saved, because this generation was trimmed" if trimmed else
               f"· {hidden} hidden nodes, {enabled} enabled connections"))
        self.drawing.show_genome(genome)
        name = names(genome)
        self.genes.setRowCount(len(genome["connections"]))
        for row, c in enumerate(genome["connections"]):
            for column, text in enumerate((str(c["innovation"]), name[c["source"]],
                                           name[c["target"]], f"{c['weight']:.4f}",
                                           "yes" if c["enabled"] else "no")):
                self.genes.setItem(row, column, QTableWidgetItem(text))
        self.genes.resizeColumnsToContents()
        self.playground.show_genome(genome)
        self._family_shown = False
        self._want_family()

    def show_family(self, ancestors, descendants):
        """Both are `{id: life}`, as `files.History` gives them."""
        self._family_shown = True
        self.ancestors.show(sorted(ancestors.items(), key=lambda a: (-a[1]["first"], a[0])))
        self.descendants.show(list(descendants.items()))
        for title, name, found in zip(self.family_titles, ("ancestor", "descendant"),
                                      (ancestors, descendants)):
            title.setText(f"{len(found)} {name}{'' if len(found) == 1 else 's'}")

    def _export(self):
        name = f"individual-{self.individual['id']}.dot"
        path, _ = QFileDialog.getSaveFileName(self, "Export network", name, "Graphviz (*.dot)")
        if path:
            try:
                Path(path).write_text(to_dot(self._genome), encoding="utf-8")
            except OSError as e:
                QMessageBox.warning(self, "Export network", str(e))

    def _want_family(self):
        if self.individual and not self._family_shown and self.tabs.currentWidget() is self._family:
            self.family_wanted.emit()

    def _title_link(self, parent):
        self.followed.emit(("individual", int(parent), self.individual["born"] - 1))
