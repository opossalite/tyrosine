# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""One lineage: its generations, each as a table of individuals and grouped by species."""

import time

from PySide6.QtCore import QAbstractTableModel, Qt, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tyrosine_manager import files
from tyrosine_manager.charts import LineChart, StackChart
from tyrosine_manager.founders_view import FoundersView
from tyrosine_manager.individual_view import IndividualView
from tyrosine_manager.links import (
    INDIVIDUAL,
    LINKS,
    NO_PARENT,
    SEPARATOR,
    LinkDelegate,
    number,
    parent_ids,
)


def best_first(individuals):
    """Highest fitness first; on a tie, the lower position (like `Generation::ranked`)."""
    in_order = sorted(individuals, key=lambda i: i["position"])
    return sorted(in_order, key=lambda i: files.sort_key(i["fitness"]), reverse=True)


class IndividualTable(QAbstractTableModel):
    """The individuals of a generation, each with an extra `born`."""

    # Title and the value to sort by.
    COLUMNS = (
        ("ID", lambda i: i["id"]),
        ("Fitness", lambda i: files.sort_key(i["fitness"])),
        ("Species", lambda i: i["species"]),
        ("Parents", parent_ids),
        ("Born", lambda i: i["born"]),
        ("Position", lambda i: i["position"]),
    )
    ID, FITNESS, SPECIES, PARENTS, BORN, POSITION = range(len(COLUMNS))

    def __init__(self):
        super().__init__()
        self.number = 0
        self.rows = []
        self._sorting = (self.FITNESS, Qt.SortOrder.DescendingOrder)

    def show(self, generation):
        self.beginResetModel()
        self.number = generation["number"]
        self.rows = list(generation["individuals"])
        self._sort()
        self.endResetModel()

    def row_of(self, individual):
        return next((r for r, i in enumerate(self.rows) if i["id"] == individual), None)

    def rowCount(self, parent=NO_PARENT):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=NO_PARENT):
        return 0 if parent.isValid() else len(self.COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.COLUMNS[section][0]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        return cell(self.rows[index.row()], self.number, index.column(), role)

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        self._sorting = (column, order)
        self.layoutAboutToBeChanged.emit()
        self._sort()
        self.layoutChanged.emit()

    def _sort(self):
        """Equal rows are in position order, in both directions."""
        column, order = self._sorting
        self.rows.sort(key=lambda i: i["position"])
        self.rows.sort(key=self.COLUMNS[column][1],
                       reverse=order == Qt.SortOrder.DescendingOrder)


def cell(individual, generation, column, role):
    """What both views show for an individual in one column."""
    t = IndividualTable
    if role == INDIVIDUAL:
        return str(individual["id"])  # text: IDs can be larger than Qt's integers
    if role == LINKS:
        if column == t.SPECIES:
            return [(str(individual["species"]), ("species", individual["species"]))]
        if column == t.PARENTS:
            # The parents were alive in the generation before the birth.
            return [(str(p), ("individual", p, individual["born"] - 1))
                    for p in parent_ids(individual)]
        return None
    if role == Qt.ItemDataRole.ToolTipRole and column == t.BORN:
        if individual["born"] < generation:
            return "An elite: the best of its species, carried over unchanged."
        return None
    if role != Qt.ItemDataRole.DisplayRole:
        return None
    if column == t.FITNESS:
        return number(individual["fitness"])
    if column == t.PARENTS:
        return SEPARATOR.join(map(str, parent_ids(individual)))
    if column == t.BORN:
        return f"{individual['born']}{' ★' if individual['born'] < generation else ''}"
    return str(t.COLUMNS[column][1](individual))


class busy:
    """Shows a busy pointer while something is read."""

    def __enter__(self):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

    def __exit__(self, *_):
        QApplication.restoreOverrideCursor()


class Overview(QWidget):
    """How fitness and species developed. Clicking a chart goes to that generation."""

    clicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.fitness = LineChart("Fitness by generation")
        self.species = StackChart("Individuals in each species by generation, oldest species "
                                  "at the bottom")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Generation", "Best fitness", "Mean fitness",
                                              "Species"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.activated.connect(lambda index: self.clicked.emit(index.row()))
        charts = QWidget()
        layout = QVBoxLayout(charts)
        layout.setContentsMargins(0, 0, 0, 0)
        for chart in (self.fitness, self.species):
            chart.clicked.connect(self.clicked)
            layout.addWidget(chart, 1)
        content = QStackedWidget()
        content.addWidget(charts)
        content.addWidget(self.table)
        as_table = QCheckBox("Show as a table")
        as_table.toggled.connect(lambda on: content.setCurrentIndex(int(on)))
        layout = QVBoxLayout(self)
        layout.addWidget(as_table)
        layout.addWidget(content, 1)

    def show_history(self, digests):
        best = [d["summary"]["best_fitness"] for d in digests]
        mean = [d["summary"]["mean_fitness"] for d in digests]
        self.fitness.show_lines([("Best", best), ("Mean", mean)])
        sizes = {}
        for generation, d in enumerate(digests):
            for species, size in d["species"]:
                sizes.setdefault(species, [0] * len(digests))[generation] = size
        self.species.show_layers([(f"Species {s}", sizes[s]) for s in sorted(sizes)],
                                 "Other species")
        self.table.setRowCount(len(digests))
        for g, d in enumerate(digests):
            for column, text in enumerate((str(g), number(best[g]), number(mean[g]),
                                           str(d["summary"]["num_species"]))):
                self.table.setItem(g, column, QTableWidgetItem(text))


class LineagePage(QWidget):
    """Shows one lineage. `closed` is emitted to go back to the list of lineages."""

    closed = Signal()
    problem = Signal(str)
    picked = Signal()  # the current individual should go in the basket
    shared = Signal(bool)  # share the current individual, or (True) the generation
    forked = Signal()  # fork after this generation

    def __init__(self):
        super().__init__()
        self.project = None
        self.info = None  # the summary of the lineage
        self.lineage_id = None
        self.generation = None
        self.trimmed = False  # whether the networks of that generation are not saved
        self._history = None
        self._shown = None  # the individual in the Individual tab
        self._overview_last = None  # the newest generation in the overview
        self._founders_last = None  # and in the founder view
        self._next_poll = 0.0
        self._visited = []  # (generation, individual) to go back to

        lineages = QPushButton("‹ Lineages")
        lineages.clicked.connect(self.closed)
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setStyleSheet("font-weight: bold")
        self.back = QPushButton("Back")
        self.back.setToolTip("Back to where you followed a link (Alt+Left)")
        self.back.setShortcut("Alt+Left")
        self.back.clicked.connect(self.go_back)
        self.spin = QSpinBox()
        self.spin.setPrefix("Generation ")
        self.spin.setKeyboardTracking(False)
        self.spin.valueChanged.connect(lambda n: self.show_generation(n))
        self.of = QLabel()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Go to ID")
        self.search.setMaximumWidth(140)
        self.search.setValidator(QRegularExpressionValidator("[0-9]{1,18}"))
        self.search.returnPressed.connect(lambda: self.find(int(self.search.text())))
        bar = QHBoxLayout()
        for widget in (lineages, self.title, self.back):
            bar.addWidget(widget)
        bar.addStretch()
        self.newest = QCheckBox("Follow")
        self.newest.setToolTip("Always show the newest generation while the lineage evolves")
        self.newest.toggled.connect(lambda on: on and self.spin.setValue(self.spin.maximum()))
        for widget in (self.spin, self.of, self.newest, self.search):
            bar.addWidget(widget)
        pick = QPushButton("Pick")
        pick.setToolTip("Add the selected individual to the picked ones, to start a new lineage "
                        "with it")
        pick.clicked.connect(self.picked)
        share = QPushButton("Share")
        menu = QMenu(share)
        menu.addAction("Selected individual…", lambda: self.shared.emit(False))
        menu.addAction("Whole generation…", lambda: self.shared.emit(True))
        share.setMenu(menu)
        fork = QPushButton("Fork…")
        fork.setToolTip("A new lineage that continues after the generation shown")
        fork.clicked.connect(self.forked)
        for widget in (pick, share, fork):
            bar.addWidget(widget)

        self.summary = QLabel()
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.summary.linkActivated.connect(lambda i: self.select(int(i)))

        self.links = LinkDelegate(self)
        self.links.clicked.connect(self.follow)
        self.individuals = IndividualTable()
        self.table = QTableView()
        self.table.setModel(self.individuals)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(IndividualTable.FITNESS, Qt.SortOrder.DescendingOrder)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setItemDelegate(self.links)

        self.species = QTreeWidget()
        self.species.setHeaderLabels([title for title, _ in IndividualTable.COLUMNS])
        self.species.setUniformRowHeights(True)
        self.species.setItemDelegate(self.links)

        self.overview = Overview()
        self.overview.clicked.connect(self._chart_clicked)
        self.founders = FoundersView()
        self.founders.clicked.connect(self._chart_clicked)
        self.founders.followed.connect(self.follow)
        self.individual = IndividualView()
        self.individual.followed.connect(self.follow)
        self.individual.family_wanted.connect(self._show_family)
        self.current = None  # the ID of the individual that is selected
        self._syncing = False
        self.table.selectionModel().currentRowChanged.connect(self._picked)
        self.species.currentItemChanged.connect(
            lambda item, _: item and self._picked(self.species.currentIndex()))
        for view in (self.table, self.species):
            view.activated.connect(self._open_individual)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.overview, "Overview")
        self.tabs.addTab(self.table, "Individuals")
        self.tabs.addTab(self.species, "Species")
        self.tabs.addTab(self.individual, "Individual")
        self.tabs.addTab(self.founders, "Founders")
        self.tabs.setCurrentWidget(self.table)
        self.tabs.currentChanged.connect(lambda _: self._show_tab())
        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(self.summary)
        layout.addWidget(self.tabs)

    def open(self, project, lineage_id):
        """Show a lineage, at its newest generation. False if there is nothing to show."""
        self.project, self.lineage_id = project, lineage_id
        self._history = files.History(project, lineage_id)
        self._visited.clear()
        self._overview_last = self._founders_last = None
        self._next_poll = 0.0
        self.back.setEnabled(False)
        self.generation = None
        self.current = None
        self.info = None
        self.newest.setChecked(False)
        return self.refresh()

    def poll(self):
        """Look for generations that another program has added. False if the lineage is
        gone. Takes at most a small part of the time, however long the lineage is."""
        now = time.monotonic()
        if now < self._next_poll:
            return True
        try:
            evaluated = self.project.num_evaluated(self.lineage_id)
        except files.FileError as e:
            self.problem.emit(str(e))
            return False
        alive = evaluated == self.spin.maximum() + 1 or self.refresh()
        self._next_poll = time.monotonic() + 5 * (time.monotonic() - now)
        return alive

    def selected(self):
        """The individual that is selected, as in the generation's table."""
        return self.individuals.rows[self.individuals.row_of(self.current)]

    def refresh(self):
        """Look for new generations. Stays at the one being shown, if there is one."""
        try:
            # Also notices a lineage that was deleted or replaced by one we can't read.
            info = self.project.lineage(self.lineage_id)
            last = self.project.num_evaluated(self.lineage_id) - 1
        except files.FileError as e:
            self.problem.emit(str(e))
            return False
        if last < 0:
            self.problem.emit(f"{self.lineage_id} has no evaluated generations yet.")
            return False
        if self.info and (info["created_at"] != self.info["created_at"]
                          or last < self.spin.maximum()):
            # Another lineage with the same ID.
            return self.open(self.project, self.lineage_id)
        self.info = info
        self.title.setText(f"{self.project.name} / {self.lineage_id}"
                           + (f" – {info['name']}" if info["name"] else ""))
        self.title.setToolTip(info["notes"])
        self.tabs.setTabVisible(self.tabs.indexOf(self.founders), bool(info["founders"]))
        if self.generation is None or self.newest.isChecked():
            wanted = last
        else:
            wanted = self.generation["number"]
        self.spin.blockSignals(True)
        self.spin.setRange(0, last)
        self.spin.blockSignals(False)
        self.of.setText(f"of 0–{last}")
        if self.generation is None or wanted != self.generation["number"]:
            return self.show_generation(wanted)
        self._show_tab()
        return True

    def show_generation(self, wanted, individual=None):
        """Show a generation, and select an individual in it."""
        try:
            generation = self.project.generation(self.lineage_id, wanted)
            trimmed = self.project.is_trimmed(self.lineage_id, wanted)
            for i in generation["individuals"]:
                i["born"] = self._history.born(i["id"], wanted)
                if i["born"] is None:
                    raise files.FileError(f"generation {wanted}: individual {i['id']} has an ID "
                                          "that was not given out yet")
        except files.FileError as e:
            self.problem.emit(str(e))
            if self.generation:
                self._set_spin(self.generation["number"])
            return False
        self.generation, self.trimmed = generation, trimmed
        self._set_spin(wanted)
        s = generation["summary"]
        self.summary.setText(
            f"Best fitness {number(s['best_fitness'])} "
            f"(<a href='{s['best_id']}'>{s['best_id']}</a>) · mean {number(s['mean_fitness'])} · "
            f"{len(generation['individuals'])} individuals · {s['num_species']} species"
            + (" · trimmed: its networks are not saved" if self.trimmed else ""))
        self._syncing = True  # filling the views is not picking an individual
        self.individuals.show(generation)
        self._show_species(generation)
        self._syncing = False
        self.table.resizeColumnsToContents()
        for column in range(self.species.columnCount()):
            self.species.resizeColumnToContents(column)
        self._shown = None
        for candidate in (individual, self.current, s["best_id"]):
            if candidate is not None and self.select(candidate):
                break
        return True

    def _set_spin(self, value):
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        self.spin.blockSignals(False)

    def _show_species(self, generation):
        """One group per species: the highest share first; on a tie, the oldest."""
        self.species.clear()
        shown = generation["number"]
        for s in sorted(generation["species"], key=lambda s: -s["share"]):
            size = len(s["members"])
            header = QTreeWidgetItem([(
                f"Species {s['id']} · {size} member{'' if size == 1 else 's'} · "
                f"mean {number(s['mean_fitness'])} · best ever {number(s['best_fitness'])} · "
                f"share {s['share']:.3f} · {s['offspring']} offspring · "
                f"since generation {s['created_generation']} · "
                f"last improved in {s['last_improved_generation']}")])
            header.setToolTip(0, "Share: the average rank of its members, from 0 to 1. It decides "
                                 "the number of offspring, which is 0 for a species that has not "
                                 "improved for too long.")
            header.setData(0, Qt.ItemDataRole.UserRole, str(s["id"]))
            for i in best_first(generation["individuals"][m] for m in s["members"]):
                row = QTreeWidgetItem(header)
                for column in range(len(IndividualTable.COLUMNS)):
                    for role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole, LINKS,
                                 INDIVIDUAL):
                        value = cell(i, shown, column, role)
                        # The group already says which species it is.
                        if value is not None and not (role == LINKS
                                                      and column == IndividualTable.SPECIES):
                            row.setData(column, role, value)
            self.species.addTopLevelItem(header)
            header.setFirstColumnSpanned(True)
            header.setExpanded(True)

    def select(self, individual):
        """Make an individual of this generation the current one, in every view."""
        row = self.individuals.row_of(individual)
        if row is None:
            return False
        self.current = individual
        self._syncing = True
        self.table.selectRow(row)
        self.table.scrollTo(self.individuals.index(row, 0))
        for item in self._groups():
            for k in range(item.childCount()):
                if item.child(k).data(0, INDIVIDUAL) == str(individual):
                    item.setExpanded(True)
                    self.species.setCurrentItem(item.child(k))
        self._syncing = False
        self._show_tab()
        return True

    def _picked(self, index, _=None):
        picked = index.data(INDIVIDUAL)
        if picked is not None and not self._syncing:
            self.select(int(picked))

    def _open_individual(self, index):
        if index.data(INDIVIDUAL) is not None:
            self.tabs.setCurrentWidget(self.individual)

    def _show_tab(self):
        """Fill the tab being shown, if reading it was put off until now."""
        tab = self.tabs.currentWidget()
        try:
            if tab is self.individual and self.current is not None \
                    and self._shown != self.current:
                row = self.individuals.rows[self.individuals.row_of(self.current)]
                try:
                    genome = self.project.genome(self.lineage_id, self.generation["number"],
                                                 row["position"])
                except files.Trimmed:
                    genome = None
                self._shown = self.current
                self.individual.show_individual(row, genome)
            elif tab is self.overview and self._overview_last != self.spin.maximum():
                last = self.spin.maximum()
                with busy():
                    digests = [self._history.digest(g) for g in range(last + 1)]
                self.overview.show_history(digests)
                self._overview_last = last
            elif tab is self.founders and self._founders_last != self.spin.maximum():
                last, founders = self.spin.maximum(), self.info["founders"]
                with busy():
                    shares = self._history.founder_shares(len(founders), last)
                    first = self.project.generation(self.lineage_id, 0)["individuals"]
                fitness = {i["id"]: i["fitness"] for i in first}
                self.founders.show_founders(founders, fitness, shares)
                self._founders_last = last
        except (files.FileError, KeyError) as e:
            self.problem.emit(f"Can't show this: {e}")

    def _show_family(self):
        last = self.spin.maximum()
        try:
            with busy():
                self.individual.show_family(self._history.ancestry(self.current, last),
                                            self._history.descendants(self.current, last))
        except (files.FileError, KeyError) as e:
            self.problem.emit(f"Can't show the family: {e}")

    def _chart_clicked(self, generation):
        self._go(generation, None)
        self.tabs.setCurrentWidget(self.table)

    def _groups(self):
        return [self.species.topLevelItem(k) for k in range(self.species.topLevelItemCount())]

    def follow(self, target):
        """Go where a link points."""
        kind, wanted, *generation = target
        if kind == "species":
            for item in self._groups():
                if item.data(0, Qt.ItemDataRole.UserRole) == str(wanted):
                    self.tabs.setCurrentWidget(self.species)
                    self.species.setCurrentItem(item)
                    self.species.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtTop)
        else:
            self._go(generation[0], wanted)

    def find(self, individual):
        """Go to an individual: in this generation if it is there, otherwise where it was
        born."""
        if self.select(individual):
            return
        try:
            born = self._history.born(individual, self.spin.maximum())
        except files.FileError as e:
            self.problem.emit(str(e))
            return
        if born is None:
            self.problem.emit(f"There is no individual {individual} in this lineage.")
        else:
            self._go(born, individual)

    def _go(self, generation, individual):
        here = (self.generation["number"], self.current)
        if self.show_generation(generation, individual):
            self._visited.append(here)
            self.back.setEnabled(True)

    def go_back(self):
        if self._visited:
            self.show_generation(*self._visited.pop())
        self.back.setEnabled(bool(self._visited))
