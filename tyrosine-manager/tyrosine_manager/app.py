# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The window: projects on the left; on the right, the lineages of the selected project, or
the lineage that was opened."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from tyrosine_manager import changes, comments, files
from tyrosine_manager.basket import Basket, Pick, describe
from tyrosine_manager.changes import Problem
from tyrosine_manager.dialogs import ForkDialog, LabelDialog, NewLineageDialog, SharedDialog
from tyrosine_manager.lineage_page import IndividualTable, LineagePage, busy
from tyrosine_manager.links import number

_NO_PARENT = QModelIndex()
_SHARED = "Shared networks (*.tyrosine)"
_LARGEST_FILE = 256 * 2**20  # shared files are at most a few MB


def _origin(summary):
    """Where a lineage comes from; None if from random networks."""
    fork, founders = summary["forked_from"], summary["founders"]
    if fork:
        deleted = " (deleted)" if summary.get("source_deleted") else ""
        changed = any(e["before"] == fork["generation"] for e in summary["earlier_configs"])
        return (f"Fork of {fork['lineage']}{deleted}, generation {fork['generation']}"
                f"{', other settings' if changed else ''}")
    if founders:
        several = f"{len(founders)} individual{'' if len(founders) == 1 else 's'}"
        return f"{several}{'' if founders[0]['project'] else ' from a file'}"
    return None


def _mark_deleted_sources(rows):
    """IDs can be used again. So a fork's source is gone if there is no lineage with its ID,
    or only one that was created after the fork."""
    created = {i: s and s["created_at"] for i, s, _ in rows}
    for _, summary, _ in rows:
        if summary and summary["forked_from"]:
            source = summary["forked_from"]["lineage"]
            forked = summary["created_at"]
            summary["source_deleted"] = source not in created or bool(
                forked and created[source] and created[source] > forked)


def _date(seconds):
    return datetime.fromtimestamp(seconds).strftime("%Y-%m-%d %H:%M")


class LineageTable(QAbstractTableModel):
    """The lineages of a project: rows of `Project.lineages`."""

    # Title, the value to sort by, and how to show it.
    COLUMNS = (
        ("ID", lambda s: s["id"], str),
        ("Name", lambda s: s["name"] or None, str),
        ("Generations", lambda s: s["num_evaluated"], str),
        ("Best fitness", lambda s: s["best_fitness"], number),
        ("Inputs", lambda s: s["config"]["num_inputs"], str),
        ("Outputs", lambda s: s["config"]["num_outputs"], str),
        ("Population", lambda s: s["config"]["population_size"], str),
        ("Seed", lambda s: s["config"]["seed"], str),
        ("Started from", _origin, str),
        ("Created", lambda s: s["created_at"], _date),
    )

    def __init__(self):
        super().__init__()
        self.rows = []
        self._sorting = (0, Qt.SortOrder.AscendingOrder)

    def show(self, rows):
        self.beginResetModel()
        self.rows = rows
        self._sort()
        self.endResetModel()

    def rowCount(self, parent=_NO_PARENT):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=_NO_PARENT):
        return 0 if parent.isValid() else len(self.COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.COLUMNS[section][0]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        lineage_id, summary, error = self.rows[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            if summary is None:
                return {0: lineage_id, 2: "can't be read"}.get(index.column(), "")
            # Always text: a seed can be larger than Qt's integers.
            _, value, show = self.COLUMNS[index.column()]
            shown = value(summary)
            return "" if shown is None else show(shown)
        if role == Qt.ItemDataRole.ToolTipRole:
            return str(error) if error else summary["notes"] or None
        return None

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        self._sorting = (column, order)
        self.layoutAboutToBeChanged.emit()
        self._sort()
        self.layoutChanged.emit()

    def _sort(self):
        """Rows without a value come last in both directions."""
        column, order = self._sorting
        if column == 0:  # every row has an ID, even if the lineage can't be read
            self.rows = sorted(self.rows, key=lambda r: r[0],
                               reverse=order == Qt.SortOrder.DescendingOrder)
            return
        value = self.COLUMNS[column][1]

        has_value = [r for r in self.rows if r[1] is not None and value(r[1]) is not None]
        others = [r for r in self.rows if r[1] is None or value(r[1]) is None]
        has_value.sort(key=lambda r: value(r[1]), reverse=order == Qt.SortOrder.DescendingOrder)
        self.rows = has_value + others


class Window(QMainWindow):
    def __init__(self, root):
        super().__init__()
        self.root = Path(root) if root else None
        self.opened = []  # project folders opened by hand, outside the root
        self.resize(1200, 700)
        self.setAcceptDrops(True)

        self.projects = QListWidget()
        self.projects.currentItemChanged.connect(lambda *_: self.show_lineages())
        self.lineages = LineageTable()
        self.table = QTableView()
        self.table.setModel(self.lineages)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.message = QLabel()
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setWordWrap(True)
        self.content = QStackedWidget()
        buttons = QHBoxLayout()
        self.actions_for_one = []
        for text, action in (("New lineage…", self.new_lineage), ("Open", self._open_selected),
                             ("Name and notes…", self.edit_label), ("Trim…", self.trim),
                             ("Delete…", self.delete)):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, action=action: action())
            buttons.addWidget(button)
            if action != self.new_lineage:
                self.actions_for_one.append(button)
        buttons.addStretch()
        lists = QStackedWidget()
        lists.addWidget(self.table)
        lists.addWidget(self.message)
        self.lists = lists
        self.list_page = QWidget()
        layout = QVBoxLayout(self.list_page)
        layout.addLayout(buttons)
        layout.addWidget(lists, 1)
        self.content.addWidget(self.list_page)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._enable())
        self.page = LineagePage()
        self.page.closed.connect(self.show_lineages)
        self.page.problem.connect(lambda text: self.statusBar().showMessage(text, 10_000))
        self.page.picked.connect(self.pick)
        self.page.shared.connect(self.share)
        self.page.forked.connect(self.fork)
        self.content.addWidget(self.page)
        self.table.activated.connect(lambda index: self.open_lineage(index.row()))

        self.basket = Basket()
        self.basket.wanted.connect(self.new_from_basket)
        side = QSplitter(Qt.Orientation.Vertical)
        side.addWidget(self.projects)
        side.addWidget(self.basket)
        splitter = QSplitter()
        splitter.addWidget(side)
        splitter.addWidget(self.content)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([230, 970])
        self.setCentralWidget(splitter)

        menu = self.menuBar().addMenu("&File")
        for text, shortcut, action in (
            ("&Open project folder…", QKeySequence.StandardKey.Open, self.choose_folder),
            ("Open &shared file…", None, self.choose_shared),
            ("&Refresh", QKeySequence.StandardKey.Refresh, self.refresh),
            ("&Quit", QKeySequence.StandardKey.Quit, self.close),
        ):
            item = QAction(text, self)
            if shortcut is not None:
                item.setShortcut(shortcut)
            item.triggered.connect(lambda _=False, action=action: action())
            menu.addAction(item)
        position = QAction("&Position column", self, checkable=True, checked=True)
        position.toggled.connect(self.show_position)
        self.menuBar().addMenu("&View").addAction(position)
        self._seen = None
        self.refresh()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.poll)
        self._timer.start(1000)

    def project(self):
        """The selected project, or None."""
        item = self.projects.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def refresh(self):
        """Read everything from disk again, keeping the selected project."""
        selected = self.project()
        try:
            found = files.projects(self.root) if self.root else []
        except files.FileError as e:
            found = []
            self.statusBar().showMessage(str(e))
        paths = {p.path for p in found}
        found += [p for p in self.opened if p.path not in paths]
        self.projects.blockSignals(True)
        self.projects.clear()
        for project in found:
            item = QListWidgetItem(project.name)
            item.setToolTip(str(project.path))
            item.setData(Qt.ItemDataRole.UserRole, project)
            self.projects.addItem(item)
            if selected and project.path == selected.path:
                self.projects.setCurrentItem(item)
        if self.projects.currentRow() < 0 and found:
            self.projects.setCurrentRow(0)
        self.projects.blockSignals(False)
        project = self.project()
        if self.content.currentWidget() is self.page and project and selected \
                and project.path == selected.path and self.page.refresh():
            return
        self.show_lineages()

    def show_lineages(self):
        project = self.project()
        rows, message = [], ""
        if project is None:
            place = f" in {self.root}" if self.root else ""
            message = f"No projects{place}.\nUse File → Open project folder to open one."
        else:
            try:
                rows = project.lineages()
                _mark_deleted_sources(rows)
                message = "" if rows else f"{project.name} has no lineages yet."
            except files.FileError as e:
                message = str(e)
        selected = self.selected_id()
        self._seen = self._state(project)
        self.lineages.show(rows)
        self.select_lineage(selected)
        self.table.resizeColumnsToContents()
        self.message.setText(message)
        self.lists.setCurrentWidget(self.message if message else self.table)
        self.content.setCurrentWidget(self.list_page)
        self._enable()
        self.setWindowTitle(f"{project.name} – Tyrosine Manager" if project else "Tyrosine Manager")

    # --- Live ---

    def poll(self):
        """Show what other programs have changed."""
        if QApplication.activeModalWidget():
            return
        if self.content.currentWidget() is self.page:
            if not self.page.poll():
                self.show_lineages()
        elif self._state(self.project()) != self._seen:
            self.show_lineages()

    @staticmethod
    def _state(project):
        """Changes whenever a lineage is added, deleted, named or evolved. Quick to get:
        nothing is read."""
        state = []
        try:
            for i in project.lineage_ids() if project else ():
                folder = project.path / "lineages" / i
                for path in (folder, folder / "generations"):
                    state.append((i, path.stat().st_mtime_ns if path.exists() else None))
        except (OSError, files.FileError):
            pass
        return state

    # --- Changing things ---

    def selected_id(self):
        """The ID of the lineage selected in the list, or None."""
        rows = self.table.selectionModel().selectedRows()
        return self.lineages.rows[rows[0].row()][0] if rows else None

    def select_lineage(self, lineage_id):
        for row, (i, _, _) in enumerate(self.lineages.rows):
            if i == lineage_id:
                self.table.selectRow(row)

    def _enable(self):
        for button in self.actions_for_one:
            button.setEnabled(self.selected_id() is not None)

    def _open_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.open_lineage(rows[0].row())

    def tell(self, problem):
        QMessageBox.warning(self, "Tyrosine Manager", str(problem))

    def _known_projects(self):
        return [self.projects.item(k).data(Qt.ItemDataRole.UserRole)
                for k in range(self.projects.count())]

    def _new(self, get_config, intro="", picks=(), data=None, minimum=None):
        """Ask for settings and create a lineage."""

        def create(project, lineage_id, config):
            if isinstance(project, str):
                if not self.root:
                    raise Problem("There is no folder for new projects. Start the manager with "
                                  "--root.")
                project = files.Project(self.root / "projects" / project)
                try:
                    (project.path / "lineages").mkdir(parents=True, exist_ok=True)
                except OSError as e:
                    raise Problem(f"Can't create the project: {e}") from e
            with busy():
                changes.create(project, lineage_id, config, picks, data)
            self.refresh()
            self._select_project(project.path)
            self.show_lineages()
            self.select_lineage(lineage_id)
            self.statusBar().showMessage(
                f"Created {lineage_id} in {project.name}. Your program can open it and evolve it.",
                30_000)

        try:
            with busy():
                config = get_config()
        except Problem as e:
            self.tell(e)
            return None
        lowest = {"num_inputs": config["num_inputs"], "num_outputs": config["num_outputs"],
                  "population_size": minimum} if minimum else {"population_size": 1}
        dialog = NewLineageDialog(self, self._known_projects(), self.project(), config, create,
                                  intro, lowest, len(picks))
        dialog.open()
        return dialog

    def new_lineage(self):
        return self._new(changes.default_config)

    def new_from_basket(self):
        picks = list(self.basket.picks)
        return self._new(lambda: changes.suggest_config(picks), describe(picks), picks,
                         minimum=len(picks)) if picks else None

    def pick(self):
        page, individual = self.page, self.page.selected()
        if page.trimmed:
            self.statusBar().showMessage("This generation was trimmed, so its networks can't be "
                                         "picked.", 10_000)
            return
        config = files.config_before(page.info, page.generation["number"])
        added = self.basket.add(Pick(page.project, page.lineage_id, page.generation["number"],
                                     individual["id"], individual["fitness"],
                                     config["num_inputs"], config["num_outputs"]))
        self.statusBar().showMessage(f"{'Picked' if added else 'Already picked:'} "
                                     f"{individual['id']}", 5_000)

    def edit_label(self):
        project, lineage_id = self.project(), self.selected_id()
        try:
            dialog = LabelDialog(self, project.lineage(lineage_id))
        except files.FileError as e:
            self.tell(e)
            return None

        def save():
            try:
                comments.write(project.path, lineage_id, dialog.name.text(),
                               dialog.notes.toPlainText())
            except (OSError, UnicodeError) as e:
                self.tell(e)
            self.show_lineages()

        dialog.accepted.connect(save)
        dialog.open()
        return dialog

    def trim(self):
        """Trim the selected lineage, after asking."""
        project, lineage_id = self.project(), self.selected_id()
        box = QMessageBox(QMessageBox.Icon.Question, "Trim lineage",
                          f"Trim {lineage_id} from now on?",
                          QMessageBox.StandardButton.Cancel, self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setInformativeText(
            "This saves disk space. Only generations 0 to 9, every 10th until 100, every 100th "
            "until 1000, then every 1000th, and the last 10 keep their networks. The others keep their "
            "fitness, species and families.\n\n"
            "Nothing is lost for good: Tyrosine 0.13.2 or newer computes the networks again when "
            "a program reads them. But this app can't show them, and older versions can't read "
            "those generations. Only a fork can turn it off again.")
        yes = box.addButton("Trim", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)

        def done(_):
            if box.clickedButton() is yes:
                progress = QProgressDialog(f"Trimming {lineage_id}…", "Stop", 0, 0, self)
                progress.setWindowModality(Qt.WindowModality.WindowModal)

                def report(finished, total):
                    progress.setMaximum(total)
                    progress.setValue(finished)  # also handles clicks
                    return not progress.wasCanceled()

                try:
                    finished = changes.trim(project, lineage_id, report)
                    self.statusBar().showMessage(
                        f"Trimmed {lineage_id}." if finished else
                        f"Stopped. {lineage_id} still works; trim it again to finish.", 30_000)
                except Problem as e:
                    self.tell(e)
                finally:
                    progress.reset()
                    progress.deleteLater()
                self.show_lineages()

        box.finished.connect(done)
        box.open()
        return box

    def delete(self):
        """Delete the selected lineage, after asking."""
        project, lineage_id = self.project(), self.selected_id()
        name = next((s["name"] for i, s, _ in self.lineages.rows if i == lineage_id and s), "")
        box = QMessageBox(QMessageBox.Icon.Warning, "Delete lineage",
                          f"Delete {lineage_id}{f' ({name})' if name else ''} from {project.name}?",
                          QMessageBox.StandardButton.Cancel, self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setInformativeText("All its generations are deleted for good. Its forks, and lineages "
                               "made from its individuals, are kept.")
        yes = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)

        def done(_):
            if box.clickedButton() is yes:
                try:
                    with busy():
                        changes.delete(project, lineage_id)
                        # The ID can be used again, for a lineage this is not about.
                        comments.write(project.path, lineage_id)
                    self.basket.keep(lambda p: (p.project.path, p.lineage)
                                     != (project.path, lineage_id))
                except (Problem, OSError, UnicodeError) as e:
                    self.tell(e)
                self.show_lineages()

        box.finished.connect(done)
        box.open()
        return box

    def fork(self):
        project, lineage_id = self.page.project, self.page.lineage_id
        number_shown = self.page.generation["number"]

        def fork(fork_id, config):
            with busy():
                changes.fork(project, lineage_id, fork_id, number_shown, config)
            self.show_lineages()
            self.select_lineage(fork_id)
            self.statusBar().showMessage(f"Created {fork_id}, a fork of {lineage_id}.", 30_000)

        config = changes.fork_config(self.page.info, number_shown)
        dialog = ForkDialog(self, lineage_id, number_shown, config, fork)
        dialog.open()
        return dialog

    # --- Sharing ---

    def share(self, whole_generation):
        page = self.page
        generation = page.generation["number"]
        individual = None if whole_generation else page.current
        name = f"{page.project.name}-{page.lineage_id}-generation-{generation}"
        name += "" if whole_generation else f"-individual-{individual}"
        path, _ = QFileDialog.getSaveFileName(self, "Share", f"{name}.tyrosine", _SHARED)
        if path:
            self.share_to(path, generation, individual)

    def share_to(self, path, generation, individual=None):
        try:
            with busy():
                Path(path).write_bytes(changes.share(self.page.project, self.page.lineage_id,
                                                         generation, individual))
            self.statusBar().showMessage(
                f"Saved {path}. Also tell people what the inputs and outputs mean: that is not in "
                "the file.", 30_000)
        except (OSError, Problem) as e:
            self.tell(e)

    def choose_shared(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open shared file", "", _SHARED)
        if path:
            self.open_shared(path)

    def open_shared(self, path):
        """Show what is in a shared file, and offer to start a lineage from it."""
        try:
            with busy():
                if Path(path).stat().st_size > _LARGEST_FILE:
                    raise Problem(f"{path} is too large to be a shared file.")
                data = Path(path).read_bytes()
                config, individuals = changes.preview(data)
        except (OSError, Problem) as e:
            self.tell(e)
            return None
        dialog = SharedDialog(self, Path(path).name, config, individuals)
        intro = ("Generation 0 will be the shared generation: the same networks in the same "
                 "species, not scored yet." if len(individuals) > 1 else
                 "Generation 0 will be the shared individual and mutated copies of it, not scored "
                 "yet.")
        dialog.accepted.connect(lambda: self._new(
            lambda: changes.shared_config(data), intro, data=data, minimum=len(individuals)))
        dialog.open()
        return dialog

    def dragEnterEvent(self, event):
        if self._dropped(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = self._dropped(event)
        event.acceptProposedAction()
        # Afterwards, so that the program the file comes from does not have to wait.
        QTimer.singleShot(0, lambda: self.open_shared(path))

    @staticmethod
    def _dropped(event):
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        return next((p for p in paths if p.endswith(".tyrosine")), None)

    def closeEvent(self, event):
        self._timer.stop()
        super().closeEvent(event)

    # --- Going places ---

    def open_lineage(self, row):
        lineage_id, summary, error = self.lineages.rows[row]
        if summary is None:
            self.statusBar().showMessage(str(error), 10_000)
        elif self.page.open(self.project(), lineage_id):
            self.content.setCurrentWidget(self.page)

    def show_position(self, visible):
        for view in (self.page.table, self.page.species):
            view.setColumnHidden(IndividualTable.POSITION, not visible)

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Open project folder")
        if path and not self.open_folder(path):
            self.statusBar().showMessage(f"{path} is not a Tyrosine project", 10_000)

    def open_folder(self, path):
        """Show and select a project folder. False if it is not a project."""
        project = files.Project(Path(path).resolve())
        if not project.exists():
            return False
        if all(p.path != project.path for p in self.opened):
            self.opened.append(project)
        self.refresh()
        self._select_project(project.path)
        return True

    def _select_project(self, path):
        for row, project in enumerate(self._known_projects()):
            if project.path.resolve() == path.resolve():
                self.projects.setCurrentRow(row)
                break


def main():
    parser = argparse.ArgumentParser(prog="tyrosine-manager",
                                     description="Browse, manage and share the lineages saved by Tyrosine.")
    parser.add_argument("project", nargs="?", help="a project folder to open")
    parser.add_argument("--root", type=Path, default=files.default_root(),
                        help="the folder that holds the named projects (default: %(default)s)")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("tyrosine-manager")
    window = Window(args.root)
    window.show()
    if args.project and not window.open_folder(args.project):
        # In a window, because on Windows there is no console.
        window.tell(f"{args.project} is not a Tyrosine project.")
    return app.exec()
