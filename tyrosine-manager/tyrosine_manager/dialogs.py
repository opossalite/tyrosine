# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.


"""The windows for creating a lineage, naming one, and looking into a shared file."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
)

from tyrosine_manager import files
from tyrosine_manager.changes import FIXED_IN_FORKS, REQUIRED, Problem
from tyrosine_manager.config_form import ConfigForm, to_toml
from tyrosine_manager.individual_view import Playground
from tyrosine_manager.links import number
from tyrosine_manager.network import NetworkView


def _label(text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


class _SettingsDialog(QDialog):
    """Asks for the ID of a new lineage and its settings. `submit` uses them; if it raises Problem, the dialog shows why and
    stays open."""

    def __init__(self, parent, title, action):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(620, 640)
        self.lineage_id = QLineEdit()
        self.lineage_id.setPlaceholderText("What to call the new lineage, such as walker")
        self.problem = _label("")
        self.problem.hide()
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.buttons.addButton(action, QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def id_row(self):
        row = QHBoxLayout()
        row.addWidget(QLabel("ID"))
        row.addWidget(self.lineage_id, 1)
        return row

    def accept(self):
        try:
            self.submit()
        except (ValueError, Problem) as e:
            self.show_problem(e)
        else:
            super().accept()

    def show_problem(self, problem):
        self.problem.setText(f"⚠ {problem}")
        self.problem.show()


class NewLineageDialog(_SettingsDialog):
    """Also asks for a project. `create(project or new name, ID, config)` does the work."""

    def __init__(self, parent, projects, selected, config, create, intro="", minimum=None,
                 per_pick=0):
        super().__init__(parent, "New lineage", "Create")
        self._create = create
        self._picks = per_pick
        self.project = QComboBox()
        self.project.setEditable(True)
        self.project.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.project.lineEdit().setPlaceholderText("Choose a project, or type a new name")
        names = [p.name for p in projects]
        for p in projects:
            # Folders opened by hand can have the same name as another project.
            self.project.addItem(p.name if names.count(p.name) == 1 else str(p.path), p)
        paths = [p.path for p in projects]
        self.project.setCurrentIndex(paths.index(selected.path) if selected else -1)
        self.form = ConfigForm(config, minimum)
        self.form.random_seed()
        self.advice = _label("")

        load, save = QPushButton("Load settings…"), QPushButton("Save settings…")
        load.clicked.connect(self._choose_load)
        save.clicked.connect(self._choose_save)
        bottom = QHBoxLayout()
        for button in (load, save):
            button.setAutoDefault(False)
            bottom.addWidget(button)
        bottom.addWidget(self.buttons, 1)
        layout = QVBoxLayout(self)
        if intro:
            layout.addWidget(_label(intro))
        row = QHBoxLayout()
        row.addWidget(QLabel("Project"))
        row.addWidget(self.project, 1)
        layout.addLayout(row)
        layout.addLayout(self.id_row())
        layout.addWidget(self.form, 1)
        layout.addWidget(self.advice)
        layout.addWidget(self.problem)
        layout.addLayout(bottom)
        self.form.settings["population_size"].edit.textChanged.connect(self._advise)
        self._advise()

    def submit(self):
        text = self.project.currentText().strip()
        index = self.project.findText(text, Qt.MatchFlag.MatchExactly)
        project = self.project.itemData(index) if index >= 0 else text
        if index < 0 and not files.is_name(text):
            raise ValueError("Choose a project, or type a name for a new one: 1 to 64 letters, "
                             "digits, - or _.")
        self._create(project, self.lineage_id.text().strip(), self.form.config())

    def load(self, path):
        try:
            self.form.load(Path(path).read_text(encoding="utf-8"))
            self.problem.hide()
        except (OSError, ValueError) as e:
            self.show_problem(e)

    def save(self, path):
        try:
            Path(path).write_text(to_toml(self.form.config()), encoding="utf-8")
            self.problem.hide()
        except (OSError, ValueError) as e:
            self.show_problem(e)

    def _advise(self):
        """Fewer than 6 per pick is allowed, but not a good start."""
        text = self.form.settings["population_size"].edit.text()
        few = self._picks and text.isdecimal() and int(text) < 6 * self._picks
        self.advice.setText("With fewer than 6 individuals for each pick, even a good network "
                            "can be lost in the first generation." if few else "")
        self.advice.setVisible(bool(few))

    def _choose_load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load settings", "", "Settings (*.toml)")
        if path:
            self.load(path)

    def _choose_save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save settings", "lineage.toml",
                                              "Settings (*.toml)")
        if path:
            self.save(path)


class ForkDialog(_SettingsDialog):
    """`fork(ID, config)` does the work."""

    def __init__(self, parent, lineage_id, generation, config, fork):
        super().__init__(parent, f"Fork {lineage_id}", "Fork")
        self._fork = fork
        lowest = {name: config[name] for name in REQUIRED}
        self.form = ConfigForm(config, {**lowest, "population_size": 1}, FIXED_IN_FORKS)
        layout = QVBoxLayout(self)
        layout.addWidget(_label(
            f"Create a new lineage that continues after generation {generation} of {lineage_id}. "
            "You can change how it evolves from there on. New inputs and outputs come after the "
            "existing ones, and evolution connects them over time."))
        layout.addLayout(self.id_row())
        layout.addWidget(self.form, 1)
        layout.addWidget(self.problem)
        layout.addWidget(self.buttons)

    def submit(self):
        self._fork(self.lineage_id.text().strip(), self.form.config())


class LabelDialog(QDialog):
    """Asks for the name and notes of a lineage."""

    def __init__(self, parent, summary):
        super().__init__(parent)
        self.setWindowTitle(f"Name and notes of {summary['id']}")
        self.name = QLineEdit(summary["name"])
        self.notes = QPlainTextEdit(summary["notes"])
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        for widget in (QLabel("Name"), self.name, QLabel("Notes"), self.notes, buttons):
            layout.addWidget(widget)


class SharedDialog(QDialog):
    """Shows what is in a shared file. Accepted when a lineage should be made from it."""

    def __init__(self, parent, name, config, individuals):
        super().__init__(parent)
        self.setWindowTitle(name)
        self.resize(960, 600)
        self.individuals = individuals
        first = individuals[0][0]
        what = (f"Individual {first['individual']}" if len(individuals) == 1
                else f"{len(individuals)} individuals")
        self.info = _label(
            f"{what} from generation {first['generation']} of lineage {first['lineage']}. "
            f"{config['num_inputs']} inputs, {config['num_outputs']} outputs. "
            "Ask the person who shared it what the inputs and outputs mean.\nThe fitness is what "
            "it had there. Nothing is saved until you start a lineage from it.")
        self.list = QListWidget()
        order = sorted(range(len(individuals)),
                       key=lambda k: files.sort_key(individuals[k][0]["fitness"]), reverse=True)
        for k in order:
            founder = individuals[k][0]
            item = QListWidgetItem(f"{founder['individual']} · fitness "
                                   f"{number(founder['fitness'])}")
            item.setData(Qt.ItemDataRole.UserRole, k)
            self.list.addItem(item)
        self.drawing, self.playground = NetworkView(), Playground()
        self.list.currentItemChanged.connect(lambda item, _: self._show(item))
        splitter = QSplitter()
        for widget, size in ((self.list, 200), (self.drawing, 460), (self.playground, 300)):
            splitter.addWidget(widget)
            splitter.setStretchFactor(splitter.count() - 1, int(widget is self.drawing))
        splitter.setSizes([200, 460, 300])
        self.list.setVisible(len(individuals) > 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.addButton("Start a lineage from this…", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.info)
        layout.addWidget(splitter, 1)
        layout.addWidget(buttons)
        self.list.setCurrentRow(0)

    def _show(self, item):
        genome = self.individuals[item.data(Qt.ItemDataRole.UserRole)][1]
        self.drawing.show_genome(genome)
        self.playground.show_genome(genome)
