# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.


"""A form with every setting of a lineage, and its TOML files.

The settings are not listed here: the form shows whatever `changes.default_config` has.
"""

import random
import tomllib

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

_TOP = {"num_inputs": "Inputs", "num_outputs": "Outputs", "population_size": "Population",
        "seed": "Seed"}
_CONNECTIVITY = ("Full", "Partial", "None")
# Settings that are off by default: the value for off, and the one to start with when on.
_OPTIONAL = {"target_species": (None, 10), "toggle_enable_rate": (0.0, 0.01)}
_TIPS = {
    "num_inputs": "Without the bias, which every network has.",
    "population_size": "The number of networks in every generation.",
    "seed": "The same seed, settings and scores always give the same evolution.",
    "compatibility_threshold": "Networks that differ by more than this are different species. "
                               "Higher means fewer species.",
    "target_species": "Changes the threshold after every generation to get about this many "
                      "species. Off: the threshold stays the same.",
    "toggle_enable_rate": "The chance for each connection to be switched off, or on again.",
    "initial_connectivity": "Whether the first networks connect every input to every output, "
                            "only some (with this chance), or none.",
    "species_stagnation_limit": "A species that does not improve for this many generations gets "
                                "no more offspring. 0: no limit.",
    "population_stagnation_limit": "If nothing improves for this many generations, only the two "
                                   "best species get offspring. 0: no limit.",
    "survival_threshold": "The part of each species, best first, that may have offspring.",
    "elitism_min_size": "Species with more members than this keep their best network unchanged.",
}


def to_toml(config):
    """The configuration as TOML, for `from_toml` to read."""
    if config["seed"] >= 2**63:
        raise ValueError("TOML files can't hold a seed of 2^63 or more.")

    def text(value):
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, dict):
            return "{ " + ", ".join(f"{k} = {text(v)}" for k, v in value.items()) + " }"
        return f'"{value}"' if isinstance(value, str) else repr(value)

    lines = [f"{name} = {text(config[name])}" for name in _TOP]
    lines += ["", "[neat]"]
    lines += [f"{name} = {text(v)}" for name, v in config["neat"].items() if v is not None]
    return "\n".join(lines) + "\n"


def from_toml(text, config):
    """The configuration in a TOML file. NEAT settings it leaves out get the value they have
    in `config`."""
    try:
        table = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"Not valid TOML: {e}") from e
    neat = table.pop("neat", {})
    if not isinstance(neat, dict):
        raise ValueError("“neat” must be a table, written as [neat].")  # noqa: TRY004
    for given, known in ((table, _TOP), (neat, config["neat"])):
        unknown = [name for name in given if name not in known]
        if unknown:
            raise ValueError(f"Unknown setting “{unknown[0]}”.")
    missing = [name for name in _TOP if name not in table]
    if missing:
        raise ValueError(f"The setting “{missing[0]}” is missing.")
    return {**table, "neat": {**config["neat"], **neat}}


class _Setting:
    """The widget for one setting; its kind follows from the default value."""

    def __init__(self, name, default):
        self.name = name
        self.default = default
        self.kind = type(default)
        self.edit = None
        if self.kind is bool:
            self.widget = self.check = QCheckBox()
        elif name == "initial_connectivity":
            self.widget = QWidget()
            self.choice, self.edit = QComboBox(), QLineEdit("0.5")
            self.choice.addItems(_CONNECTIVITY)
            self.choice.currentTextChanged.connect(
                lambda text: self.edit.setVisible(text == "Partial"))
            self.edit.hide()
            layout = QHBoxLayout(self.widget)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(self.choice)
            layout.addWidget(self.edit)
        elif name in _OPTIONAL:
            self.widget = QWidget()
            self.check, self.edit = QCheckBox(), QLineEdit()
            self.edit.setEnabled(False)
            self.check.toggled.connect(self.edit.setEnabled)
            layout = QHBoxLayout(self.widget)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(self.check)
            layout.addWidget(self.edit)
        else:
            self.widget = self.edit = QLineEdit()
        self.widget.setToolTip(_TIPS.get(name, ""))

    def set(self, value):
        if self.kind is bool:
            self.check.setChecked(bool(value))
        elif self.name == "initial_connectivity":
            partial = isinstance(value, dict)
            self.choice.setCurrentText("Partial" if partial else str(value))
            if partial:
                self.edit.setText(repr(value.get("Partial")))
        elif self.name in _OPTIONAL:
            off, suggested = _OPTIONAL[self.name]
            self.check.setChecked(value != off)
            self.edit.setText(str(suggested if value == off else value))
        else:
            self.edit.setText(str(value))

    def value(self):
        if self.kind is bool:
            return self.check.isChecked()
        if self.name == "initial_connectivity":
            choice = self.choice.currentText()
            return {"Partial": self._number(float)} if choice == "Partial" else choice
        if self.name in _OPTIONAL:
            off, suggested = _OPTIONAL[self.name]
            return self._number(type(suggested)) if self.check.isChecked() else off
        return self._number(self.kind)

    def _number(self, kind):
        text = self.edit.text().strip()
        try:
            value = kind(text)
        except ValueError:
            wanted = "a whole number" if kind is int else "a number"
            raise ValueError(f"{title(self.name)} must be {wanted}, not “{text}”.") from None
        if kind is int and not 0 <= value < 2**64:
            raise ValueError(f"{title(self.name)} must be from 0 to 2^64 − 1.")
        return value


def title(name):
    return _TOP.get(name) or name.replace("_", " ").capitalize()


class ConfigForm(QWidget):
    """`minimum` holds the lowest allowed value of some of the settings at the top."""

    def __init__(self, config, minimum=None):
        super().__init__()
        self.minimum = minimum or {}
        self.settings = {name: _Setting(name, config[name]) for name in _TOP}
        self.neat = {name: _Setting(name, value) for name, value in config["neat"].items()}
        self._defaults = config

        top = QGridLayout()
        for k, (name, setting) in enumerate(self.settings.items()):
            text = title(name)
            if self.minimum.get(name, 0) > 1:
                text += f" (at least {self.minimum[name]})"
            top.addWidget(QLabel(text), 0, k)
            top.addWidget(setting.widget, 1, k)
        dice = QPushButton("Random")
        dice.setToolTip("Choose a random seed")
        dice.clicked.connect(self.random_seed)
        top.addWidget(dice, 1, len(self.settings))

        rows = QWidget()
        form = QFormLayout(rows)
        for name, setting in self.neat.items():
            form.addRow(title(name), setting.widget)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(rows)
        group = QGroupBox("NEAT settings")
        QVBoxLayout(group).addWidget(scroll)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(group, 1)
        self.set(config)

    def set(self, config):
        for name, setting in self.settings.items():
            setting.set(config[name])
        for name, setting in self.neat.items():
            setting.set(config["neat"][name])

    def random_seed(self):
        self.settings["seed"].set(random.randrange(2**32))

    def config(self):
        """The configuration in the form. ValueError if something is not a number or below
        the minimum. `changes.check` checks the rest."""
        config = {name: s.value() for name, s in self.settings.items()}
        for name, lowest in self.minimum.items():
            if config[name] < lowest:
                raise ValueError(f"{title(name)} must be at least {lowest}.")
        return {**config, "neat": {name: s.value() for name, s in self.neat.items()}}

    def load(self, text):
        self.set(from_toml(text, self._defaults))
