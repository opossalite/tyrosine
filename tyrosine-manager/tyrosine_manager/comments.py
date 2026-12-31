# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""`lineage_comments.txt` in a project folder: what people call each lineage.

    000001: fast walker
        Learned to walk on flat ground.

An entry starts with a lineage's ID and name; the lines after it, up to the next entry, are its
notes. An ID that is not a number only counts if there is such a lineage, because notes can have
lines like "Goal: walk". People edit this file by hand, so everything but the changed entry stays as it is.
Tyrosine itself does not know the file.
"""

import os
import re
import tempfile
import textwrap

NAME = "lineage_comments.txt"
_ENTRY = re.compile(r"([A-Za-z0-9_-]{1,64}):(.*)")
_INDENT = "    "
_HEADER = """\
# What each lineage is. You can edit this file:
# the ID and name of a lineage, then its notes on indented lines.

"""


def read(project):
    """`{lineage ID: (name, notes)}`. Raises OSError, or UnicodeError if it is not text."""
    found = {}
    for lineage_id, lines in _entries(_text(project), project):
        if lineage_id:
            name = _ENTRY.match(lines[0])[2].strip()
            notes = textwrap.dedent("\n".join(lines[1:])).strip("\n").rstrip()
            found[lineage_id] = name, notes
    return found


def write(project, lineage_id, name="", notes=""):
    """Replace the entry of a lineage; without a name and notes, remove it."""
    text = _text(project)
    name, notes = " ".join(name.split()), notes.strip("\n").rstrip()
    new = []
    if name or notes:
        new = [f"{lineage_id}: {name}".rstrip(),
               *(_INDENT + line if line.strip() else "" for line in notes.split("\n") if notes)]
    entries = _entries(text, project, lineage_id)
    if new and lineage_id not in [i for i, _ in entries]:
        entries.append((lineage_id, []))
    lines = []
    for i, old in entries:
        if i == lineage_id:
            # Empty lines between entries stay.
            blank = len(old) - len("\n".join(old).rstrip().split("\n")) if old else 0
            lines += [*new, *[""] * (blank if new else 0)]
            new = []  # in case it is there twice
        else:
            lines += old
    changed = "\n".join(lines).rstrip("\n") + "\n" if lines else ""
    if changed != text:
        _replace(project / NAME, changed if text else _HEADER + changed)


def _text(project):
    try:
        return (project / NAME).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return ""


def _entries(text, project, known=None):
    """`(lineage ID, lines)` in order. What is before the first entry has the ID None, and so
    do comments: lines that start with #."""
    def starts(line):
        entry = _ENTRY.match(line)
        found = entry and entry[1]
        if found and (found.isdecimal() or found == known
                      or (project / "lineages" / found).is_dir()):
            return found
        return None

    entries = []
    for line in text.splitlines():
        lineage_id = starts(line)
        if lineage_id or line.startswith("#") or not entries:
            entries.append((lineage_id, [line]))
        else:
            entries[-1][1].append(line)
    return entries


def _replace(path, text):
    """Write a file completely or not at all."""
    handle, temporary = tempfile.mkstemp(prefix=f".{NAME}.", dir=path.parent)
    try:
        with open(handle, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
        if path.exists():
            os.chmod(temporary, path.stat().st_mode & 0o777)
        else:
            os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise
