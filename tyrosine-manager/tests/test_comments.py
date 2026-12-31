# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests of lineage_comments.txt. They need no server."""

import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401  (finds the client, and needs no display)
from tyrosine_manager import comments


class CommentsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.project = Path(folder.name)
        self.file = self.project / comments.NAME

    def test_write_and_read(self):
        self.assertEqual(comments.read(self.project), {})
        comments.write(self.project, "000001")  # nothing to say
        self.assertFalse(self.file.exists())
        entries = {"000001": ("fast walker", "from\nthe café\n\n  indented\n000009: no entry"),
                   "000002": ("", "only notes"), "000010": ("only a name: yes", "")}
        for i, (name, notes) in entries.items():
            comments.write(self.project, i, name, notes)
        self.assertEqual(comments.read(self.project), entries)
        self.assertIn("\n000001: fast walker\n    from\n    the café\n",
                      self.file.read_text(encoding="utf-8"))
        comments.write(self.project, "000001", " two\nlines ", "\n")
        comments.write(self.project, "000002")
        self.assertEqual(comments.read(self.project),
                         {"000001": ("two lines", ""), "000010": entries["000010"]})
        self.assertEqual([p.name for p in self.project.iterdir()], [comments.NAME])

    def test_named_lineages(self):
        folder = self.project / "lineages" / "walker"
        folder.mkdir(parents=True)
        self.file.write_text("000001: first\nGoal: walk\nwalker: fast\n", encoding="utf-8")
        self.assertEqual(comments.read(self.project),
                         {"000001": ("first", "Goal: walk"), "walker": ("fast", "")})
        comments.write(self.project, "walker", "faster", "Goal: run")
        comments.write(self.project, "walker", "fastest", "Goal: run")
        self.assertEqual(comments.read(self.project)["walker"], ("fastest", "Goal: run"))
        folder.rmdir()  # a deleted lineage: the manager removes its comment afterwards
        comments.write(self.project, "walker")
        self.assertEqual(self.file.read_text(encoding="utf-8"), "000001: first\nGoal: walk\n")

    def test_what_people_wrote_stays(self):
        text = ("My walkers\n\n# good ones\n000003:third\n\ttabs\nnot indented\n\n"
                "# bad ones\n000001: first\n  note\n\n000002: second\n")
        self.file.write_text("\ufeff" + text.replace("\n", "\r\n"), encoding="utf-8", newline="")
        self.assertEqual(comments.read(self.project), {
            "000003": ("third", "\ttabs\nnot indented"), "000001": ("first", "note"),
            "000002": ("second", "")})
        comments.write(self.project, "000001", "changed", "a\nb")
        text = text.replace("000001: first\n  note\n", "000001: changed\n    a\n    b\n")
        self.assertEqual(self.file.read_text(encoding="utf-8"), text)
        comments.write(self.project, "000002")
        self.assertEqual(self.file.read_text(encoding="utf-8"),
                         text.replace("\n000002: second\n", ""))

    def test_not_text(self):
        self.file.write_bytes(b"\xff\xfe\x00")
        with self.assertRaises(UnicodeError):
            comments.write(self.project, "000001", "a")
        self.assertEqual(self.file.read_bytes(), b"\xff\xfe\x00")


if __name__ == "__main__":
    unittest.main()
