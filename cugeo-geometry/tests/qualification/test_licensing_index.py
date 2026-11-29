# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks that the root LICENSING.md has one row for each tracked license, notice, copying and third-party file.

A tracked file needs a row when its name contains LICENSE, NOTICE, COPYING or THIRD_PARTY, or when it sits below a
`third_party` directory. The table under "License and notice files" has the header `Directory | License | Path |
Covers`; a row's Path cell is a backticked path that its link repeats, and its Directory cell is that path's
directory, `.` for the root. A file without a row, a row without a tracked file, a duplicate row, a row with an
empty cell, a table with no rows and a repository with no such file all fail.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

REPOSITORY = Path(__file__).resolve().parents[3]
INDEX = "LICENSING.md"
SECTION = "## License and notice files"
HEADER = ["Directory", "License", "Path", "Covers"]
NEEDS_ROW = re.compile(r"(^|/)third_party/|(license|licence|notice|copying|third_party)[^/]*$", re.IGNORECASE)
PATH_CELL = re.compile(r"\[`([^`]+)`\]\(([^)]+)\)")
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def tracked(root: Path) -> list[str]:
    listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True,
                            text=True).stdout
    return [name for name in listed.split("\0") if name]


def rows(root: Path) -> tuple[list[list[str]], list[str]]:
    """The table's rows as cell lists, and the problems with how the table is written."""
    lines = (root / INDEX).read_text().splitlines()
    if SECTION not in lines:
        return [], [f"{INDEX} has no section {SECTION!r}"]
    table = []
    for line in lines[lines.index(SECTION) + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            table.append([cell.strip() for cell in line.strip().strip("|").split(" | ")])
    if len(table) < 3 or table[0] != HEADER:
        return [], [f"{INDEX} table must have the header {' | '.join(HEADER)} and at least one row"]
    return table[2:], []


def problems(root: Path) -> list[str]:
    table, found = rows(root)
    listed: dict[str, int] = {}
    for cells in table:
        if len(cells) != len(HEADER) or not all(cells):
            found.append(f"malformed row: {' | '.join(cells)}")
            continue
        directory, _license, path_cell, _covers = cells
        match = PATH_CELL.fullmatch(path_cell)
        if match is None or match.group(1) != match.group(2):
            found.append(f"path cell is not [`path`](path): {path_cell}")
            continue
        path = match.group(1)
        listed[path] = listed.get(path, 0) + 1
        if directory.strip("`") != (os.path.dirname(path) or "."):
            found.append(f"directory {directory} is not the directory of {path}")
    needed = {name for name in tracked(root) if NEEDS_ROW.search(name)}
    if not needed:
        found.append("no tracked license, notice, copying or third-party file: nothing was compared")
    found += [f"no {INDEX} row: {path}" for path in sorted(needed - listed.keys())]
    found += [f"{INDEX} row has no tracked file: {path}" for path in sorted(listed.keys() - needed)]
    found += [f"{INDEX} lists twice: {path}" for path, count in sorted(listed.items()) if count > 1]
    return found


class LicensingIndexTests(unittest.TestCase):
    def test_every_license_and_notice_file_has_a_row(self) -> None:
        self.assertEqual(problems(REPOSITORY), [])

    def test_readme_links_the_index(self) -> None:
        self.assertIn(f"]({INDEX})", (REPOSITORY / "README.md").read_text())


class CheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.git("init", "-q")
        self.write("LICENSE", "text\n")
        self.write("pkg/NOTICE", "text\n")
        self.write(INDEX, "\n".join([
            "# Licensing", "", SECTION, "", "| " + " | ".join(HEADER) + " |", "| --- | --- | --- | --- |",
            "| `.` | Apache-2.0 | [`LICENSE`](LICENSE) | all |",
            "| `pkg` | Apache-2.0 | [`pkg/NOTICE`](pkg/NOTICE) | pkg |", "", "## Test data", ""]))
        self.git("add", "-A")
        self.assertEqual(problems(self.root), [])

    def git(self, *arguments: str) -> None:
        subprocess.run(["git", "-C", str(self.root), *arguments], check=True, capture_output=True,
                       env={**os.environ, **GIT_ENV})

    def write(self, name: str, text: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_an_added_file_without_a_row_fails(self) -> None:
        for name in ("sub/LICENSE", "sub/COPYING", "sub/THIRD_PARTY_NOTICES.md", "third_party/x/README.md"):
            with self.subTest(name=name):
                self.write(name, "text\n")
                self.git("add", name)
                self.assertEqual(problems(self.root), [f"no {INDEX} row: {name}"])
                self.git("rm", "-qf", name)

    def test_a_removed_file_keeps_its_row_and_fails(self) -> None:
        self.git("rm", "-qf", "pkg/NOTICE")
        self.assertEqual(problems(self.root), [f"{INDEX} row has no tracked file: pkg/NOTICE"])

    def test_a_wrong_directory_and_a_duplicate_row_fail(self) -> None:
        text = (self.root / INDEX).read_text()
        self.write(INDEX, text.replace("| `pkg` |", "| `other` |"))
        self.assertEqual(problems(self.root), ["directory `other` is not the directory of pkg/NOTICE"])
        self.write(INDEX, text.replace("| `pkg` | Apache-2.0 | [`pkg/NOTICE`](pkg/NOTICE) | pkg |",
                                       "| `pkg` | Apache-2.0 | [`pkg/NOTICE`](pkg/NOTICE) | pkg |\n"
                                       "| `pkg` | MIT | [`pkg/NOTICE`](pkg/NOTICE) | again |"))
        self.assertEqual(problems(self.root), [f"{INDEX} lists twice: pkg/NOTICE"])

    def test_an_empty_cell_a_missing_section_and_an_empty_table_fail(self) -> None:
        text = (self.root / INDEX).read_text()
        self.write(INDEX, text.replace("| Apache-2.0 | [`pkg/NOTICE`]", "|  | [`pkg/NOTICE`]"))
        self.assertTrue(any("malformed row" in found for found in problems(self.root)))
        self.write(INDEX, text.replace(SECTION, "## Other"))
        self.assertTrue(any("no section" in found for found in problems(self.root)))
        self.write(INDEX, "\n".join(line for line in text.splitlines() if not line.startswith("| `")) + "\n")
        self.assertTrue(any("at least one row" in found for found in problems(self.root)))

    def test_a_repository_with_no_such_file_fails(self) -> None:
        self.git("rm", "-qf", "LICENSE", "pkg/NOTICE")
        self.assertIn("no tracked license, notice, copying or third-party file: nothing was compared",
                      problems(self.root))


if __name__ == "__main__":
    unittest.main()
