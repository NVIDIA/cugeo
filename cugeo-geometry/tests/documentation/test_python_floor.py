# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/python_floor.py, the check that the tracked Python files parse on the interpreter `requires-python`
declares as the floor, on a fixture git repository and on this project."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/python_floor.py"
sys.path.insert(0, str(ROOT / "tools"))
import python_floor  # noqa: E402
LATER_ONLY = 'null = "x"\nprint(f"{\'\\\\N\' if null is None else null}")\n'


def project(floor: str) -> str:
    return f'[project]\nname = "fixture"\nrequires-python = "{floor}"\n'


class PythonFloorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.write("pyproject.toml", project(">=3.10"))
        self.write("tools/ok.py", "print('ok')\n")

    def write(self, relative: str, text: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)

    def check(self, root: Path | None = None) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(TOOL), "--root", str(root or self.root)], capture_output=True,
                              text=True, timeout=600)

    def test_a_clean_tree_passes_on_the_floor(self) -> None:
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("parse on Python 3.10", done.stdout)

    def test_a_form_only_a_later_release_accepts_fails(self) -> None:
        self.write("tools/later.py", LATER_ONLY)
        done = self.check()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("tools/later.py: does not parse on Python 3.10", done.stdout)
        self.assertNotIn("tools/ok.py", done.stdout)

    def test_the_floor_is_the_one_the_file_declares(self) -> None:
        self.write("tools/later.py", LATER_ONLY)
        self.write("pyproject.toml", project(">=3.12,<4"))
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("parse on Python 3.12", done.stdout)

    def test_an_untracked_file_is_not_read(self) -> None:
        (self.root / "tools/later.py").write_text(LATER_ONLY)
        self.assertEqual(self.check().returncode, 0)

    def test_a_floor_that_cannot_be_established_is_an_error(self) -> None:
        for name, text in (("no setting", '[project]\nname = "fixture"\n'),
                           ("another table", '[tool.x]\nrequires-python = ">=3.10"\n[project]\nname = "x"\n'),
                           ("no lower bound", project("<4")),
                           ("two lower bounds", project(">=3.9,>=3.10")),
                           ("an exact version", project("==3.10"))):
            with self.subTest(name):
                self.write("pyproject.toml", text)
                done = self.check()
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn("python-floor:", done.stderr)

    def test_a_missing_pyproject_is_an_error(self) -> None:
        subprocess.run(["git", "-C", str(self.root), "rm", "-q", "-f", "pyproject.toml"], check=True)
        self.assertEqual(self.check().returncode, 2)

    def test_a_root_that_tracks_no_python_file_is_an_error(self) -> None:
        subprocess.run(["git", "-C", str(self.root), "rm", "-q", "-f", "tools/ok.py"], check=True)
        done = self.check()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("tracks no Python file", done.stderr)

    def test_a_floor_without_an_interpreter_is_an_error(self) -> None:
        self.write("pyproject.toml", project(">=2.0"))
        done = self.check()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertNotIn("parse on", done.stdout)

    def test_a_tracked_file_missing_from_the_tree_is_a_finding(self) -> None:
        (self.root / "tools/ok.py").unlink()
        done = self.check()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("tools/ok.py", done.stdout)


class ProjectTests(unittest.TestCase):
    def test_every_tracked_python_file_of_the_project_parses_on_its_floor(self) -> None:
        done = subprocess.run([sys.executable, str(TOOL)], capture_output=True, text=True, timeout=600)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn(f"parse on Python {python_floor.floor_of(ROOT)}", done.stdout)


if __name__ == "__main__":
    unittest.main()
