# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier checks of tools/geometry_centroid_oracle.py, which runs no reference: `check` passes on the
stored fixture and refuses a changed fixture or manifest, and `generate` rewrites a scratch copy of the
stored fixture and manifest byte for byte."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import geometry_centroid_oracle as tool  # noqa: E402


class CentroidOracleModesTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.paths = (self.root / tool.FIXTURE.name, self.root / tool.MANIFEST.name)
        for source, path in zip((tool.FIXTURE, tool.MANIFEST), self.paths):
            shutil.copyfile(source, path)
        self.stored = self.files()
        patch = mock.patch.multiple(tool, DIRECTORY=self.root, FIXTURE=self.paths[0], MANIFEST=self.paths[1])
        patch.start()
        self.addCleanup(patch.stop)

    def files(self) -> dict[Path, bytes]:
        return {path: path.read_bytes() for path in self.paths}

    def run_mode(self, mode: str) -> int:
        with mock.patch.object(sys, "argv", ["tool", mode]), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            return tool.main()

    def test_check_passes_and_generate_rewrites_the_stored_files_byte_for_byte(self) -> None:
        self.assertEqual(self.run_mode("check"), 0)
        self.assertEqual(self.run_mode("generate"), 0)
        self.assertEqual(self.files(), self.stored)
        self.assertEqual(self.run_mode("check"), 0)

    def test_check_refuses_a_changed_fixture_or_manifest(self) -> None:
        fixture, manifest = self.paths
        stored = json.loads(self.stored[manifest])
        changes = {
            "fixture row": (fixture, self.stored[fixture] + b"extra\tPOINT (0 0)\t0\t0\t0\t0\ttrue\n"),
            "capture sha256": (manifest, json.dumps({**stored, "capture_sha256": "0" * 64}).encode()),
            "postgis": (manifest, json.dumps({**stored, "reference": {**stored["reference"], "postgis": "0.0.0"}})
                        .encode()),
        }
        for name, (path, content) in changes.items():
            with self.subTest(changed=name):
                path.write_bytes(content)
                try:
                    self.assertEqual(self.run_mode("check"), 1)
                finally:
                    path.write_bytes(self.stored[path])


if __name__ == "__main__":
    unittest.main()
