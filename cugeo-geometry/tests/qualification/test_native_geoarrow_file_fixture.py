# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier checks of tools/native_geoarrow_file_fixture.py: `generate` rewrites exactly the stored
files, refuses a corrupted capture, identity or capture SQL before it writes, and `check` refuses each
changed stored file. Needs pyarrow: run with `uv run --group test`."""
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
import native_geoarrow_file_fixture as tool  # noqa: E402


class NativeGeoArrowFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "fixture"
        shutil.copytree(tool.HERE, self.root)
        self.original = self.snapshot()
        self.assertTrue(self.original)

    def snapshot(self) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in sorted(self.root.iterdir())}

    def run_mode(self, mode: str) -> None:
        with mock.patch.object(tool, "HERE", self.root), mock.patch.object(sys, "argv", ["tool", mode]), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tool.main(), 0)

    def test_the_stored_fixture_passes_and_check_changes_nothing(self) -> None:
        self.run_mode("check")
        self.assertEqual(self.snapshot(), self.original)

    def test_generate_restores_every_stored_file_and_is_idempotent(self) -> None:
        for name in self.original:
            if name not in ("mixed-spatial.tsv", "manifest.json"):
                (self.root / name).unlink()
        (self.root / "coordinate-mirror.inc").write_text("stale\n")
        for _ in range(2):
            self.run_mode("generate")
            self.assertEqual(self.snapshot(), self.original)
            self.run_mode("check")

    def test_generate_rewrites_what_the_generator_renders_and_keeps_the_stored_capture(self) -> None:
        with mock.patch.object(tool, "SPDX_HEADER", [*tool.SPDX_HEADER, "// regenerated"]):
            self.run_mode("generate")
        self.assertNotEqual((self.root / "coordinate-mirror.inc").read_bytes(), self.original["coordinate-mirror.inc"])
        self.assertEqual((self.root / "mixed-spatial.tsv").read_bytes(), self.original["mixed-spatial.tsv"])

    def test_a_corrupted_capture_identity_or_capture_sql_is_refused_before_any_write(self) -> None:
        answer = self.root / "mixed-spatial.tsv"
        answer.write_bytes(self.original[answer.name].replace(b"near-a", b"near-z", 1))
        corrupted = self.snapshot()
        with self.assertRaisesRegex(ValueError, "stored files: mixed-spatial.tsv differs"):
            self.run_mode("generate")
        self.assertEqual(self.snapshot(), corrupted)
        answer.write_bytes(self.original[answer.name])

        manifest = self.root / "manifest.json"
        invalid = json.loads(self.original[manifest.name])
        invalid["reference"]["build"] = "invalid-image"
        manifest.write_text(json.dumps(invalid))
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "reference identity: build"):
            self.run_mode("generate")
        self.assertEqual(self.snapshot(), before)
        manifest.write_bytes(self.original[manifest.name])

        corpus = tool.corpus

        def changed_capture():
            cases = corpus()
            for name, _, _, rows in cases:
                if name == "point-XY":
                    rows[0] = {**rows[0], "ewkb": rows[0]["ewkb"][:-2] + "01"}
            return cases

        with mock.patch.object(tool, "corpus", changed_capture):
            with self.assertRaisesRegex(ValueError, "rendered files: the capture SQL differs"):
                self.run_mode("generate")
        self.assertEqual(self.snapshot(), self.original)

    def test_check_refuses_each_changed_stored_file(self) -> None:
        for name, content in self.original.items():
            with self.subTest(file=name):
                (self.root / name).write_bytes(content + b"\ncorrupt\n")
                with self.assertRaises((ValueError, SystemExit)):
                    self.run_mode("check")
                (self.root / name).write_bytes(content)
        self.run_mode("check")


if __name__ == "__main__":
    unittest.main()
