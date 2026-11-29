# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stored Boundary capture completeness and generated native records, offline."""
import contextlib
import io
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import geometry_boundary_fixture as fixture
from file_fixture_modes import local_only


class BoundaryFixtureTests(unittest.TestCase):
    def test_retained_modes_reproduce_records_and_refuse_changed_output(self):
        with local_only():
            importlib.reload(fixture)
        original = fixture.RECORDS.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / fixture.RECORDS.name
            output.write_bytes(original)

            def run(mode):
                with mock.patch.object(fixture, "RECORDS", output), \
                        mock.patch.object(sys, "argv", ["tool", mode]), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        local_only([output] if mode == "generate" else []):
                    fixture.main()

            run("check")
            for _ in range(2):
                run("generate")
                self.assertEqual(output.read_bytes(), original)
                run("check")
            output.write_bytes(original + b"\ncorrupt\n")
            with self.assertRaises(fixture.oracle.StoredOracleError):
                run("check")
            output.write_bytes(original)
            run("check")

    def test_stored_capture_and_generated_records(self):
        fixture.load_manifest()
        self.assertEqual(fixture.RECORDS.read_text(), fixture.render())

    def test_missing_changed_and_empty_answers_fail_closed(self):
        for mutation in ("missing", "empty", "drop", "duplicate", "wrong_type"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / "boundary"
                shutil.copytree(fixture.FIXTURE, target)
                path = target / "answers.jsonl"
                rows = json.loads(path.read_text())
                if mutation == "missing":
                    path.unlink()
                elif mutation == "empty":
                    path.write_text("[]")
                else:
                    if mutation == "drop":
                        rows.pop()
                    elif mutation == "duplicate":
                        rows.append(rows[0])
                    else:
                        row = next(r for r in rows if r["name"] == "point")
                        row["output_ewkb"] = "0107000020110f000000000000"
                    path.write_text(json.dumps(rows))
                with mock.patch.object(fixture, "FIXTURE", target):
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        fixture.load_manifest()
                    if mutation != "wrong_type":
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            fixture.rows()


if __name__ == "__main__":
    unittest.main()
