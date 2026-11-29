# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the point-in-polygon comparison's timing report (tools/cuspatial_comparison/report.py).

Owns: that the report tables records of one setting and refuses records of mixed settings, with records shaped as
the engine sides write them. Does not own the engine sides or the timings themselves, which need a GPU."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
grid = importlib.import_module("cuspatial_comparison.grid")
report = importlib.import_module("cuspatial_comparison.report")

CELL = "n=65536,p=64,v=8,d=uniform,h=0,ps=1"
DIGEST = "a" * 64


def record(side: str, **fields) -> dict:
    iteration = {"build_ms": 1.0, "query_ms": 2.0, "first_ms": 3.0, "pairs": 10}
    return {"record": 1, "side": side, "cell": CELL, "status": "ok", "sample": False,
            "context": {"gpu": "gpu", "driver": "1", "commit": "c", "rep": 0},
            "versions": {"lib": "1"}, "parameters": {"allocator": "pool"},
            "points_digest": DIGEST, "polygons_digest": DIGEST, "iterations": [iteration] * 3} | fields


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.out / "cells.tsv").write_text(f"family\tcell\treason\npoints\t{CELL}\ttest\n")

    def run_report(self, records: list[dict]) -> tuple[int, str, str]:
        (self.out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ["report.py", "--out", str(self.out), "--cells", str(self.out / "cells.tsv")]
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), \
                mock.patch.object(sys, "argv", argv):
            code = report.main()
        return code, stdout.getvalue(), stderr.getvalue()

    def test_records_of_one_setting_are_tabled(self) -> None:
        code, out, _ = self.run_report([record("cuspatial"), record("cugeo", parameters={}),
                                        record("cuspatial", context={"gpu": "gpu", "driver": "1", "commit": "c",
                                                                     "rep": 1})])
        self.assertEqual(code, 0)
        self.assertIn(f"| {CELL} |", out)
        self.assertIn('Parameters: {"allocator": "pool"}; {}', out)

    def test_records_of_mixed_settings_are_refused(self) -> None:
        other = {"gpu": "gpu", "driver": "1", "commit": "c", "rep": 1}
        for name, mixed in (("gpu", record("cuspatial", context=other | {"gpu": "other"})),
                            ("driver", record("cuspatial", context=other | {"driver": "2"})),
                            ("commit", record("cuspatial", context=other | {"commit": "d"})),
                            ("versions", record("cuspatial", context=other, versions={"lib": "2"})),
                            ("parameters", record("cuspatial", context=other, parameters={"allocator": "async"})),
                            ("input", record("cuspatial", context=other, points_digest="b" * 64))):
            with self.subTest(field=name):
                code, out, err = self.run_report([record("cuspatial"), record("cugeo"), mixed])
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertIn("more than one", err)
                self.assertIn(name, err)

    def test_a_side_without_ok_records_does_not_mix_settings(self) -> None:
        failed = record("cuspatial", status="out_of_memory", iterations=[], versions={}, parameters={})
        failed.pop("points_digest")
        failed.pop("polygons_digest")
        self.assertEqual(self.run_report([record("cugeo"), failed])[0], 0)


if __name__ == "__main__":
    unittest.main()
