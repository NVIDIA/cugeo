# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The geometry-equals fixture check reads files only and rejects an altered answer, input, SQL or
error record. Merge tier."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))


def files(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


class GeometryEqualsFixtureTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "geometry_equals_file_fixture", ROOT / "tools/geometry_equals_file_fixture.py")
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_check_needs_no_process_or_write(self):
        before = files(self.module.FIXTURE)
        with mock.patch.object(sys, "argv", [self.module.__file__, "check"]), \
                mock.patch("subprocess.Popen", side_effect=AssertionError("process")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.module.main()
        self.assertEqual(files(self.module.FIXTURE), before)

    def test_check_rejects_each_altered_file(self):
        def answer(root: Path):
            path = root / "pairs.tsv"
            path.write_text(path.read_text().replace("1\ttrue\n", "1\tfalse\n", 1))

        def sql(root: Path):
            path = root / "clips.sql"
            path.write_text(path.read_text().replace("4 4", "4 5"))

        def table(root: Path):
            stored = pq.read_table(root / "points.parquet")
            ids = stored.column("id").to_pylist()
            pq.write_table(stored.set_column(0, "id", pa.array([99, *ids[1:]], pa.int64())), root / "points.parquet")

        def error(root: Path):
            path = root / "manifest.json"
            manifest = json.loads(path.read_text())
            next(case for case in manifest["cases"] if case["error"])["error"]["sqlstate"] = "22023"
            path.write_text(json.dumps(manifest))

        for name, alter in {"answer": answer, "sql": sql, "table": table, "error": error}.items():
            with self.subTest(alteration=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / "geometry-equals"
                shutil.copytree(self.module.FIXTURE, root)
                alter(root)
                with mock.patch.object(self.module, "FIXTURE", root), \
                        contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    self.module.check()


if __name__ == "__main__":
    unittest.main()
