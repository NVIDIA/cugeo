# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checked-in GeoParquet bbox datasets (backends/cudf/tests/fixtures/geoparquet_bbox_dataset) are
their generator's output, and expected.inc is the pyarrow oracle of the checked-in files. A changed dataset
file, a removed dataset and an oracle with a row removed are each refused.
"""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "backends/cudf/tests/fixtures/geoparquet_bbox_dataset"


def load_generator():
    spec = importlib.util.spec_from_file_location("geoparquet_bbox_dataset_generate", FIXTURE / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GeoParquetBboxDatasetFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.generate = load_generator()
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.copy = Path(scratch.name) / "fixture"
        shutil.copytree(FIXTURE, self.copy, ignore=shutil.ignore_patterns("__pycache__"))

    def test_the_checked_in_fixture_is_the_generators_output(self) -> None:
        self.assertEqual(self.generate.check(FIXTURE), [])

    def test_a_changed_dataset_file_is_refused(self) -> None:
        source = self.copy / "bbox_differs/part-0.parquet"
        shutil.copyfile(self.copy / "bbox_differs/part-1.parquet", source)
        self.assertIn("checked-in datasets differ from the generator's", self.generate.check(self.copy))

    def test_a_removed_dataset_is_refused(self) -> None:
        shutil.rmtree(self.copy / "crs_differs")
        problems = self.generate.check(self.copy)
        self.assertIn("checked-in datasets differ from the generator's", problems)
        self.assertIn("expected.inc is not the oracle of the checked-in files", problems)

    def test_an_oracle_with_a_row_removed_is_refused(self) -> None:
        oracle = self.copy / "expected.inc"
        lines = oracle.read_text().splitlines(keepends=True)
        row = next(index for index, line in enumerate(lines) if line.startswith("    {2, "))
        oracle.write_text("".join(lines[:row] + lines[row + 1:]))
        self.assertEqual(self.generate.check(self.copy), ["expected.inc is not the oracle of the checked-in files"])


if __name__ == "__main__":
    unittest.main()
