# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier regeneration and fail-closed population controls for sampling."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import generate_source_pixel_map_oracle as oracle


class SourcePixelMapOracleTests(unittest.TestCase):
    def test_regenerated_exact_and_gdal_oracles(self):
        self.assertGreater(oracle.run(check=True), 0)

    def test_empty_and_missing_populations_fail(self):
        with patch.object(oracle, "inputs", return_value=[]):
            with self.assertRaises(ValueError):
                oracle.artifacts()
        with self.assertRaises(ValueError):
            oracle.gdal_samples([])

    def test_fresh_malformed_missing_and_changed_expectations_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                oracle.run(check=True, directory=root)
            oracle.run(directory=root)
            path = root / "cases.json"
            for content in ("", "[]", "{", path.read_text().replace('251', '250', 1)):
                with self.subTest(content=content[:30]):
                    path.write_text(content)
                    with self.assertRaises(ValueError):
                        oracle.run(check=True, directory=root)


if __name__ == "__main__":
    unittest.main()
