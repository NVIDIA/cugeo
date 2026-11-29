# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier integrity of the installed SDK's retained GDAL FileGDB rows."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SDK = ROOT / "backends/cuda"
GENERATOR = SDK / "tests/io/filegdb_oracle.py"
FIXTURE = SDK / "examples/filegdb_fixture.h"


class PublicFileGDBFixtureTests(unittest.TestCase):
    def test_installed_geometry_expectations_follow_retained_gdal(self):
        spec = importlib.util.spec_from_file_location("filegdb_oracle", GENERATOR)
        oracle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(oracle)
        content = oracle.public_header(ROOT / "tests/fixtures/filegdb")
        self.assertEqual(FIXTURE.read_text(), content)
        with tempfile.TemporaryDirectory() as temporary:
            changed = Path(temporary) / "fixture.h"
            original = content.split("fg_polygon_coordinates[]={", 1)[1].split(",", 1)[0]
            changed.write_text(content.replace("fg_polygon_coordinates[]={" + original,
                                               "fg_polygon_coordinates[]={0x1p+30", 1))
            result = subprocess.run([sys.executable, str(GENERATOR),
                                     str(ROOT / "tests/fixtures/filegdb"), str(changed),
                                     "--public-header", "--check"], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0, "changed expected coordinate must fail integrity")
            self.assertIn("generated public FileGDB fixture differs", result.stderr)


if __name__ == "__main__":
    unittest.main()
