# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline checks of the sealed full-row Point SQL composition fixture."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import geography_sql_fixture as fixture  # noqa: E402
import oracle_manifest  # noqa: E402


class GeographySqlFixtureTests(unittest.TestCase):
    def test_sealed_full_rows_and_rendered_inputs_pass(self):
        fixture.check()

    def test_missing_changed_and_resealed_stale_input_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "fixture"
            shutil.copytree(fixture.DIRECTORY, directory)
            path = directory / "rows.jsonl"
            original = path.read_bytes()
            path.unlink()
            with self.assertRaises((ValueError, FileNotFoundError)):
                fixture.check(directory)
            path.write_bytes(original + b"\n")
            with self.assertRaises(ValueError):
                fixture.check(directory)
            path.write_bytes(original)
            path = directory / "authored_left.csv"
            path.write_bytes(path.read_bytes().replace(b"new-york", b"wrong", 1))
            manifest = directory / "manifest.json"
            manifest.write_bytes(oracle_manifest.seal(directory, json.loads(manifest.read_bytes())))
            with self.assertRaises(ValueError):
                fixture.check(directory)
