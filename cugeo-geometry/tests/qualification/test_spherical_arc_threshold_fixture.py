# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline regeneration, generate and check modes and native outcome validation for spherical arcs."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import oracle_manifest  # noqa: E402
import spherical_arc_threshold_fixture as fixture  # noqa: E402
import file_fixture_modes  # noqa: E402


class SphericalArcThresholdFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = fixture.cases()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.fixture = Path(directory.name)
        shutil.copytree(fixture.DIRECTORY, self.fixture, dirs_exist_ok=True)

    def reseal(self):
        path = self.fixture / "manifest.json"
        manifest = json.loads(path.read_bytes())
        path.write_bytes(oracle_manifest.seal(self.fixture, manifest))

    def test_offline_reference_reproduces_the_independent_rows(self):
        self.assertGreater(len(self.rows), 0)
        fixture.check(self.fixture, self.rows)

    def test_generate_reseals_every_output_from_the_stored_capture(self):
        file_fixture_modes.assert_sealed_capture_modes(
            self, fixture, ["rows.tsv", "opposite.hpp", "native.jsonl", "manifest.json"],
            ["--native-capture", str(fixture.DIRECTORY / "native.jsonl"),
             "--identity", str(fixture.DIRECTORY / "manifest.json")])

    def test_even_resealed_mathematical_rows_must_match_the_model(self):
        path = self.fixture / "rows.tsv"
        lines = path.read_text().splitlines()
        fields = lines[1].split()
        fields[-2] = str(1 - int(fields[-2]))
        lines[1] = "\t".join(fields)
        path.write_text("\n".join(lines) + "\n")
        self.reseal()
        with self.assertRaisesRegex(ValueError, "differs from the generator"):
            fixture.check(self.fixture, self.rows)

    def test_native_bytes_and_boolean_types_are_checked_after_reseal(self):
        path = self.fixture / "native.jsonl"
        original = path.read_text().splitlines()
        for slot, value, error in ((1, "01", "differs from authored"),
                                   (4, [1, None, 0, None], "invalid native result")):
            with self.subTest(slot=slot):
                row = json.loads(original[0])
                row[slot] = value
                path.write_text("\n".join([json.dumps(row), *original[1:]]) + "\n")
                self.reseal()
                with self.assertRaisesRegex(ValueError, error):
                    fixture.check(self.fixture, self.rows)


if __name__ == "__main__":
    unittest.main()
