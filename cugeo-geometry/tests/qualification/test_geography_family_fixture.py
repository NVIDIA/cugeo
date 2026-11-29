# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier generate and check modes of tools/geography_family_fixture.py, which seals stored native
captures and independent minima offline."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import geography_family_fixture as fixture  # noqa: E402
import file_fixture_modes  # noqa: E402


class GeographyFamilyFixtureModesTests(unittest.TestCase):
    def test_generate_reseals_every_output_from_the_stored_captures(self):
        stored = fixture.DIRECTORY
        file_fixture_modes.assert_sealed_capture_modes(
            self, fixture,
            ["sdk.tsv", "rows.jsonl", "shape-witness-rows.jsonl", "independent-minima.jsonl",
             "shape-witness-adjacent.jsonl", "shape-witness-adjacent.sql", "shape-witness.sql", "capture.sql",
             "manifest.json"],
            ["--capture", str(stored / "rows.jsonl"),
             "--shape-witness-capture", str(stored / "shape-witness-rows.jsonl"),
             "--independent-minima", str(stored / "independent-minima.jsonl"),
             "--adjacent-capture", str(stored / "shape-witness-adjacent.jsonl"),
             "--identity", str(stored / "manifest.json")])


if __name__ == "__main__":
    unittest.main()
