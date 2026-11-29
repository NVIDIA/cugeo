# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier generate and check modes of tools/geography_ring_fixture.py, which seals a stored native
capture of authored spherical rings offline."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import geography_ring_fixture as fixture  # noqa: E402
import file_fixture_modes  # noqa: E402


class GeographyRingFixtureModesTests(unittest.TestCase):
    def test_generate_reseals_every_output_from_the_stored_capture(self):
        stored = fixture.DIRECTORY
        file_fixture_modes.assert_sealed_capture_modes(
            self, fixture, ["sdk.tsv", "rows.jsonl", "capture.sql", "cases.hpp", "manifest.json"],
            ["--capture", str(stored / "rows.jsonl"), "--identity", str(stored / "manifest.json")])


if __name__ == "__main__":
    unittest.main()
