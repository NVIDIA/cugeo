# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier generate and check modes of tools/point_threshold_fixture.py, which renders independent
Point threshold certificates and seals a stored native capture offline."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import point_threshold_fixture as fixture  # noqa: E402
import file_fixture_modes  # noqa: E402


class PointThresholdFixtureModesTests(unittest.TestCase):
    def test_generate_reseals_every_output_from_the_stored_capture(self):
        stored = fixture.DIRECTORY
        file_fixture_modes.assert_sealed_capture_modes(
            self, fixture, ["rows.tsv", "model.jsonl", "capture.sql", "bounds.tsv", "native.jsonl", "manifest.json"],
            ["--native-capture", str(stored / "native.jsonl"), "--identity", str(stored / "manifest.json")])


if __name__ == "__main__":
    unittest.main()
