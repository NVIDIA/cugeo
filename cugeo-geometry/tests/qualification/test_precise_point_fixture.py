# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier independent Point inverse regeneration, generate and check modes and stale-output
rejection."""
from pathlib import Path
import sys
import tempfile
import unittest

import mpmath as mp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import precise_point_fixture as fixture  # noqa: E402
from pre_commit_selection import assert_selects, local_closure  # noqa: E402
import file_fixture_modes  # noqa: E402


class PrecisePointFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first, cls.low = fixture.render(80)
        cls.second, cls.high = fixture.render(120)

    def test_staged_check_selects_generator_dependencies_and_output(self):
        assert_selects(self, "precise-point", [
            *local_closure("tools/precise_point_fixture.py"),
            str(fixture.OUTPUT.relative_to(ROOT)),
            "tools/pre_commit_checks/precise_point.py",
        ])

    def test_frozen_rows_match_both_independent_precisions(self):
        self.assertEqual(self.first, self.second)
        self.assertTrue(self.high)
        self.assertLessEqual(max(abs(a-b) for a, b in zip(self.low, self.high, strict=True)), mp.mpf('1e-30'))
        fixture.check(fixture.OUTPUT, self.second)

    def test_generate_rewrites_the_output_and_check_refuses_a_changed_one(self):
        file_fixture_modes.assert_sealed_capture_modes(self, fixture, [fixture.OUTPUT.name], [],
                                                       attribute="OUTPUT")

    def test_altered_and_missing_output_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / fixture.OUTPUT.name
            with self.assertRaises(FileNotFoundError):
                fixture.check(output, self.second)
            output.write_text(self.second.replace('0x', '0x1', 1))
            with self.assertRaisesRegex(ValueError, "stale precise Point fixture"):
                fixture.check(output, self.second)


if __name__ == "__main__":
    unittest.main()
