# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
TOOL_PATH = REPO / "tools" / "spatialbench_q1_file_fixture.py"
FIXTURE = (
    REPO
    / "crates"
    / "execution"
    / "tests"
    / "fixtures"
    / "spatialbench-q1-local-files"
)

SPEC = importlib.util.spec_from_file_location("spatialbench_q1_file_fixture", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import file_fixture_modes  # noqa: E402

NAMES = {
    "trip.parquet",
    "journey-renamed.parquet",
    "catalog.json",
    "q1.sql",
    "renamed-nearest-trips.sql",
    "q1-expected.json",
    "renamed-q1-expected.json",
    "manifest.json",
}


class SpatialBenchQ1FileFixtureTest(unittest.TestCase):
    def test_checked_in_fixture_passes_the_check(self) -> None:
        TOOL.validate(FIXTURE)
        self.assertEqual({path.name for path in FIXTURE.iterdir()}, NAMES)

    def test_generate_and_check_modes_repeat_and_reject_a_corrupted_output(self) -> None:
        file_fixture_modes.assert_generate_and_check_modes(self, TOOL, NAMES)


if __name__ == "__main__":
    unittest.main()
