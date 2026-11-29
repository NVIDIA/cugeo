# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
TOOL_PATH = REPO / "tools" / "spatialbench_q5_file_fixture.py"
FIXTURE = (
    REPO
    / "crates"
    / "execution"
    / "tests"
    / "fixtures"
    / "spatialbench-q5-local-files"
)
SF1_FIXTURE = (
    REPO
    / "crates"
    / "execution"
    / "tests"
    / "fixtures"
    / "spatialbench-q5"
)

SPEC = importlib.util.spec_from_file_location("spatialbench_q5_file_fixture", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import file_fixture_modes  # noqa: E402


class SpatialBenchQ5FileFixtureTest(unittest.TestCase):
    def test_checked_in_fixture_is_the_exact_local_file_contract(self) -> None:
        TOOL.validate(FIXTURE)

        catalog = json.loads((FIXTURE / "catalog.json").read_text())
        expected = json.loads((FIXTURE / "q5-expected.json").read_text())
        self.assertEqual(
            (FIXTURE / "q5.sql").read_bytes(),
            (SF1_FIXTURE / "q5.sql").read_bytes(),
        )
        self.assertEqual(catalog["sql"].encode(), TOOL.CANONICAL_SQL_BYTES)
        self.assertEqual(expected["input_rows"], {"trip": 661, "customer": 113})
        self.assertEqual(
            expected["counts"],
            {
                "joined_rows": 671,
                "groups": 111,
                "qualifying_groups": 110,
                "qualifying_members": 666,
                "nonqualifying_rows_elided": 5,
                "final_rows": 100,
            },
        )
        self.assertEqual(
            [row["c_custkey"] for row in expected["rows"][-5:]],
            [2, 3, 4, 5, 6],
        )
        self.assertNotIn(
            5000, [row["c_custkey"] for row in expected["rows"]]
        )

    def test_generator_round_trips_without_external_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            TOOL.generate(root)
            TOOL.validate(root)
            self.assertEqual(
                {path.name for path in root.iterdir()},
                {
                    "trip.parquet",
                    "customer.parquet",
                    "journey-renamed.parquet",
                    "rider-renamed.parquet",
                    "catalog.json",
                    "q5.sql",
                    "renamed-monthly-hull.sql",
                    "q5-expected.json",
                    "manifest.json",
                },
            )

    def test_generate_and_check_modes_repeat_and_reject_a_corrupted_output(self) -> None:
        file_fixture_modes.assert_generate_and_check_modes(
            self,
            TOOL,
            {
                "trip.parquet",
                "customer.parquet",
                "journey-renamed.parquet",
                "rider-renamed.parquet",
                "q5.sql",
                "renamed-monthly-hull.sql",
                "q5-expected.json",
                "catalog.json",
                "manifest.json",
            },
        )


if __name__ == "__main__":
    unittest.main()
