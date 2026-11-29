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
TOOL_PATH = REPO / "tools" / "spatialbench_q12_file_fixture.py"
FIXTURE = (
    REPO
    / "crates"
    / "execution"
    / "tests"
    / "fixtures"
    / "spatialbench-q12-local-files"
)
SF1_FIXTURE = (
    REPO
    / "crates"
    / "execution"
    / "tests"
    / "fixtures"
    / "spatialbench-q12"
)

SPEC = importlib.util.spec_from_file_location("spatialbench_q12_file_fixture", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import file_fixture_modes  # noqa: E402


class SpatialBenchQ12FileFixtureTest(unittest.TestCase):
    def test_checked_in_fixture_is_the_exact_local_file_contract(self) -> None:
        TOOL.validate(FIXTURE)

        catalog = json.loads((FIXTURE / "catalog.json").read_text())
        expected = json.loads((FIXTURE / "q12-expected.json").read_text())
        renamed_expected = json.loads(
            (FIXTURE / "renamed-q12-expected.json").read_text()
        )
        self.assertEqual(
            (FIXTURE / "q12.sql").read_bytes(),
            (SF1_FIXTURE / "q12.sql").read_bytes(),
        )
        self.assertEqual(catalog["sql"].encode(), TOOL.CANONICAL_SQL_BYTES)
        self.assertEqual(expected["input_rows"], {"trip": 108, "building": 10})
        self.assertEqual(
            expected["counts"],
            {
                "valid_trip_rows": 106,
                "valid_target_rows": 8,
                "groups_before_limit": 105,
                "final_rows": 100,
            },
        )
        cases = expected["observable_cases"]
        self.assertEqual(cases["duplicate_trip_group"]["knn_pair_count"], 10)
        self.assertEqual(cases["fifth_neighbor_tie_candidate_rows"], [3, 6, 7])
        self.assertEqual(cases["cutoff_tie"]["included_tripkeys"], [100])
        self.assertEqual(
            cases["cutoff_tie"]["excluded_tripkeys"],
            [200, 300, 400, 500, 600],
        )
        self.assertEqual(renamed_expected["k"], 3)
        self.assertEqual(renamed_expected["limit"], 37)
        self.assertEqual(renamed_expected["counts"]["final_rows"], 37)
        self.assertEqual(
            renamed_expected["observable_cases"]["duplicate_trip_group"]["knn_pair_count"],
            6,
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
                    "building.parquet",
                    "ride-log-renamed.parquet",
                    "structure-renamed.parquet",
                    "catalog.json",
                    "q12.sql",
                    "renamed-isolated-rides.sql",
                    "q12-expected.json",
                    "renamed-q12-expected.json",
                    "manifest.json",
                },
            )

    def test_generate_and_check_modes_repeat_and_reject_a_corrupted_output(self) -> None:
        file_fixture_modes.assert_generate_and_check_modes(
            self,
            TOOL,
            {
                "trip.parquet",
                "building.parquet",
                "ride-log-renamed.parquet",
                "structure-renamed.parquet",
                "catalog.json",
                "q12.sql",
                "renamed-isolated-rides.sql",
                "q12-expected.json",
                "renamed-q12-expected.json",
                "manifest.json",
            },
        )


if __name__ == "__main__":
    unittest.main()
