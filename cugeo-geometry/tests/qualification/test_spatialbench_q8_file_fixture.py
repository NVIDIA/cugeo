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
TOOL_PATH = REPO / "tools" / "spatialbench_q8_file_fixture.py"
FIXTURE = REPO / "crates" / "execution" / "tests" / "fixtures" / "spatialbench-q8-local-files"

SPEC = importlib.util.spec_from_file_location("spatialbench_q8_file_fixture", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import file_fixture_modes  # noqa: E402


class SpatialBenchQ8FileFixtureTest(unittest.TestCase):
    def test_checked_in_fixture_is_the_executable_local_file_contract(self) -> None:
        TOOL.validate(FIXTURE)

        catalog = json.loads((FIXTURE / "catalog.json").read_text())
        self.assertEqual(catalog["sql"], TOOL.SQL)
        self.assertEqual(
            catalog["tables"],
            {
                "trip": {
                    "path": "trip.parquet",
                    "format": "geoparquet",
                    "projected_columns": ["t_pickuploc"],
                },
                "building": {
                    "path": "building.parquet",
                    "format": "geoparquet",
                    "projected_columns": ["b_buildingkey", "b_name", "b_boundary"],
                },
            },
        )
        self.assertEqual(
            catalog["expected"],
            {
                "path": "q8-expected.json",
                "row_count": 100,
                "order_by": ["nearby_pickup_count DESC", "b_buildingkey ASC"],
                "peer_order": "unspecified",
            },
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
                    "building-nonnull.parquet",
                    "catalog.json",
                    "q8.sql",
                    "q8-expected.json",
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
                "building-nonnull.parquet",
                "catalog.json",
                "q8.sql",
                "q8-expected.json",
                "manifest.json",
            },
        )


if __name__ == "__main__":
    unittest.main()
