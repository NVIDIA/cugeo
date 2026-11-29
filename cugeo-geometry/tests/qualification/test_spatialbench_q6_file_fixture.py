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
TOOL_PATH = REPO / "tools" / "spatialbench_q6_file_fixture.py"
FIXTURE = (
    REPO
    / "crates"
    / "execution"
    / "tests"
    / "fixtures"
    / "spatialbench-q6-local-files"
)
SF1_FIXTURE = (
    REPO / "crates" / "execution" / "tests" / "fixtures" / "spatialbench-q6"
)
CANONICAL_Q6_SQL = b"""-- Q6: Zone statistics for trips intersecting a bounding box
SELECT
   z.z_zonekey, z.z_name,
   COUNT(t.t_tripkey) AS total_pickups, AVG(t.t_distance) AS avg_distance,
   AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration
FROM trip t, zone z
WHERE ST_Intersects(ST_GeomFromText('POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))'), ST_GeomFromWKB(z.z_boundary))
 AND ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY total_pickups DESC, z.z_zonekey ASC
"""

SPEC = importlib.util.spec_from_file_location("spatialbench_q6_file_fixture", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import file_fixture_modes  # noqa: E402


class SpatialBenchQ6FileFixtureTest(unittest.TestCase):
    def test_checked_in_fixture_is_the_exact_local_file_contract(self) -> None:
        TOOL.validate(FIXTURE)

        catalog = json.loads((FIXTURE / "catalog.json").read_text())
        self.assertEqual(TOOL.CANONICAL_SQL_BYTES, CANONICAL_Q6_SQL)
        self.assertEqual((FIXTURE / "q6.sql").read_bytes(), CANONICAL_Q6_SQL)
        self.assertEqual((SF1_FIXTURE / "q6.sql").read_bytes(), CANONICAL_Q6_SQL)
        self.assertEqual(catalog["sql"].encode("utf-8"), CANONICAL_Q6_SQL)
        self.assertEqual(set(catalog["tables"]), {"trip", "zone", "journey", "region"})
        self.assertTrue(
            all(table["format"] == "parquet" for table in catalog["tables"].values())
        )
        self.assertEqual(
            catalog["expected"],
            {
                "path": "q6-expected.json",
                "row_count": 5,
                "order_by": [
                    "total_pickups DESC",
                    "z_zonekey ASC NULLS LAST",
                ],
                "comparison": "exact PostgreSQL result plus rational normalization",
            },
        )

        expected = json.loads((FIXTURE / "q6-expected.json").read_text())
        self.assertEqual(
            [row["z_zonekey"] for row in expected["rows"]],
            [20, 10, 30, 40, None],
        )
        repeating = next(row for row in expected["rows"] if row["z_zonekey"] == 30)
        self.assertEqual(
            repeating["avg_distance"],
            {"text": "0.33333333333333333333", "scale": 20},
        )
        self.assertEqual(expected["spatialbench_comparison"]["rows"][2][3], "1/3")

    def test_generator_round_trips_without_external_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            TOOL.generate(root)
            TOOL.validate(root)
            self.assertEqual(
                {path.name for path in root.iterdir()},
                {
                    "trip.parquet",
                    "zone.parquet",
                    "journey.parquet",
                    "region.parquet",
                    "catalog.json",
                    "q6.sql",
                    "renamed-spatial-aggregate.sql",
                    "q6-expected.json",
                    "manifest.json",
                },
            )

    def test_generate_and_check_modes_repeat_and_reject_a_corrupted_output(self) -> None:
        file_fixture_modes.assert_generate_and_check_modes(
            self,
            TOOL,
            {
                "trip.parquet",
                "zone.parquet",
                "journey.parquet",
                "region.parquet",
                "catalog.json",
                "q6.sql",
                "renamed-spatial-aggregate.sql",
                "q6-expected.json",
                "manifest.json",
            },
        )


if __name__ == "__main__":
    unittest.main()
