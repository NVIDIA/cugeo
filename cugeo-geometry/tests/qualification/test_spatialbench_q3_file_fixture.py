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
TOOL_PATH = REPO / "tools" / "spatialbench_q3_file_fixture.py"
FIXTURE = (
    REPO
    / "crates"
    / "execution"
    / "tests"
    / "fixtures"
    / "spatialbench-q3-local-files"
)
SF1_FIXTURE = (
    REPO / "crates" / "execution" / "tests" / "fixtures" / "spatialbench-q3"
)
CANONICAL_Q3_SQL = b"""-- Q3: Monthly trip statistics for a buffered box around Sedona city center
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, COUNT(t.t_tripkey) AS total_trips,
   AVG(t.t_distance) AS avg_distance, AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration,
   AVG(t.t_fare) AS avg_fare
FROM trip t
WHERE ST_DWithin(
             ST_GeomFromWKB(t.t_pickuploc),
             ST_GeomFromText('POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, -111.9060 35.0047, -111.9060 34.7347))'), -- ~26.5 km E-W by ~30 km N-S box around Sedona; corners ~20 km out
             0.045 -- Additional 5km buffer
     )
GROUP BY pickup_month
ORDER BY pickup_month
"""

SPEC = importlib.util.spec_from_file_location("spatialbench_q3_file_fixture", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import file_fixture_modes  # noqa: E402


class SpatialBenchQ3FileFixtureTest(unittest.TestCase):
    def test_checked_in_fixture_is_the_exact_one_table_contract(self) -> None:
        TOOL.validate(FIXTURE)

        catalog = json.loads((FIXTURE / "catalog.json").read_text())
        self.assertEqual(TOOL.CANONICAL_SQL_BYTES, CANONICAL_Q3_SQL)
        self.assertEqual((FIXTURE / "q3.sql").read_bytes(), CANONICAL_Q3_SQL)
        self.assertEqual((SF1_FIXTURE / "q3.sql").read_bytes(), CANONICAL_Q3_SQL)
        self.assertEqual(catalog["sql"].encode("utf-8"), CANONICAL_Q3_SQL)
        self.assertEqual(set(catalog["tables"]), {"trip", "journey"})
        self.assertTrue(
            all(table["format"] == "parquet" for table in catalog["tables"].values())
        )
        self.assertEqual(catalog["expected"]["row_count"], 5)

        canonical_fields = set(catalog["tables"]["trip"]["projected_columns"])
        renamed_fields = set(catalog["tables"]["journey"]["projected_columns"])
        self.assertTrue(canonical_fields.isdisjoint(renamed_fields))
        self.assertNotIn("trip", (FIXTURE / "renamed-monthly-proximity.sql").read_text())
        self.assertNotIn(
            "POLYGON((-111.9060 34.7347",
            (FIXTURE / "renamed-monthly-proximity.sql").read_text(),
        )
        self.assertNotIn(".parquet", (FIXTURE / "q3.sql").read_text())
        self.assertNotIn(
            ".parquet", (FIXTURE / "renamed-monthly-proximity.sql").read_text()
        )

        expected = json.loads((FIXTURE / "q3-expected.json").read_text())
        self.assertEqual(
            [field["sql_type"] for field in expected["result_schema"]],
            [
                "timestamp without time zone",
                "bigint",
                "numeric",
                "interval",
                "numeric",
            ],
        )
        self.assertEqual(
            expected["rows"][1]["avg_distance"],
            {"text": "0.33333333333333333333", "scale": 20},
        )
        self.assertEqual(
            expected["rows"][2]["avg_duration"], {"total_microseconds": 500}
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
                    "journey-renamed.parquet",
                    "catalog.json",
                    "q3.sql",
                    "renamed-monthly-proximity.sql",
                    "q3-expected.json",
                    "manifest.json",
                },
            )

    def test_generate_and_check_modes_repeat_and_reject_a_corrupted_output(self) -> None:
        file_fixture_modes.assert_generate_and_check_modes(
            self,
            TOOL,
            {
                "trip.parquet",
                "journey-renamed.parquet",
                "catalog.json",
                "q3.sql",
                "renamed-monthly-proximity.sql",
                "q3-expected.json",
                "manifest.json",
            },
        )


if __name__ == "__main__":
    unittest.main()
