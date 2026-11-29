# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
TOOL_PATH = REPO / "tools" / "spatialbench_q10_file_fixture.py"
FIXTURE = (
    REPO
    / "crates"
    / "execution"
    / "tests"
    / "fixtures"
    / "spatialbench-q10-local-files"
)
SF1_FIXTURE = (
    REPO
    / "crates"
    / "execution"
    / "tests"
    / "fixtures"
    / "spatialbench-q10"
)
CANONICAL_Q10_SQL = b"""-- Q10: Zone statistics for trips starting within each zone
SELECT
   z.z_zonekey, z.z_name AS pickup_zone, AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration,
   AVG(t.t_distance) AS avg_distance, COUNT(t.t_tripkey) AS num_trips
FROM zone z LEFT JOIN trip t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY avg_duration DESC NULLS LAST, z.z_zonekey ASC
LIMIT 100 -- Return only the top 100 zones by average trip duration (bounded result set)
"""

SPEC = importlib.util.spec_from_file_location("spatialbench_q10_file_fixture", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import file_fixture_modes  # noqa: E402


class SpatialBenchQ10FileFixtureTest(unittest.TestCase):
    def test_checked_in_fixture_is_the_exact_local_file_contract(self) -> None:
        TOOL.validate(FIXTURE)

        catalog = json.loads((FIXTURE / "catalog.json").read_text())
        self.assertEqual(TOOL.CANONICAL_SQL_BYTES, CANONICAL_Q10_SQL)
        self.assertEqual((FIXTURE / "q10.sql").read_bytes(), CANONICAL_Q10_SQL)
        self.assertEqual((SF1_FIXTURE / "q10.sql").read_bytes(), CANONICAL_Q10_SQL)
        self.assertEqual(catalog["sql"].encode("utf-8"), CANONICAL_Q10_SQL)
        self.assertEqual(catalog["tables"]["trip"]["format"], "parquet")
        self.assertEqual(catalog["tables"]["zone"]["format"], "parquet")
        self.assertEqual(
            catalog["expected"],
            {
                "path": "q10-expected.json",
                "row_count": 7,
                "order_by": [
                    "avg_duration DESC NULLS LAST",
                    "z_zonekey ASC NULLS LAST",
                ],
                "comparison": (
                    "exact PostgreSQL result plus spatialbench_comparison "
                    "rational normalization"
                ),
            },
        )

        expected = json.loads((FIXTURE / "q10-expected.json").read_text())
        self.assertEqual(
            [row["z_zonekey"] for row in expected["rows"]],
            [5, 20, 30, None, 10, 40, 50],
        )
        repeating = next(row for row in expected["rows"] if row["z_zonekey"] == 30)
        self.assertEqual(
            repeating["avg_distance"],
            {"text": "0.33333333333333333333", "scale": 20},
        )
        self.assertEqual(
            expected["spatialbench_comparison"]["rows"][2][3],
            "1/3",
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
                    "zone.parquet",
                    "rides-renamed.parquet",
                    "areas-renamed.parquet",
                    "catalog.json",
                    "q10.sql",
                    "renamed-spatial-aggregate.sql",
                    "q10-expected.json",
                    "manifest.json",
                },
            )

    def test_a_stale_renamed_sql_or_table_fails_the_check_even_when_resealed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            TOOL.generate(root)
            sql = (root / "renamed-spatial-aggregate.sql").read_bytes()
            rides = pq.read_table(root / "rides-renamed.parquet")
            for name, stale, message in (
                ("renamed-spatial-aggregate.sql", lambda: (root / "renamed-spatial-aggregate.sql").write_bytes(
                    sql.replace(b"LEFT JOIN", b"INNER JOIN")), "renamed Q10 SQL differs"),
                ("rides-renamed.parquet", lambda: pq.write_table(
                    rides.set_column(4, "meters", pa.array([None] * rides.num_rows, rides.schema.field(4).type)),
                    root / "rides-renamed.parquet", compression="NONE", version="2.6"),
                 "rides-renamed.parquet differs"),
            ):
                with self.subTest(name=name):
                    stale()
                    (root / "manifest.json").write_bytes(TOOL._manifest(root))
                    with self.assertRaisesRegex(ValueError, message):
                        TOOL.validate(root)
                    TOOL.generate(root)
                    TOOL.validate(root)

    def test_generate_and_check_modes_repeat_and_reject_a_corrupted_output(self) -> None:
        file_fixture_modes.assert_generate_and_check_modes(
            self,
            TOOL,
            {
                "trip.parquet",
                "zone.parquet",
                "rides-renamed.parquet",
                "areas-renamed.parquet",
                "catalog.json",
                "q10.sql",
                "renamed-spatial-aggregate.sql",
                "q10-expected.json",
                "manifest.json",
            },
        )


if __name__ == "__main__":
    unittest.main()
