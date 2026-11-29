# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier full-row public Session checks for retained vegetation-corridor cases."""

import sys
import unittest
from pathlib import Path

import cugeo.geometry as geometry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import vegetation_corridor_file_fixture as fixture
from tests.test_cugeo import _pilot_queries, _pilot_sources, _run_pilot_form


class VegetationCorridorPublic(unittest.TestCase):
    def test_complete_sql_and_named_stages(self):
        cases = fixture.check_assets()["cases"]
        self.assertTrue(cases, "no pilot cases")
        for case in cases:
            for form in ("complete", "staged"):
                with self.subTest(case=case["name"], form=form), geometry.Session() as session:
                    _run_pilot_form(self, session, workflow="vegetation", case=case["name"],
                                    tables=_pilot_sources("vegetation", case), form=form,
                                    queries=_pilot_queries("vegetation", case, form))

    def test_comparison_rejects_wrong_compositions_and_rows(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from tests.test_cugeo import _assert_pilot_fixture_mutations, _assert_pilot_result

        cases = fixture.check_assets()["cases"]
        _assert_pilot_fixture_mutations(self, workflow="vegetation", fixture=fixture,
                                        cases=cases, stages=fixture.STAGES)
        compared = 0
        for case in cases:
            def read(answer):
                return pq.read_table(fixture.FIXTURE / f"{case['name']}-{answer}.parquet")

            def check(actual, stage):
                _assert_pilot_result(self, actual, read(stage), workflow="vegetation",
                                     case=case["name"], stage=stage)

            joined = read("pole_join")
            once = {}
            for row in joined.to_pylist():
                once.setdefault(row["pole_id"], row)
            wrong = {"clipped": [read("wrong_unrepaired"), read("wrong_undissolved")],
                     "pole_join": [pa.Table.from_pylist(list(once.values()), schema=joined.schema)]}
            for stage, tables in wrong.items():
                check(read(stage), stage)
                for table in tables:
                    if case["declared_empty"]:
                        check(table, stage)
                        continue
                    with self.subTest(case=case["name"], stage=stage), self.assertRaises(AssertionError):
                        check(table, stage)
                    check(read(stage), stage)
                    compared += 1
        self.assertEqual(compared, 3)


if __name__ == "__main__":
    unittest.main()
