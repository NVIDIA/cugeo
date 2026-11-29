# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier full-row public Session checks for retained redevelopment screening cases."""

import sys
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import cugeo.geometry as geometry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import redevelopment_screening_file_fixture as fixture
from tests.test_cugeo import _assert_pilot_result, _pilot_queries, _pilot_sources, _run_pilot_form


class RedevelopmentScreeningPublic(unittest.TestCase):
    def test_complete_sql_and_named_stages(self):
        for case in fixture.check_assets()["cases"]:
            for form in ("complete", "staged"):
                with self.subTest(case=case["name"], form=form), geometry.Session() as session:
                    _run_pilot_form(self, session, workflow="redevelopment", case=case["name"],
                                    tables=_pilot_sources("redevelopment", case), form=form,
                                    queries=_pilot_queries("redevelopment", case, form))

    def test_comparison_rejects_wrong_compositions_and_restores(self):
        """Host only: each retained wrong composition, a fragment moved to another zone type
        and a duplicated fragment fail the comparison their answer passes."""
        compared = 0
        for case in fixture.check_assets()["cases"]:
            name = case["name"]
            read = lambda answer: pq.read_table(fixture.FIXTURE / f"{name}-{answer}.parquet")

            def check(stage, actual):
                _assert_pilot_result(self, actual, read(stage), workflow="redevelopment",
                                     case=name, stage=stage)

            wrong = [(control, fixture.CONTROLS[control], read(control)) for control in case["controls"]]
            fragments = read("fragments").to_pylist()
            if fragments:
                types = sorted({row["zone_type"] for row in fragments})
                moved = [dict(row) for row in fragments]
                moved[0]["zone_type"] = next(t for t in types + [max(types) + 1]
                                             if t != moved[0]["zone_type"])
                wrong.append(("moved_fragment", "fragments",
                              pa.Table.from_pylist(moved, schema=read("fragments").schema)))
                wrong.append(("duplicate_fragment", "fragments",
                              pa.Table.from_pylist(fragments + fragments[:1], schema=read("fragments").schema)))
            for label, stage, table in wrong:
                with self.subTest(case=name, wrong=label):
                    with self.assertRaises(AssertionError):
                        check(stage, table)
                    check(stage, read(stage))
                    compared += 1
        self.assertGreater(compared, 0)


if __name__ == "__main__":
    unittest.main()
