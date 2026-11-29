# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier full-row public Session checks for retained habitat corridor cases."""

import sys
import unittest
from pathlib import Path

import cugeo.geometry as geometry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import habitat_corridor_compliance_file_fixture as fixture
from tests.test_cugeo import _assert_pilot_result, _pilot_queries, _pilot_reference, _pilot_sources, _run_pilot_form


class HabitatCorridorCompliancePublic(unittest.TestCase):
    def test_complete_sql_and_named_stages(self):
        for case in fixture.check_assets()["cases"]:
            for form in ("complete", "staged"):
                with self.subTest(case=case["name"], form=form), geometry.Session() as session:
                    _run_pilot_form(self, session, workflow="habitat", case=case["name"],
                                    tables=_pilot_sources("habitat", case), form=form,
                                    queries=_pilot_queries("habitat", case, form))

    def test_comparison_rejects_retained_wrong_compositions(self):
        import pyarrow.parquet as pq

        compared = 0
        for case in fixture.check_assets()["cases"]:
            summary = _pilot_reference("habitat", case["name"], "summary")[3]
            for control in case["controls"]:
                wrong = pq.read_table(fixture.FIXTURE / f'{case["name"]}-{control}.parquet')
                with self.subTest(case=case["name"], control=control):
                    with self.assertRaises(AssertionError):
                        _assert_pilot_result(self, wrong, summary, workflow="habitat",
                                             case=case["name"], stage="summary")
                    _assert_pilot_result(self, summary, summary, workflow="habitat",
                                         case=case["name"], stage="summary")
                    compared += 1
        self.assertGreater(compared, 0)


if __name__ == "__main__":
    unittest.main()
