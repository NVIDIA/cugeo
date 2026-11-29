# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier full-row public Session checks for retained insurance cases."""

import sys
import unittest
from pathlib import Path

import cugeo.geometry as geometry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import insurance_flood_file_fixture as fixture
from tests.test_cugeo import _assert_pilot_result, _pilot_queries, _pilot_reference, _pilot_sources, _run_pilot_form


class InsuranceFloodPublic(unittest.TestCase):
    def test_complete_sql_and_named_stages(self):
        cases = fixture.check_assets()["cases"]
        self.assertTrue(cases, "no pilot cases")
        for case in cases:
            for form in ("complete", "staged"):
                with self.subTest(case=case["name"], form=form), geometry.Session() as session:
                    _run_pilot_form(self, session, workflow="insurance", case=case["name"],
                                    tables=_pilot_sources("insurance", case), form=form,
                                    queries=_pilot_queries("insurance", case, form))

    def test_equal_ratio_tie_takes_the_lowest_zone_id(self):
        """Host only: parcel 13 meets zones 14 and 15 with the same qualifying ratio. The stored risk
        row is zone 14, and the other choice fails the comparison, isolated and recomputed."""
        for case in ("default", "threshold20"):
            ratios = _pilot_reference("insurance", case, "qualifying")[3].to_pylist()
            tied = [row for row in ratios if row["parcel_id"] == 13]
            self.assertEqual([row["zone_id"] for row in tied], [14, 15])
            self.assertEqual(tied[0]["flood_ratio"], tied[1]["flood_ratio"])
            stage = "risk"
            expected = _pilot_reference("insurance", case, stage)[3]
            rows = expected.to_pylist()
            self.assertEqual([row["zone_id"] for row in rows if row["parcel_id"] == 13], [14])
            _assert_pilot_result(self, expected, expected, workflow="insurance", case=case, stage=stage)
            other = next(row for row in tied if row["zone_id"] == 15)
            swapped = [other if row["parcel_id"] == 13 else row for row in rows]
            for close in (False, True):
                with self.subTest(case=case, stage=stage, close=close), self.assertRaises(AssertionError):
                    _assert_pilot_result(self, expected.from_pylist(swapped, schema=expected.schema), expected,
                                         workflow="insurance", case=case, stage=stage, close=close)


if __name__ == "__main__":
    unittest.main()
