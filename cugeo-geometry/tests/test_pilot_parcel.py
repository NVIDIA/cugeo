# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier tiny parcel public Session characterization; GPU admission required.

Missing shared stage/comparison integration is an error. Classified failures
are reported separately from independently checked successful outputs.
"""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pilot_parcel_file_fixture as fixture


class ParcelSession(unittest.TestCase):
    def test_complete_full_rows(self):
        import cugeo.geometry as geo
        from tests.test_cugeo import _pilot_queries, _pilot_sources, _run_pilot_form

        cases = fixture.check_assets()["cases"]
        self.assertTrue(cases, "no pilot cases")
        for case in cases:
            with self.subTest(case=case["name"]), geo.Session() as session:
                _run_pilot_form(self, session, workflow="parcel", case=case["name"],
                                tables=_pilot_sources("parcel", case), form="complete",
                                queries=_pilot_queries("parcel", case, "complete"))

    def test_named_stages_full_rows(self):
        import cugeo.geometry as geo
        from tests.test_cugeo import _pilot_queries, _pilot_sources, _run_pilot_form

        cases = fixture.check_assets()["cases"]
        self.assertTrue(cases, "no pilot cases")
        for case in cases:
            with self.subTest(case=case["name"]), geo.Session() as session:
                _run_pilot_form(self, session, workflow="parcel", case=case["name"],
                                tables=_pilot_sources("parcel", case), form="staged",
                                queries=_pilot_queries("parcel", case, "staged"))

    def test_comparison_rejects_valid_wrong_rows_and_restores(self):
        from tests.test_cugeo import _assert_pilot_fixture_mutations

        _assert_pilot_fixture_mutations(self, workflow="parcel", fixture=fixture,
                                        cases=fixture.check_assets()["cases"], stages=fixture.STAGES)


if __name__ == "__main__":
    unittest.main()
