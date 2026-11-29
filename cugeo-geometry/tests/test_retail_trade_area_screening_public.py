# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier full-row public Session checks for retained retail trade area cases."""

import sys
import unittest
from pathlib import Path

import cugeo.geometry as geometry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import retail_trade_area_screening_file_fixture as fixture
from tests.test_cugeo import _pilot_queries, _pilot_sources, _run_pilot_form


class RetailTradeAreaScreeningPublic(unittest.TestCase):
    def test_complete_sql_and_named_stages(self):
        cases = fixture.check_assets()["cases"]
        self.assertTrue(cases, "no pilot cases")
        for case in cases:
            for form in ("complete", "staged"):
                with self.subTest(case=case["name"], form=form), geometry.Session() as session:
                    _run_pilot_form(self, session, workflow="retail", case=case["name"],
                                    tables=_pilot_sources("retail", case), form=form,
                                    queries=_pilot_queries("retail", case, form))


if __name__ == "__main__":
    unittest.main()
