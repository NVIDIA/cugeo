# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier full-row public Session checks for retained zip cases."""

from collections import Counter
import sys
import unittest
from pathlib import Path

import cugeo.geometry as geometry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import zip_stop_counts_file_fixture as fixture
from tests.test_cugeo import PILOT_RUNS, _pilot_queries, _pilot_sources, _run_pilot_form


class ZipStopCountsPublic(unittest.TestCase):
    def test_complete_sql_and_named_stages(self):
        cases = fixture.check_assets()["cases"]
        self.assertTrue(cases, "no pilot cases")
        for case in cases:
            for form in ("complete", "staged"):
                with self.subTest(case=case["name"], form=form), geometry.Session() as session:
                    queries = _pilot_queries("zip", case, form)
                    completed = []
                    _run_pilot_form(
                        self, session, workflow="zip", case=case["name"],
                        tables=_pilot_sources("zip", case), form=form, queries=queries,
                        inspect=lambda run, name, result: completed.append((run, name)))
                    self.assertEqual(completed,
                                     [(run, name) for run in PILOT_RUNS for name, _, _ in queries],
                                     "every ZIP statement must return compared rows")

    def test_complete_and_staged_forms_agree(self):
        """The chained complete and named-stage final rows are the same bag, values and WKB exact."""
        for case in fixture.check_assets()["cases"]:
            finals = []
            for form in ("complete", "staged"):
                with self.subTest(case=case["name"], form=form), geometry.Session() as session:
                    results = _run_pilot_form(self, session, workflow="zip", case=case["name"],
                                              tables=_pilot_sources("zip", case), form=form,
                                              queries=_pilot_queries("zip", case, form))
                    finals.append(Counter(tuple(row.items()) for row in
                                          results["chained"]["final"].to_arrow().to_pylist()))
            self.assertEqual(finals[0], finals[1], case["name"])


if __name__ == "__main__":
    unittest.main()
