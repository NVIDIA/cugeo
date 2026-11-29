# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier tiny network service area public Session characterization; GPU admission required.

Missing shared stage/comparison integration is an error. Capability refusals
are reported separately from independently checked successful outputs.
"""

from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pilot_network_file_fixture as fixture


def _run_forms(test, form):
    import cugeo.geometry as geo
    from tests.test_cugeo import _pilot_queries, _pilot_sources, _run_pilot_form

    cases = fixture.check_assets()["cases"]
    test.assertTrue(cases, "no pilot cases")
    results = {}
    for case in cases:
        with test.subTest(case=case["name"]), geo.Session() as session:
            completed = _run_pilot_form(test, session, workflow="network", case=case["name"],
                                        tables=_pilot_sources("network", case), form=form,
                                        queries=_pilot_queries("network", case, form))
            results[case["name"]] = {stage: result.to_arrow() for stage, result in completed["chained"].items()}
    return results


class NetworkSession(unittest.TestCase):
    def test_complete_full_rows(self):
        _run_forms(self, "complete")

    def test_named_stages_full_rows(self):
        _run_forms(self, "staged")

    def test_complete_and_staged_forms_agree_when_both_complete(self):
        """Exact Int64 IDs and WKB between the chained SQL forms, as the corpus manifest states."""
        from collections import Counter

        complete, staged = _run_forms(self, "complete"), _run_forms(self, "staged")
        for case in fixture.CASES:
            ended = ("complete" in complete[case], "selected_clip" in staged[case])
            print(f"network {case}: complete form completed={ended[0]}, "
                  f"staged selected_clip completed={ended[1]}", flush=True)
            if all(ended):
                rows = [Counter(tuple(sorted(row.items())) for row in table.to_pylist())
                        for table in (complete[case]["complete"], staged[case]["selected_clip"])]
                self.assertEqual(rows[0], rows[1])

    def test_comparison_rejects_valid_wrong_rows_and_restores(self):
        from tests.test_cugeo import _assert_pilot_fixture_mutations

        _assert_pilot_fixture_mutations(self, workflow="network", fixture=fixture,
                                        cases=fixture.check_assets()["cases"], stages=fixture.STAGES)

    def test_isolated_stages_reject_a_moved_retained_buffer_vertex(self):
        """The review probe: retained vertex (35, 0) moved to (35, 1e-8).

        buffered compares under the buffer's per-ordinate relative 1e-9, which
        keeps an exact zero; grouped and raw_clip read the retained answers as
        operands, so the vertex is an operand vertex compared by its bits.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq
        import pilot_site_file_fixture as site
        from tests.test_cugeo import _assert_pilot_result

        wkb = fixture.inputs.wkb
        compared = 0
        for stage in ("buffered", "grouped", "raw_clip"):
            expected = pq.read_table(fixture.FIXTURE / f"default-{stage}.parquet")
            rows = expected.to_pylist()
            def check(changed):
                _assert_pilot_result(self, pa.Table.from_pylist(changed, schema=expected.schema), expected,
                                     workflow="network", case="default", stage=stage)
            check(rows)
            for index, row in enumerate(rows):
                polygons = site._rings(row["geometry"], rectilinear=False)
                if not any((35.0, 0.0) in ring for polygon in polygons for ring in polygon):
                    continue
                moved = [[[(35.0, 1e-8) if point == (35.0, 0.0) else point for point in ring]
                          for ring in polygon] for polygon in polygons]
                blob = (wkb.polygon(moved[0]) if len(moved) == 1 else
                        wkb.multi(6, [wkb.polygon(polygon) for polygon in moved]))
                changed = [dict(r, geometry=blob) if i == index else r for i, r in enumerate(rows)]
                with self.subTest(stage=stage), self.assertRaises(AssertionError):
                    check(changed)
                check(rows)
                compared += 1
        self.assertEqual(compared, 3)

    def test_region_union_parts_match_in_any_order(self):
        """default-grouped with its two parts reversed is the same region union."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        import pilot_site_file_fixture as site
        from tests.test_cugeo import _assert_pilot_result

        wkb = fixture.inputs.wkb
        for stage, accepted in (("grouped", True), ("raw_clip", False)):
            expected = pq.read_table(fixture.FIXTURE / f"default-{stage}.parquet")
            row = expected.to_pylist()[0]
            parts = site._rings(row["geometry"], rectilinear=False)
            self.assertEqual(len(parts), 2)
            reversed_parts = wkb.multi(6, [wkb.polygon(part) for part in reversed(parts)])
            def check(geometry):
                _assert_pilot_result(self, pa.Table.from_pylist([dict(row, geometry=geometry)],
                                                                schema=expected.schema),
                                     expected, workflow="network", case="default", stage=stage)
            check(row["geometry"])
            with self.subTest(stage=stage):
                if accepted:
                    check(reversed_parts)
                else:
                    with self.assertRaises(AssertionError):
                        check(reversed_parts)
            check(row["geometry"])

    def test_wrong_discriminators_are_not_the_complete_answer(self):
        import pyarrow.parquet as pq
        from tests.test_cugeo import _assert_pilot_result

        for case in fixture.CASES:
            expected = pq.read_table(fixture.FIXTURE / f"{case}-complete.parquet")
            _assert_pilot_result(self, expected, expected, workflow="network", case=case, stage="complete")
            for wrong in ("wrong_ungrouped", "wrong_per_segment"):
                actual = pq.read_table(fixture.FIXTURE / f"{case}-{wrong}.parquet")
                with self.subTest(case=case, wrong=wrong), self.assertRaises(AssertionError):
                    _assert_pilot_result(self, actual, expected, workflow="network", case=case,
                                         stage="complete")
                _assert_pilot_result(self, expected, expected, workflow="network", case=case,
                                     stage="complete")

    def test_missing_answer_undeclared_stage_and_zero_outputs_fail(self):
        import pyarrow.parquet as pq
        from tests.test_cugeo import _assert_pilot_fixture_mutations, _assert_pilot_result, _run_pilot_form

        expected = pq.read_table(fixture.FIXTURE / "default-complete.parquet")
        def check(**options):
            _assert_pilot_result(self, expected, expected, workflow="network",
                                 **dict(dict(case="default", stage="complete"), **options))
        check()
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "network"
            shutil.copytree(fixture.FIXTURE, missing)
            (missing / "default-complete.parquet").unlink()
            with mock.patch.object(fixture, "FIXTURE", missing), self.assertRaises(FileNotFoundError):
                check()
        check()
        for options in (dict(stage="undeclared"), dict(case="undeclared")):
            with self.subTest(**options), self.assertRaises(AssertionError):
                check(**options)
            check()
        with self.assertRaises(AssertionError):
            _assert_pilot_fixture_mutations(self, workflow="network", fixture=fixture,
                                            cases=fixture.check_assets()["cases"], stages=())
        with self.assertRaises(AssertionError):
            _assert_pilot_fixture_mutations(self, workflow="network", fixture=fixture,
                                            cases=[{"name": "empty_network"}], stages=("complete",))
        with self.assertRaises(AssertionError):
            _run_pilot_form(self, None, workflow="network", case="default", tables={},
                            form="staged", queries=[])


if __name__ == "__main__":
    unittest.main()
