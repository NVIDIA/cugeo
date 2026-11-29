# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier tiny transit service gap public Session characterization; GPU admission required.

Missing shared stage/comparison integration is an error. Classified failures
are reported separately from independently checked successful outputs.
"""

from collections import Counter
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pilot_transit_file_fixture as fixture


def _run_forms(test, form):
    import cugeo.geometry as geo
    from tests.test_cugeo import _pilot_queries, _pilot_sources, _run_pilot_form

    cases = fixture.check_assets()["cases"]
    test.assertTrue(cases, "no pilot cases")
    results = {}
    for case in cases:
        with test.subTest(case=case["name"]), geo.Session() as session:
            completed = _run_pilot_form(test, session, workflow="transit", case=case["name"],
                                        tables=_pilot_sources("transit", case), form=form,
                                        queries=_pilot_queries("transit", case, form))
            results[case["name"]] = {stage: result.to_arrow() for stage, result in completed["chained"].items()}
    return results


class TransitSession(unittest.TestCase):
    def test_complete_full_rows(self):
        _run_forms(self, "complete")

    def test_named_stages_full_rows(self):
        _run_forms(self, "staged")

    def test_complete_and_staged_forms_agree_when_both_complete(self):
        """Exact Int64 IDs and WKB between the chained SQL forms, as the corpus manifest states."""
        complete, staged = _run_forms(self, "complete"), _run_forms(self, "staged")
        for case, _ in fixture.CASES:
            ended = ("complete" in complete[case], "final" in staged[case])
            print(f"transit {case}: complete form completed={ended[0]}, "
                  f"staged final completed={ended[1]}", flush=True)
            if all(ended):
                rows = [Counter(tuple(sorted(row.items())) for row in table.to_pylist())
                        for table in (complete[case]["complete"], staged[case]["final"])]
                self.assertEqual(rows[0], rows[1])

    def test_comparison_rejects_valid_wrong_rows_and_restores(self):
        from tests.test_cugeo import _assert_pilot_fixture_mutations

        _assert_pilot_fixture_mutations(self, workflow="transit", fixture=fixture,
                                        cases=fixture.check_assets()["cases"], stages=fixture.STAGES)

    def test_wrong_discriminators_are_not_the_final_answer(self):
        """Per-station gap parcels are not the antijoin's answer.

        buildings_empty has no building, so its wrong and correct answers are both empty.
        """
        import pyarrow.parquet as pq
        from tests.test_cugeo import _assert_pilot_result

        for case in ("default", "buildings_all_served"):
            for stage in ("final", "complete"):
                expected = pq.read_table(fixture.FIXTURE / f"{case}-{stage}.parquet")
                actual = pq.read_table(fixture.FIXTURE / f"{case}-wrong_final.parquet")
                _assert_pilot_result(self, expected, expected, workflow="transit", case=case, stage=stage)
                with self.subTest(case=case, stage=stage), self.assertRaises(AssertionError):
                    _assert_pilot_result(self, actual, expected, workflow="transit", case=case, stage=stage)

    def test_centroids_compare_within_the_centroid_tolerance(self):
        import struct
        import pyarrow as pa
        import pyarrow.parquet as pq
        from tests.test_cugeo import _assert_pilot_result

        expected = pq.read_table(fixture.FIXTURE / "default-centroids.parquet")
        rows = expected.to_pylist()
        self.assertEqual(len(rows), 1)
        buildings = {r["building_id"]: r["geometry"]
                     for r in pq.read_table(fixture.inputs.TINY / "buildings.parquet").to_pylist()}
        source = buildings[rows[0]["building_id"]]
        scale = max(1.0, *(abs(v) for xy in fixture.polygon_ring(source) for v in xy))
        x, y = fixture.point_xy(rows[0]["geometry"])

        def check(shift):
            moved = struct.pack("<BIdd", 1, 1, x + shift * fixture.CENTROID_RELATIVE * scale, y)
            table = pa.Table.from_pylist([dict(rows[0], geometry=moved)], schema=expected.schema)
            _assert_pilot_result(self, table, expected, workflow="transit", case="default", stage="centroids")

        check(0.5)
        with self.assertRaises(AssertionError):
            check(2.0)
        check(0.0)

    def test_sql_assets_require_their_recorded_hash(self):
        """An edited complete.sql, and a manifest without its sha256, are refused."""
        import json

        for name in ("complete.sql", "staged.sql"):
            fixture.sql_asset(name)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("complete.sql", "staged.sql", "manifest.json"):
                shutil.copy(fixture.FIXTURE / name, root / name)
            fixture.sql_asset("complete.sql", root)
            original = (root / "complete.sql").read_text()
            (root / "complete.sql").write_text(original.replace("FROM parcel_associations\n",
                                                                "FROM parcel_associations_raw\n"))
            self.assertNotEqual((root / "complete.sql").read_text(), original)
            with self.assertRaisesRegex(ValueError, "complete.sql: asset hash differs"):
                fixture.sql_asset("complete.sql", root)
            (root / "complete.sql").write_text(original)
            fixture.sql_asset("complete.sql", root)
            manifest = json.loads((root / "manifest.json").read_text())
            del manifest["sha256"]["complete.sql"]
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "complete.sql: the manifest records no sha256"):
                fixture.sql_asset("complete.sql", root)
            fixture.sql_asset("staged.sql", root)

    def test_missing_answer_undeclared_stage_and_zero_outputs_fail(self):
        import pyarrow.parquet as pq
        from tests.test_cugeo import _assert_pilot_fixture_mutations, _assert_pilot_result, _run_pilot_form

        expected = pq.read_table(fixture.FIXTURE / "default-complete.parquet")
        def check(**options):
            _assert_pilot_result(self, expected, expected, workflow="transit",
                                 **dict(dict(case="default", stage="complete"), **options))
        check()
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "transit"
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
            _assert_pilot_fixture_mutations(self, workflow="transit", fixture=fixture,
                                            cases=fixture.check_assets()["cases"], stages=())
        with self.assertRaises(AssertionError):
            _assert_pilot_fixture_mutations(self, workflow="transit", fixture=fixture,
                                            cases=[{"name": "buildings_all_served"}], stages=("complete",))
        with self.assertRaises(AssertionError):
            _run_pilot_form(self, None, workflow="transit", case="default", tables={},
                            form="staged", queries=[])


if __name__ == "__main__":
    unittest.main()
