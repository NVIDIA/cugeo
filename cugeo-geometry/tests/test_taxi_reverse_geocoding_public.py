# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier tiny taxi reverse-geocoding public Session characterization; GPU admission required.

Every case runs the complete statement and the named stages against the stored PostGIS answers.
Stages that do not complete are recorded in ``PILOT_EXPECTED``; any other outcome fails.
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
import taxi_reverse_geocoding_file_fixture as fixture


def _run_forms(test, form):
    import cugeo.geometry as geo
    from tests.test_cugeo import _pilot_queries, _pilot_sources, _run_pilot_form

    cases = fixture.check_assets()["cases"]
    test.assertTrue(cases, "no taxi cases")
    results = {}
    for case in cases:
        with test.subTest(case=case["name"]), geo.Session() as session:
            completed = _run_pilot_form(test, session, workflow="taxi", case=case["name"],
                                        tables=_pilot_sources("taxi", case), form=form,
                                        queries=_pilot_queries("taxi", case, form))
            results[case["name"]] = {stage: result.to_arrow() for stage, result in completed["chained"].items()}
    return results


class TaxiSession(unittest.TestCase):
    def test_complete_full_rows(self):
        _run_forms(self, "complete")

    def test_named_stages_full_rows(self):
        _run_forms(self, "staged")

    def test_complete_and_staged_forms_agree_when_both_complete(self):
        """Exact IDs, payloads and WKB between the chained forms; distances within the manifest's tolerance."""
        from tests.test_cugeo import _pilot_close

        complete, staged = _run_forms(self, "complete"), _run_forms(self, "staged")
        for case, _ in fixture.CASES:
            ended = ("complete" in complete[case], "final" in staged[case])
            print(f"taxi {case}: complete form completed={ended[0]}, staged final completed={ended[1]}", flush=True)
            if all(ended):
                rows = [{row["trip_id"]: row for row in table.to_pylist()}
                        for table in (complete[case]["complete"], staged[case]["final"])]
                self.assertEqual(rows[0].keys(), rows[1].keys())
                for trip, row in rows[0].items():
                    other = rows[1][trip]
                    self.assertTrue(_pilot_close(row.pop("distance_km"), other.pop("distance_km")))
                    self.assertEqual(row, other)

    def test_comparison_rejects_wrong_rows(self):
        """Wrong IDs, payloads, multiplicity, NULL/EMPTY geometry and distances outside the tolerance fail;
        a swap of two pickups' addresses fails although every column keeps its values. Isolated
        (exact) and recomputed (``close``) comparisons keep copied fares and points exact and
        ``distance_km`` within the tolerance."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        import wkb_emptiness_file_fixture as wkb
        from tests.test_cugeo import _assert_pilot_fixture_mutations, _assert_pilot_result

        cases = fixture.check_assets()["cases"]
        _assert_pilot_fixture_mutations(self, workflow="taxi", fixture=fixture, cases=cases, stages=fixture.STAGES)
        for stage in ("zone_counts", "candidates", "nearest_address", "final", "complete"):
            expected = pq.read_table(fixture.FIXTURE / f"default-{stage}.parquet")
            rows = expected.to_pylist()
            blob = rows[0]["geometry"]
            vertex = 5 if len(blob) == 21 else 29
            mutations = {"moved geometry": dict(geometry=wkb.point((0.0, 0.0))),
                         "last-bit vertex": dict(geometry=blob[:vertex] + bytes([blob[vertex] ^ 1]) +
                                                 blob[vertex + 1:])}
            if "distance_km" in rows[0]:
                mutations.update({"distance": dict(distance_km=rows[0]["distance_km"] * (1 + 1e-6)),
                                  "far distance": dict(distance_km=999.0)})
            if "fare_amount" in rows[0]:
                mutations.update({"fare": dict(fare_amount=999.0),
                                  "last-bit fare": dict(fare_amount=rows[0]["fare_amount"] + 2 ** -40)})
            for close in (False, True):
                def check(changed):
                    _assert_pilot_result(self, pa.Table.from_pylist(changed, schema=expected.schema), expected,
                                         workflow="taxi", case="default", stage=stage, close=close)
                check([dict(row, **({"distance_km": row["distance_km"] * (1 + 1e-12)}
                                    if "distance_km" in row else {})) for row in rows])
                for label, change in mutations.items():
                    with self.subTest(stage=stage, close=close, mutation=label), self.assertRaises(AssertionError):
                        check([dict(rows[0], **change), *rows[1:]])

    def test_complete_and_chained_runs_reject_wrong_values(self):
        """The runner compares the complete form's runs and the named form's chained run by value.

        A stand-in Session returns the stored answer in every run but one, where one fare,
        distance or pickup point is changed; that run fails. The stored answer passes.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq
        import wkb_emptiness_file_fixture as wkb
        from tests.test_cugeo import PILOT_EXPECTED, PILOT_RUNS, _run_pilot_form

        class Session:
            def __init__(self, answers):
                self.answers = list(answers)

            def sql(self, query, *, tables, geometry_encoding):
                return self.answers.pop(0)

            def table_from_arrow(self, table):
                return table

        for form, stage in (("complete", "complete"), ("staged", "final")):
            expected = pq.read_table(fixture.FIXTURE / f"default-{stage}.parquet")
            rows = expected.to_pylist()
            wrong = {"fare": [dict(rows[0], fare_amount=999.0), *rows[1:]],
                     "distance": [dict(rows[0], distance_km=999.0), *rows[1:]],
                     "moved pickup": [dict(rows[0], geometry=wkb.point((0.0, 0.0))), *rows[1:]]}
            runs = PILOT_RUNS if form == "complete" else ("chained",)
            with mock.patch.dict(PILOT_EXPECTED, {"taxi": {}}):
                def run(answers):
                    return _run_pilot_form(self, Session(answers), workflow="taxi", case="default", form=form,
                                           tables={}, queries=[(stage, None, "unused")])
                self.assertEqual({name: set(done) for name, done in run([expected, expected]).items()},
                                 {name: {stage} for name in PILOT_RUNS})
                for label, changed in wrong.items():
                    table = pa.Table.from_pylist(changed, schema=expected.schema)
                    for failing in runs:
                        answers = [table if name == failing else expected for name in PILOT_RUNS]
                        with self.subTest(form=form, run=failing, mutation=label), \
                                self.assertRaises(AssertionError):
                            run(answers)

    def test_missing_answer_undeclared_stage_and_zero_outputs_fail(self):
        import pyarrow.parquet as pq
        from tests.test_cugeo import _assert_pilot_result, _run_pilot_form

        expected = pq.read_table(fixture.FIXTURE / "default-final.parquet")

        def check(**options):
            _assert_pilot_result(self, expected, expected, workflow="taxi",
                                 **dict(dict(case="default", stage="final"), **options))
        check()
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "taxi"
            shutil.copytree(fixture.FIXTURE, missing)
            (missing / "default-final.parquet").unlink()
            with mock.patch.object(fixture, "FIXTURE", missing), self.assertRaises(FileNotFoundError):
                check()
        for options in (dict(stage="undeclared"), dict(case="undeclared")):
            with self.subTest(**options), self.assertRaises(AssertionError):
                check(**options)
        with self.assertRaises(AssertionError):
            _run_pilot_form(self, None, workflow="taxi", case="default", tables={}, form="staged", queries=[])


if __name__ == "__main__":
    unittest.main()
