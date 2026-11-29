# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier tiny corridor flood priority public Session characterization; GPU admission required.

Classified failures are reported separately from independently checked
successful outputs. The retained answers carry the witnesses the workflow
needs: a vegetation line the polygonal overlay drops, identical-WKB sources
that keep both fragments, a pole joined once per priority buffer, a clip that
is a GeometryCollection, and flood zones that only touch.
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
import corridor_flood_priority_file_fixture as fixture
import geometry_makevalid_oracle as wkb_reader
from tests.test_pilot_form_agreement import tables_agree


def _run_forms(test, form):
    import cugeo.geometry as geo
    from tests.test_cugeo import _pilot_queries, _pilot_sources, _run_pilot_form

    cases = fixture.check_assets()["cases"]
    test.assertTrue(cases, "no pilot cases")
    results = {}
    for case in cases:
        with test.subTest(case=case["name"]), geo.Session() as session:
            completed = _run_pilot_form(test, session, workflow="corridor", case=case["name"],
                                        tables=_pilot_sources("corridor", case), form=form,
                                        queries=_pilot_queries("corridor", case, form))
            results[case["name"]] = {stage: result.to_arrow() for stage, result in completed["chained"].items()}
    return results


def _answer(case, name):
    import pyarrow.parquet as pq

    return pq.read_table(fixture.FIXTURE / f"{case}-{name}.parquet").to_pylist()


class CorridorSession(unittest.TestCase):
    def test_complete_full_rows(self):
        _run_forms(self, "complete")

    def test_named_stages_full_rows(self):
        _run_forms(self, "staged")

    def test_complete_and_staged_forms_agree_when_both_complete(self):
        """Exact IDs, payloads and multiplicity, and geometry within the shared overlay contract, between the chained forms."""
        complete, staged = _run_forms(self, "complete"), _run_forms(self, "staged")
        for case, *_ in fixture.CASES:
            ended = ("complete" in complete[case], "priority" in staged[case])
            print(f"corridor {case}: complete form completed={ended[0]}, "
                  f"staged priority completed={ended[1]}", flush=True)
            if all(ended):
                self.assertTrue(tables_agree(complete[case]["complete"], staged[case]["priority"]),
                                f"corridor {case}: the forms return different rows")


class CorridorAnswers(unittest.TestCase):
    """Host checks of the retained answers and the shared comparison; no GPU."""

    def test_retained_cases_carry_their_witnesses(self):
        default = {name: _answer("default", name) for name in fixture._answers("default")}
        self.assertTrue(all(default[stage] for stage in fixture.STAGES))
        poles = [row["pole_id"] for row in default["near_priority_poles"]]
        joined = [row["pole_id"] for row in default["wrong_pole_join"]]
        self.assertEqual(len(poles), len(set(poles)))
        self.assertGreater(joined.count(poles[0]), 1)
        self.assertNotIn(1, [row["veg_id"] for row in default["vegetation_in_corridor"]])
        self.assertIn(1, [row["veg_id"] for row in default["wrong_unclipped_vegetation"]])
        self.assertIn(1, [row["veg_id"] for row in default["wrong_line_priority"]])
        sources = Counter(row["veg_id"] for row in default["priority"])
        self.assertEqual(sources[2], sources[8])
        self.assertGreater(sources[2], 1)
        clip = {name: _answer("clip_touch", name) for name in fixture._answers("clip_touch")}
        clipped = wkb_reader.decode(clip["clipped_corridor"][0]["geometry"].hex())
        self.assertEqual(clipped[0], 7)
        self.assertIn(2, [member[0] for member in clipped[3]])
        self.assertEqual((clip["admin_corridor"], clip["priority"], clip["near_priority_poles"]), ([], [], []))
        edge = {name: _answer("edge_flood", name) for name in fixture._answers("edge_flood")}
        self.assertTrue(edge["vegetation_in_corridor"])
        self.assertEqual((edge["priority"], edge["near_priority_poles"]), ([], []))
        self.assertEqual({wkb_reader.decode(row["geometry"].hex())[0] for row in edge["wrong_line_priority"]}, {2})
        for case in fixture.check_assets()["cases"]:
            self.assertEqual(case["declared_empty"], case["rows"]["priority"] == 0)
            self.assertEqual(_answer(case["name"], "complete"), _answer(case["name"], "priority"))

    def test_comparison_rejects_valid_wrong_rows_and_restores(self):
        from tests.test_cugeo import _assert_pilot_fixture_mutations

        _assert_pilot_fixture_mutations(self, workflow="corridor", fixture=fixture,
                                        cases=fixture.check_assets()["cases"], stages=fixture.STAGES)

    def test_wrong_compositions_are_not_the_answer_they_control(self):
        import pyarrow.parquet as pq
        from tests.test_cugeo import _assert_pilot_result

        controlled = 0
        for case, controls in fixture.CASE_CONTROLS.items():
            for control in controls:
                stage = fixture.GUARDS[control]
                expected = pq.read_table(fixture.FIXTURE / f"{case}-{stage}.parquet")
                actual = pq.read_table(fixture.FIXTURE / f"{case}-{control}.parquet")
                _assert_pilot_result(self, expected, expected, workflow="corridor", case=case, stage=stage)
                with self.subTest(case=case, control=control), self.assertRaises(AssertionError):
                    _assert_pilot_result(self, actual, expected, workflow="corridor", case=case, stage=stage)
                controlled += 1
        self.assertEqual(controlled, sum(map(len, fixture.CASE_CONTROLS.values())))

    def test_missing_answer_undeclared_stage_and_zero_outputs_fail(self):
        import pyarrow.parquet as pq
        from tests.test_cugeo import _assert_pilot_fixture_mutations, _assert_pilot_result, _run_pilot_form

        expected = pq.read_table(fixture.FIXTURE / "default-complete.parquet")

        def check(**options):
            _assert_pilot_result(self, expected, expected, workflow="corridor",
                                 **dict(dict(case="default", stage="complete"), **options))
        check()
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "corridor"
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
            _assert_pilot_fixture_mutations(self, workflow="corridor", fixture=fixture,
                                            cases=fixture.check_assets()["cases"], stages=())
        with self.assertRaises(AssertionError):
            _assert_pilot_fixture_mutations(self, workflow="corridor", fixture=fixture,
                                            cases=[{"name": "clip_touch"}], stages=("priority",))
        with self.assertRaises(AssertionError):
            _run_pilot_form(self, None, workflow="corridor", case="default", tables={},
                            form="staged", queries=[])


if __name__ == "__main__":
    unittest.main()
