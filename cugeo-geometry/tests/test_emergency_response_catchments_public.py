# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier full-row public Session checks for retained emergency response catchments cases.

Complete and chained runs compare every value: floats and coordinates within
``PILOT_CLOSE``. Both forms of a case are compared with the
same retained final answer, which the fixture's offline check holds equal to the
complete answer, so forms that both complete match each other within it.
"""

import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

import cugeo.geometry as geometry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import emergency_response_catchments_file_fixture as fixture
from tests.test_cugeo import PILOT_EXPECTED, _assert_pilot_result, _pilot_queries, _pilot_sources, _run_pilot_form

FINAL = "SELECT district, covered_pairs, covered_area, served_incidents, ST_GeomFromWKB(geometry) AS geom FROM {}"


def _rings_mapped(blob, change):
    """``blob``, a Polygon or MultiPolygon, with ``change`` applied to each closed ring."""
    import pilot_site_file_fixture as site
    import wkb_emptiness_file_fixture as wkb

    parts = [wkb.polygon([change(ring) for ring in part]) for part in site._rings(blob, rectilinear=False)]
    family = struct.unpack_from("<I" if blob[0] == 1 else ">I", blob, 1)[0]
    return parts[0] if family == 3 else wkb.multi(6, parts)


def _shifted(ring):
    start = (ring[0][0] + 1e-3, ring[0][1])
    return [start, *ring[1:-1], start]


def _rotated(ring):
    return [*ring[1:-1], ring[0], ring[1]]


class EmergencyResponseCatchmentsPublic(unittest.TestCase):
    def test_complete_sql_and_named_stages(self):
        for case in fixture.check_assets()["cases"]:
            for form in ("complete", "staged"):
                with self.subTest(case=case["name"], form=form), geometry.Session() as session:
                    _run_pilot_form(self, session, workflow="emergency", case=case["name"],
                                    tables=_pilot_sources("emergency", case), form=form,
                                    queries=_pilot_queries("emergency", case, form))

    def test_recomputed_runs_reject_wrong_compositions(self):
        """Each retained wrong composition, returned by a Session query in place of the final
        stage, fails the complete form, whose runs use the chained comparison; the retained final
        answer passes."""
        compared = 0
        for control, name in fixture.CONTROLS.items():
            for answer, wrong in ((control, True), ("final", False)):
                with self.subTest(control=control, answer=answer), geometry.Session() as session:
                    def run():
                        # The query reads a retained table, not the workflow's SQL, so the
                        # workflow's recorded refusals do not apply to it.
                        with mock.patch.dict(PILOT_EXPECTED, {"emergency": {}}):
                            return _run_pilot_form(
                                self, session, workflow="emergency", case=name, form="complete",
                                tables={"answer": geometry.table_from_file(
                                    fixture.FIXTURE / f"{name}-{answer}.parquet")},
                                queries=[("final", None, FINAL.format("answer"))])
                    if wrong:
                        with self.assertRaises(AssertionError):
                            run()
                    else:
                        run()
                    compared += 1
        self.assertEqual(compared, 2 * len(fixture.CONTROLS))

    def test_comparison_rejects_wrong_compositions_and_restores(self):
        """Host only: each retained wrong composition, a covered pair moved to another district
        and a served incident counted twice fail the comparison their answer passes, in the
        isolated and the chained comparison; a moved vertex fails the chained comparison and
        a rotated ring start passes it."""
        compared = 0
        for case in fixture.check_assets()["cases"]:
            name = case["name"]
            read = lambda answer: pq.read_table(fixture.FIXTURE / f"{name}-{answer}.parquet")

            def check(stage, actual, close):
                _assert_pilot_result(self, actual, read(stage), workflow="emergency",
                                     case=name, stage=stage, close=close)

            wrong = [(control, "final", read(control))
                     for control, owner in fixture.CONTROLS.items() if owner == name]
            coverage = read("coverage").to_pylist()
            if coverage:
                moved = [dict(row) for row in coverage]
                moved[0]["district"] = (moved[0]["district"] + 1) % fixture.DISTRICTS
                wrong.append(("moved_pair", "coverage",
                              pa.Table.from_pylist(moved, schema=read("coverage").schema)))
            served = read("served").to_pylist()
            wrong.append(("duplicate_incident", "served",
                          pa.Table.from_pylist(served + served[:1], schema=read("served").schema)))
            final = read("final").to_pylist()
            if final:
                shifted = [dict(row) for row in final]
                shifted[0]["geometry"] = _rings_mapped(shifted[0]["geometry"], _shifted)
                wrong.append(("moved_vertex", "final", pa.Table.from_pylist(shifted, schema=read("final").schema)))
            for label, stage, table in wrong:
                for close in (False, True):
                    with self.subTest(case=name, wrong=label, close=close):
                        with self.assertRaises(AssertionError):
                            check(stage, table, close)
                        check(stage, read(stage), close)
                        compared += 1
            if final:
                rotated = [dict(row) for row in final]
                rotated[0]["geometry"] = _rings_mapped(rotated[0]["geometry"], _rotated)
                self.assertNotEqual(rotated[0]["geometry"], final[0]["geometry"])
                with self.subTest(case=name, rotated=True):
                    check("final", pa.Table.from_pylist(rotated, schema=read("final").schema), True)
        self.assertGreater(compared, 0)


if __name__ == "__main__":
    unittest.main()
