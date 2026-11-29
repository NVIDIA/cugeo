# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier tiny projected taxi reverse-geocoding public Session characterization; GPU admission required.

Every case runs the complete statement and the named stages (ST_Transform to EPSG:32618, then planar
KNN) against the stored PostGIS answers. ``PILOT_EXPECTED`` and, on a native build without
cugeo-proj, ``PILOT_TRANSFORM_GAPS`` in tests/test_cugeo.py record the outcome of each stage; any
other outcome fails.
"""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import taxi_projected_file_fixture as fixture

WORKFLOW = "taxi_projected"


def _run_forms(test, form):
    import cugeo.geometry as geo
    from tests.test_cugeo import _pilot_queries, _pilot_sources, _run_pilot_form

    cases = fixture.check_assets()["cases"]
    test.assertTrue(cases, "no projected taxi cases")
    results = {}
    for case in cases:
        with test.subTest(case=case["name"]), geo.Session() as session:
            completed = _run_pilot_form(test, session, workflow=WORKFLOW, case=case["name"],
                                        tables=_pilot_sources(WORKFLOW, case), form=form,
                                        queries=_pilot_queries(WORKFLOW, case, form))
            results[case["name"]] = {stage: result.to_arrow() for stage, result in completed["chained"].items()}
    return results


class TaxiProjectedSession(unittest.TestCase):
    def test_complete_full_rows(self):
        _run_forms(self, "complete")

    def test_named_stages_full_rows(self):
        _run_forms(self, "staged")

    def test_complete_and_staged_forms_agree(self):
        """Exact IDs, payloads and WKB between the chained forms; distances within the manifest's tolerance.
        Without cugeo-proj neither chained form reaches its final rows."""
        from tests.test_cugeo import _pilot_close, _pilot_transform_built

        complete, staged = _run_forms(self, "complete"), _run_forms(self, "staged")
        built = _pilot_transform_built()
        for case, _ in fixture.CASES:
            self.assertEqual(("complete" in complete[case], "final" in staged[case]), (built, built))
            if not built:
                continue
            rows = [{row["trip_id"]: row for row in table.to_pylist()}
                    for table in (complete[case]["complete"], staged[case]["final"])]
            self.assertEqual(rows[0].keys(), rows[1].keys())
            for trip, row in rows[0].items():
                other = rows[1][trip]
                self.assertTrue(_pilot_close(row.pop("distance_km"), other.pop("distance_km")))
                self.assertEqual(row, other)

    def test_comparison_rejects_wrong_rows(self):
        """A wrong nearest row, a missing or duplicated pair, a distance or projected ordinate outside its
        tolerance, a swapped pickup address and a wrong payload fail; the stored answers, and values
        inside the tolerances, pass. Exact (isolated) and recomputed (``close``) comparisons both run."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        import wkb_emptiness_file_fixture as wkb
        from tests.test_cugeo import _assert_pilot_fixture_mutations, _assert_pilot_result

        cases = fixture.check_assets()["cases"]
        _assert_pilot_fixture_mutations(self, workflow=WORKFLOW, fixture=fixture, cases=cases, stages=fixture.STAGES)

        def moved(blob, dx):
            x, y = fixture.spherical._xy(blob)
            return wkb.point((x + dx, y))

        def by(rows, key, value):
            return next(i for i, row in enumerate(rows) if row[key] == value)

        def mutate(rows, index, **values):
            changed = [dict(row) for row in rows]
            changed[index].update(values)
            return changed

        for stage in ("projected_pickups", "nearest_address", "nearest_pickup", "final", "complete"):
            expected = pq.read_table(fixture.FIXTURE / f"default-{stage}.parquet")
            rows = expected.to_pylist()
            passing, failing = [rows], {"missing pair": rows[1:], "duplicated pair": rows + rows[:1]}
            if stage == "projected_pickups":
                passing.append(mutate(rows, 0, geometry=moved(rows[0]["geometry"], 1e-7)))
                failing["ordinate outside 1e-6 m"] = mutate(rows, 0, geometry=moved(rows[0]["geometry"], 1e-5))
            if stage == "nearest_address":
                failing["wrong nearest address"] = mutate(rows, by(rows, "trip_id", 104), address_id=33)
            if stage == "nearest_pickup":
                failing["wrong nearest pickup"] = mutate(rows, by(rows, "address_id", 22), trip_id=103)
            if "distance_km" in rows[0]:
                passing.append([dict(row, distance_km=row["distance_km"] * (1 + 1e-12)) for row in rows])
                failing["distance outside the tolerance"] = mutate(rows, 0, distance_km=rows[0]["distance_km"] * (1 + 1e-6))
            if "pickup_address" in rows[0]:
                i, j = by(rows, "trip_id", 102), by(rows, "trip_id", 104)
                swapped = mutate(rows, i, pickup_address=rows[j]["pickup_address"])
                swapped[j]["pickup_address"] = rows[i]["pickup_address"]
                failing["swapped pickup address"] = swapped
                failing["fare"] = mutate(rows, 0, fare_amount=rows[0]["fare_amount"] + 2 ** -40)
            for close in (False, True):
                def check(changed):
                    _assert_pilot_result(self, pa.Table.from_pylist(changed, schema=expected.schema), expected,
                                         workflow=WORKFLOW, case="default", stage=stage, close=close)
                for changed in passing:
                    check(changed)
                for label, changed in failing.items():
                    with self.subTest(stage=stage, close=close, mutation=label), self.assertRaises(AssertionError):
                        check(changed)


if __name__ == "__main__":
    unittest.main()
