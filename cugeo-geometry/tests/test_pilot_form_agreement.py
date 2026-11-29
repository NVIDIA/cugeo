# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier agreement of the complete and named forms of the workflows that execute both; GPU admission required.

A case in which a known capability gap refuses a form is not compared; the test
prints which forms completed and fails when no case completed both.
"""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

WORKFLOWS = ("insurance", "habitat", "retail")


def tables_agree(actual, expected):
    """Whether two result tables hold the same rows under the shared pilot contracts.

    Column names, non-floating scalars and multiplicity are exact; a floating-point
    value is within ``PILOT_CLOSE`` (``_pilot_close``); an areal geometry matches by
    type, member count and rings within ``PILOT_CLOSE`` (``_pilot_geometry_close``),
    any other geometry by WKB bytes.
    """
    import pyarrow as pa
    from tests.test_cugeo import _pilot_bijection, _pilot_close, _pilot_geometry_close

    if actual.column_names != expected.column_names or actual.num_rows != expected.num_rows:
        return False
    names = actual.column_names
    floats = [n for n in names if pa.types.is_floating(actual.schema.field(n).type)]
    geometry = [n for n in names if n in ("geom", "geometry")]
    exact = [n for n in names if n not in floats and n not in geometry]

    def groups(table):
        result = {}
        for row in table.to_pylist():
            result.setdefault(tuple(row[n] for n in exact), []).append(row)
        return result

    observed, wanted = groups(actual), groups(expected)
    if set(observed) != set(wanted):
        return False

    def same(a, b):
        return (all(_pilot_close(a[n], b[n]) for n in floats) and
                all(_pilot_geometry_close(a[n], b[n]) for n in geometry))

    return all(len(observed[key]) == len(rows) and
               _pilot_bijection([[j for j, a in enumerate(observed[key]) if same(a, row)] for row in rows])
               for key, rows in wanted.items())


class TablesAgree(unittest.TestCase):
    """Host controls of ``tables_agree``: each corruption is rejected, each legal difference accepted."""

    @staticmethod
    def table(ids=(1, 2), ratio=(0.25, 0.5), shift=(0.0, 0.0), ring_start=0):
        import struct
        import pyarrow as pa

        def polygon(dx):
            ring = [(dx, 0.0), (dx + 4.0, 0.0), (dx + 4.0, 4.0), (dx, 4.0)]
            ring = ring[ring_start:] + ring[:ring_start]
            ring.append(ring[0])
            return (struct.pack("<BII", 1, 3, 1) + struct.pack("<I", len(ring)) +
                    b"".join(struct.pack("<dd", x, y) for x, y in ring))
        return pa.table({"parcel_id": pa.array(ids, pa.int64()), "ratio": pa.array(ratio, pa.float64()),
                         "geom": pa.array([polygon(10.0 * i + shift[i % 2]) for i in range(len(ids))], pa.binary())})

    def test_legal_differences_agree(self):
        import math
        base = self.table()
        self.assertTrue(tables_agree(base, self.table()))
        self.assertTrue(tables_agree(base, self.table(ratio=(math.nextafter(0.25, 1.0), 0.5))))
        self.assertTrue(tables_agree(base, self.table(ring_start=2)))

    def test_corruptions_are_rejected(self):
        base = self.table()
        for label, other in (("payload id", self.table(ids=(1, 3))),
                             ("geometry association", self.table(ids=(2, 1), ratio=(0.5, 0.25))),
                             ("float value", self.table(ratio=(0.26, 0.5))),
                             ("displaced geometry", self.table(shift=(1.0e5, 0.0))),
                             ("duplicate row", self.table(ids=(1, 2, 2), ratio=(0.25, 0.5, 0.5))),
                             ("missing row", self.table(ids=(1,), ratio=(0.25,)))):
            with self.subTest(label):
                self.assertFalse(tables_agree(base, other))


class FormAgreement(unittest.TestCase):
    def test_complete_and_named_forms_return_the_same_rows(self):
        import cugeo.geometry as geo
        from tests.test_cugeo import _pilot_owners, _pilot_queries, _pilot_sources, _run_pilot_form

        compared = 0
        for workflow in WORKFLOWS:
            owner = _pilot_owners()[workflow]
            final = owner.STAGES[-1]
            for case in owner.check_assets()["cases"]:
                rows = {}
                for form in ("complete", "staged"):
                    with self.subTest(workflow=workflow, case=case["name"], form=form), geo.Session() as session:
                        completed = _run_pilot_form(self, session, workflow=workflow, case=case["name"],
                                                    tables=_pilot_sources(workflow, case), form=form,
                                                    queries=_pilot_queries(workflow, case, form))
                        if final in completed["chained"]:
                            rows[form] = completed["chained"][final].to_arrow()
                print(f"{workflow} {case['name']}: completed forms {sorted(rows)}", flush=True)
                if len(rows) == 2:
                    compared += 1
                    self.assertTrue(tables_agree(rows["complete"], rows["staged"]),
                                    f"{workflow} {case['name']}: the forms return different rows")
        self.assertGreater(compared, 0, "no workflow completed both forms")


if __name__ == "__main__":
    unittest.main()
