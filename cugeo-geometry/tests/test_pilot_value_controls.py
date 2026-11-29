# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only corruption controls of the value comparison that complete forms and chained stages use.

Each retained answer of the eight second-batch workflows passes the comparison
the runner applies to a recomputed stage (``close=True``), and each corruption of
it fails: an integer payload, a floating-point value, a duplicate or missing row,
and every geometry moved by 1e5 units.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

DISPLACEMENT = 1.0e5


class ValueControls(unittest.TestCase):
    def check(self, workflow):
        import pyarrow as pa
        from tests.test_cugeo import _assert_pilot_result, _pilot_moved, _pilot_owners, _pilot_reference

        owner = _pilot_owners()[workflow]
        rejected = 0
        for case in owner.check_assets()["cases"]:
            for stage in owner.STAGES:
                expected = _pilot_reference(workflow, case["name"], stage)[3]
                original = expected.to_pylist()

                def check(actual):
                    _assert_pilot_result(self, actual, expected, workflow=workflow, case=case["name"],
                                         stage=stage, close=True)
                check(expected)
                if not original:
                    continue
                integers = [f.name for f in expected.schema if pa.types.is_integer(f.type)]
                floats = [f.name for f in expected.schema if pa.types.is_floating(f.type)]
                geometries = [i for i, row in enumerate(original)
                              if row.get("geometry") is not None and len(row["geometry"]) > 21]
                mutations = ["duplicate", "missing"]
                mutations += ["payload"] if integers else []
                mutations += ["float"] if floats else []
                mutations += ["displaced"] if geometries else []
                for mutation in mutations:
                    rows = [dict(row) for row in original]
                    if mutation == "duplicate":
                        rows.append(dict(rows[0]))
                    elif mutation == "missing":
                        rows.pop()
                    elif mutation == "payload":
                        rows[0][integers[-1]] = (rows[0][integers[-1]] or 0) + 1
                    elif mutation == "float":
                        rows[0][floats[0]] = (rows[0][floats[0]] or 0.0) * 1.001 + 0.001
                    else:
                        rows[geometries[0]]["geometry"] = _pilot_moved(rows[geometries[0]]["geometry"], DISPLACEMENT)
                    with self.subTest(workflow=workflow, case=case["name"], stage=stage, mutation=mutation):
                        with self.assertRaises(AssertionError):
                            check(pa.Table.from_pylist(rows, schema=expected.schema))
                        rejected += 1
                check(expected)
        self.assertGreater(rejected, 0, workflow)

    def test_flood_exposure(self):
        self.check("flood")

    def test_insurance_flood(self):
        self.check("insurance")

    def test_vegetation_corridor(self):
        self.check("vegetation")

    def test_corridor_flood_priority(self):
        self.check("corridor")

    def test_habitat_corridor_compliance(self):
        self.check("habitat")

    def test_retail_trade_area_screening(self):
        self.check("retail")

    def test_redevelopment_screening(self):
        self.check("redevelopment")

    def test_emergency_response_catchments(self):
        self.check("emergency")


if __name__ == "__main__":
    unittest.main()
