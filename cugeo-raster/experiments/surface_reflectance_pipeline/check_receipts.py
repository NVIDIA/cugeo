# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU resource receipt controls; no native numerical acceptance."""

import unittest
from copy import deepcopy
import run as pipeline
from check import check_operation_receipt


class ReceiptChecks(unittest.TestCase):
    def fixture(self, correction, diagnostics):
        demand = pipeline.OutputDemand(
            ("nearest", "bilinear") if diagnostics else ("bilinear",),
            ("surface", "encoded") if diagnostics else ("surface",),
            diagnostics,
        )
        modes = len(demand.resampling)
        observed = pipeline.operations()
        observed.update(
            lut_uploads=[{"bytes": 172032}] * modes,
            toa_warp_modes=[list(demand.resampling)],
            surface_warp_modes=[[m] for m in demand.resampling],
        )
        receipt = {
            "ordering": "source-first",
            "correction": correction,
            "spatial_geometry": {
                "terrain_illumination_preparations": int(correction != "flat")
            },
            "field_h2d_bytes": {},
            "explicit_field_h2d_bytes": 0,
            "explicit_lut_h2d_bytes": modes * 172032,
            "operations": observed,
        }
        return receipt, demand

    def test_legitimate_default_selected_flat_terrain(self):
        for correction in ("flat", "terrain"):
            for diagnostics in (False, True):
                with self.subTest(correction=correction, diagnostics=diagnostics):
                    check_operation_receipt(*self.fixture(correction, diagnostics))

    def test_missing_and_changed_resource_evidence_rejects(self):
        receipt, demand = self.fixture("terrain", False)
        for key in receipt:
            bad = deepcopy(receipt)
            del bad[key]
            with self.subTest(missing=key), self.assertRaises((KeyError, ValueError)):
                check_operation_receipt(bad, demand)
        receipt["explicit_field_h2d_bytes"] = 1
        with self.assertRaises(ValueError):
            check_operation_receipt(receipt, demand)

    def test_flat_needless_terrain_preparation_rejects(self):
        receipt, demand = self.fixture("flat", False)
        receipt["spatial_geometry"]["terrain_illumination_preparations"] = 1
        with self.assertRaises(ValueError):
            check_operation_receipt(receipt, demand)

    def test_missing_or_repeated_requested_work_rejects(self):
        receipt, demand = self.fixture("terrain", True)
        for key, value in (
            ("lut_uploads", []),
            ("toa_warp_modes", []),
            ("surface_warp_modes", []),
        ):
            with self.subTest(operation=key):
                bad = deepcopy(receipt)
                bad["operations"][key] = value
                with self.assertRaises(ValueError):
                    check_operation_receipt(bad, demand)


if __name__ == "__main__":
    unittest.main()
