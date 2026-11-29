# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU controls for standalone and integrated table-work receipts.

Mechanical receipts exercise admission and observed-work partitions only. They
establish no CUDA interpolation, physical geometry or pipeline qualification.
"""

import unittest
from copy import deepcopy
from unittest.mock import patch

import check
import check_receipts as standalone
from check import check_operation_receipt


class TableReceiptChecks(unittest.TestCase):
    def band(self, *, warm):
        receipt, demand = standalone.ReceiptChecks.fixture(self, "terrain", True)
        count = len(demand.resampling)
        uploads = 0 if warm else 1
        receipt["operations"]["lut_uses"] = [{} for _ in range(count)]
        receipt["operations"]["lut_uploads"] = [
            {"bytes": 172032} for _ in range(uploads)
        ]
        receipt["explicit_lut_h2d_bytes"] = uploads * 172032
        receipt["prepared_tables"] = {
            "work": {
                "uploads_completed": uploads,
                "upload_bytes": uploads * 172032,
                "samples_completed": count,
            }
        }
        return receipt, demand

    def test_cached_cold_and_warm_band_work(self):
        for warm in (False, True):
            with self.subTest(warm=warm):
                check_operation_receipt(*self.band(warm=warm))

    def test_cached_uses_samples_and_actual_uploads_are_checked(self):
        for change in ("uses", "samples", "uploads", "bytes"):
            with self.subTest(change=change):
                receipt, demand = self.band(warm=True)
                if change == "uses":
                    receipt["operations"]["lut_uses"].pop()
                elif change == "samples":
                    receipt["prepared_tables"]["work"]["samples_completed"] = 0
                elif change == "uploads":
                    receipt["prepared_tables"]["work"]["uploads_completed"] = 1
                elif change == "bytes":
                    receipt["prepared_tables"]["work"]["upload_bytes"] = 172032
                with self.assertRaises(ValueError):
                    check_operation_receipt(receipt, demand)

    def common(self, *, warm):
        configs = {
            band: {
                "calibration": {"band": band},
                "resolution": 10 if band == "B04" else 20,
                "spacecraft": "S2B",
                "hashes": {"lut": "a" * 64},
            }
            for band in ("B04", "B8A", "B12")
        }

        def work(uploads, samples, ddv, hits):
            return {
                "uploads_completed": uploads,
                "upload_bytes": uploads * 172032,
                "parses_completed": uploads,
                "samples_completed": samples,
                "ddv_completed": ddv,
                "hits": hits,
                "misses": uploads,
            }

        retrieval = work(0 if warm else 2, 0, 2, 2 if warm else 0)
        bands = {
            band: {
                "prepared_tables": {
                    "work": work(
                        0 if warm or band == "B12" else 1,
                        2,
                        0,
                        2 if warm or band == "B12" else 1,
                    )
                }
            }
            for band in configs
        }
        total = {
            name: retrieval[name]
            + sum(row["prepared_tables"]["work"][name] for row in bands.values())
            for name in retrieval
        }
        receipt = {
            "correction": "sequential",
            "correction_preparation": [
                {"bands": list(configs), "terrain_illumination_preparations": 1}
            ],
            "ddv_staging_h2d_bytes": {
                "elevation_km": 0,
                "retrieval_luts": retrieval["upload_bytes"],
            },
            "retrieval_tables": {"work": retrieval},
            "prepared_tables": {"work": total},
        }
        if not warm:
            receipt["prepared_tables"]["closed"] = {}
        return receipt, configs, bands

    def test_root_retrieval_and_band_partitions(self):
        with patch.object(check, "check_geometry_receipt"):
            for warm in (False, True):
                with self.subTest(warm=warm):
                    check.check_preparation(*self.common(warm=warm))

    def test_each_actual_work_partition_is_checked(self):
        with patch.object(check, "check_geometry_receipt"):
            receipt, configs, bands = self.common(warm=True)
            for name in receipt["prepared_tables"]["work"]:
                with self.subTest(counter=name):
                    changed = deepcopy(receipt)
                    changed["prepared_tables"]["work"][name] += 1
                    with self.assertRaises(ValueError):
                        check.check_preparation(changed, configs, bands)

    def test_uncached_retrieval_and_flat_terrain_guards_remain(self):
        with patch.object(check, "check_geometry_receipt"):
            receipt, configs, bands = self.common(warm=False)
            del receipt["prepared_tables"], receipt["retrieval_tables"]
            check.check_preparation(receipt, configs, bands)
            receipt["ddv_staging_h2d_bytes"]["retrieval_luts"] = 0
            with self.assertRaises(ValueError):
                check.check_preparation(receipt, configs, bands)
            receipt["ddv_staging_h2d_bytes"]["retrieval_luts"] = 344064
            receipt["correction"] = "flat"
            with self.assertRaises(ValueError):
                check.check_preparation(receipt, configs, bands)
            receipt["correction_preparation"][0][
                "terrain_illumination_preparations"
            ] = 0
            check.check_preparation(receipt, configs, bands)


if __name__ == "__main__":
    unittest.main()
