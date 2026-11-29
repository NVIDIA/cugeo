# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU result-lifetime and qualification controls, not CUDA acceptance.

The public single-granule execution boundary returns host fixtures for these
iteration controls. No native cleanup or numerical qualification is claimed.
"""

import gc
import hashlib
import json
import unittest
import weakref
from contextlib import closing
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import multigranule
import check_multigranule
from run import OutputDemand


class HostPlane:
    def __init__(self, values):
        self.values = np.asarray(values)

    def get(self, *, stream):
        return self.values.copy()


class GranuleResults(unittest.TestCase):
    def setUp(self):
        self.demand = OutputDemand(("bilinear",), ("surface",), False)
        self.stream = object()
        self.clock = 0
        self.references = []
        self.configs = tuple(
            {
                "calibration": {"band": band},
                "destination": {"width": 2, "height": 2},
                "spacecraft": "S2B",
                "l1c": {},
                "geometry": {},
                "visibility_km": 40,
                "resolution": 10 if band == "B04" else 20,
                "paths": {"granule": "original", "dem": "dem", "lut": "lut.atm"},
            }
            for band in ("B04", "B8A", "B12")
        )
        self.observations = [
            {
                "product_id": "original",
                "observation_index": index,
                "inputs": [],
                "configurations": self.configs,
            }
            for index in range(2)
        ]
        self.resources = SimpleNamespace(
            tables=SimpleNamespace(receipt=lambda: {}),
            register=lambda configs: None,
            receipt=lambda before: {"work": {}, "after": {}},
        )
        self.pool = SimpleNamespace(
            used_bytes=lambda: sum(
                ref().values.nbytes for ref in self.references if ref() is not None
            ),
            total_bytes=lambda: 0,
        )
        self.enterContext(patch.object(multigranule, "run_multiband_files", self.produce))
        self.enterContext(
            patch.object(multigranule.time, "monotonic", lambda: self.clock)
        )
        self.enterContext(patch.object(multigranule.cp.cuda.nvtx, "RangePush"))
        self.enterContext(patch.object(multigranule.cp.cuda.nvtx, "RangePop"))
        self.enterContext(
            patch.object(
                check_multigranule.cp, "get_default_memory_pool", return_value=self.pool
            )
        )
        self.enterContext(
            patch.object(
                multigranule.cp.cuda,
                "Stream",
                side_effect=AssertionError("CUDA forbidden"),
            )
        )

    def produce(self, configs, **kwargs):
        self.clock += 3
        products, grids, receipts = {}, {}, {}
        for config in configs:
            band = config["calibration"]["band"]
            surface = HostPlane(np.array([[0.1, np.nan], [0.3, 0.4]], np.float32))
            self.references.append(weakref.ref(surface))
            products[band] = {
                "bilinear": {
                    "surface": surface,
                    "status": HostPlane(np.array([[0, 1], [0, 0]], np.uint8)),
                    "validity": HostPlane(np.array([13], np.uint8)),
                }
            }
            grids[band] = np.ones((3, 2, 2))
            receipts[band] = {
                "source_solar": "l1c-grid-or-mean",
                "ordering": "ortho-first",
            }
        return (
            products,
            grids,
            {
                "band_receipts": receipts,
                "diagnostic_visibility": {"bilinear": np.ones((2, 2))},
            },
        )

    def iterate(self, observations=None):
        return multigranule.iter_multigranule(
            self.observations if observations is None else observations,
            stream=self.stream,
            lut_resources=self.resources,
            output_demand=self.demand,
        )

    def test_resident_results_survive_close_without_download_or_consumption(self):
        with patch.object(
            HostPlane, "get", side_effect=AssertionError("Implicit download")
        ):
            with closing(self.iterate()) as results:
                result = next(results)
            self.assertEqual(result["product_id"], "original")
            self.assertEqual(result["observation_index"], 0)
            np.testing.assert_array_equal(result["grids"]["B04"], np.ones((3, 2, 2)))
            self.assertIn("diagnostic_visibility", result["receipt"])
        np.testing.assert_array_equal(
            result["products"]["B04"]["bilinear"]["surface"].get(stream=self.stream),
            np.array([[0.1, np.nan], [0.3, 0.4]], np.float32),
        )

    def test_suspended_iterator_retains_no_result_and_caller_may_retain(self):
        results = self.iterate()
        self.addCleanup(results.close)
        first = next(results)
        retained = first["products"]["B04"]["bilinear"]["surface"]
        refs = tuple(self.references)
        del first
        gc.collect()
        self.assertIs(refs[0](), retained)
        self.assertTrue(all(ref() is None for ref in refs[1:]))
        second = next(results)
        self.assertEqual(second["observation_index"], 1)
        with self.assertRaises(StopIteration):
            next(results)
        self.assertEqual(retained.values[1, 1], np.float32(0.4))
        del retained, second
        gc.collect()
        self.assertTrue(all(ref() is None for ref in self.references))

    def test_processing_time_excludes_time_spent_by_caller(self):
        with closing(self.iterate()) as results:
            first = next(results)
            self.clock += 100
            second = next(results)
        self.assertEqual(first["processing_seconds"], 3)
        self.assertEqual(second["processing_seconds"], 3)

    def test_empty_or_later_invalid_request_precedes_registration(self):
        bad = deepcopy(self.observations)
        bad[1]["configurations"] = ()
        for observations in ([], bad):
            with self.subTest(observations=observations):
                with patch.object(
                    self.resources, "register", side_effect=AssertionError("Input work")
                ):
                    with self.assertRaises(ValueError):
                        next(self.iterate(observations))

    def test_later_producer_failure_keeps_retained_result_usable(self):
        class Rejected(Exception):
            pass

        def fail_later(configs, **kwargs):
            if self.references:
                raise Rejected
            return self.produce(configs, **kwargs)

        with patch.object(multigranule, "run_multiband_files", fail_later):
            results = self.iterate()
            first = next(results)
            with self.assertRaises(Rejected):
                next(results)
        self.assertEqual(
            first["products"]["B04"]["bilinear"]["surface"].values[0, 0],
            np.float32(0.1),
        )

    def qualify(self):
        return check_multigranule.qualify_multigranule(
            self.observations,
            stream=self.stream,
            lut_resources=self.resources,
            output_demand=self.demand,
        )

    def test_qualification_retains_only_json_and_checks_every_result(self):
        report = self.qualify()
        json.dumps(report)
        self.assertEqual(
            [r["observation_index"] for r in report["observations"]], [0, 1]
        )
        surface = np.array([[0.1, np.nan], [0.3, 0.4]], np.float32)
        for row in report["observations"]:
            self.assertEqual(row["caller_pool_used_bytes_after_release"], 0)
            for band in ("B04", "B8A", "B12"):
                output = row["outputs"]["integrity"][band]["bilinear"]
                self.assertEqual(output["finite_surface_pixels"], 3)
                self.assertEqual(
                    output["arrays"]["surface"]["sha256"],
                    hashlib.sha256(surface.tobytes()).hexdigest(),
                )
            self.assertNotIn("diagnostic_visibility", row["receipt"])
        gc.collect()
        self.assertTrue(all(ref() is None for ref in self.references))

    def test_qualification_failure_closes_iteration_and_releases_results(self):
        class Rejected(Exception):
            pass

        iterator = self.iterate()
        with (
            patch.object(HostPlane, "get", side_effect=Rejected),
            patch.object(check_multigranule, "iter_multigranule", return_value=iterator),
        ):
            with self.assertRaises(Rejected):
                self.qualify()
        self.assertIsNone(iterator.gi_frame)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in self.references))

    def test_qualification_time_is_separate_from_completed_processing(self):
        def download(plane, *, stream):
            self.clock += 7
            return plane.values.copy()

        with patch.object(HostPlane, "get", download):
            report = self.qualify()
        for row in report["observations"]:
            self.assertEqual(row["processing_seconds"], 3)
            self.assertGreater(row["qualification_seconds"], 0)


class IntegrityChecks(unittest.TestCase):
    def fixture(self):
        demand = OutputDemand(("bilinear",), ("surface",), False)
        config = {"calibration": {"band": "B04"}}
        receipt = {
            "band_receipts": {
                "B04": {"source_solar": "l1c-grid-or-mean", "ordering": "ortho-first"}
            }
        }
        arrays = {
            "surface": HostPlane(np.array([[0.1, np.nan], [0.3, 0.4]], np.float32)),
            "status": HostPlane(np.array([[0, 1], [0, 0]], np.uint8)),
            "validity": HostPlane(np.array([13], np.uint8)),
        }
        return [config], {"B04": {"bilinear": arrays}}, {}, receipt, demand

    def test_bad_inventory_empty_population_and_inconsistent_masks_fail(self):
        for change in (
            "band",
            "mode",
            "missing",
            "extra",
            "empty",
            "status",
            "validity",
        ):
            with self.subTest(change=change):
                configs, products, grids, receipt, demand = self.fixture()
                arrays = products["B04"]["bilinear"]
                if change == "band":
                    products.clear()
                elif change == "mode":
                    products["B04"].clear()
                elif change == "missing":
                    arrays.pop("surface")
                elif change == "extra":
                    arrays["encoded"] = HostPlane(np.zeros((2, 2)))
                elif change == "empty":
                    arrays["surface"].values[:] = np.nan
                elif change == "status":
                    arrays["status"].values[0, 0] = 1
                else:
                    arrays["validity"].values[0] ^= 1
                with self.assertRaises((ValueError, AssertionError)):
                    check_multigranule.inspect_outputs(
                        configs,
                        products,
                        grids,
                        receipt,
                        stream=None,
                        output_demand=demand,
                    )


if __name__ == "__main__":
    unittest.main()
