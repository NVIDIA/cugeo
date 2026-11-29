# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier native host utilities against pinned independent complete results."""

import ctypes as ct
import inspect
import json
import math
from pathlib import Path
import unittest

from cugeo.raster import Affine, CRS, CugeoRasterError, UnsupportedError
from cugeo.raster.warp import aligned_target, transform_bounds
from cugeo.raster._ffi.errors import error_record
from cugeo.raster._ffi.facade import library
from cugeo.raster._ffi.structures import _Grid


FIXTURE = Path(__file__).resolve().parents[1] / "tests/data/grid_utilities.json"


class GridUtilities(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads(FIXTURE.read_text())
        if not cls.cases["alignment"] or not cls.cases["envelopes"]:
            raise RuntimeError("empty independent utility fixtures")

    def test_aligned_reference(self):
        for case in self.cases["alignment"]:
            with self.subTest(case=case["name"]):
                actual = aligned_target(Affine.from_gdal(*case["transform"]),
                                        case["width"], case["height"], case["resolution"])
                self.assertIs(type(actual[0]), Affine)
                self.assertIs(type(actual[1]), int)
                self.assertEqual(actual[1:], (case["expected_width"], case["expected_height"]))
                self.assertEqual(actual[0].to_gdal(), tuple(case["expected"]))
                expected = Affine.from_gdal(*case["expected"])
                w, h = actual[1:]
                for offset, rows, cols in ((0, h+1, w+1), (.5, h, w)):
                    for row in range(rows):
                        for col in range(cols):
                            point = (col+offset, row+offset)
                            self.assertEqual(actual[0] @ point, expected @ point)

    def test_bounds_reference(self):
        for case in self.cases["envelopes"]:
            with self.subTest(case=case["name"], density=case["densify_pts"]):
                actual = transform_bounds(self.cases["crs"][str(case["source"])],
                                          self.cases["crs"][str(case["target"])],
                                          *case["bounds"], case["densify_pts"])
                self.assertIs(type(actual), tuple)
                self.assertEqual(len(actual), 4)
                for a, b in zip(actual, case["expected"]):
                    self.assertIs(type(a), float)
                    self.assertLessEqual(abs(a-b), case["atol"]+1e-12*abs(b))

    def test_defaults_and_canonical_values(self):
        self.assertEqual(str(inspect.signature(aligned_target)), "(transform, width, height, resolution)")
        self.assertEqual(str(inspect.signature(transform_bounds)),
                         "(src_crs, dst_crs, left, bottom, right, top, densify_pts=21)")
        self.assertEqual(transform_bounds(CRS.from_epsg(4326), 32631, -2, 35, 9, 65),
                         transform_bounds("OGC:CRS84", {"proj": "utm", "zone": 31, "datum": "WGS84"},
                                          -2, 35, 9, 65, 21))

    def test_invalid_inputs(self):
        for args in [(Affine.identity(), True, 1, 1), ((1, 0, 0, 0, -1, 0), 1, 1, 1),
                     (Affine.identity(), 0, 1, 1)]:
            with self.subTest(args=args), self.assertRaises((ValueError, TypeError)):
                aligned_target(*args)
        for res in (0, -1, math.inf, math.nan, (1, 0), (-1, 1)):
            with self.subTest(res=res), self.assertRaises(CugeoRasterError) as caught:
                aligned_target(Affine(1, 0, 0, 0, -1, 1), 2, 3, res)
            self.assertEqual(caught.exception.code, 1)
        for bounds in ((0, 2, 1, 1), (2, 0, 1, 1), (0, 0, math.inf, 1)):
            with self.subTest(bounds=bounds), self.assertRaises(CugeoRasterError) as caught:
                transform_bounds(32631, 32631, *bounds)
            self.assertEqual(caught.exception.code, 1)
        for n in (-1, True, 1.5):
            with self.subTest(n=n), self.assertRaises((ValueError, TypeError)):
                transform_bounds(4326, 32631, 0, 0, 1, 1, n)
        with self.assertRaises(CugeoRasterError) as caught:
            transform_bounds(32633, 4326, 500000, 0, 500000, 0, 1)
        self.assertEqual(caught.exception.code, 1)

    def test_capability_refusals(self):
        for transform in (Affine(1, .1, 0, 0, -1, 1), Affine(-1, 0, 0, 0, -1, 1), Affine.identity()):
            with self.subTest(transform=transform), self.assertRaises(UnsupportedError) as caught:
                aligned_target(transform, 2, 3, 1)
            self.assertEqual(caught.exception.code, 2)
        for source, target, bounds in [
            (4326, 32631, (170, 20, -170, 30)),
            (4326, 32631, (181, 20, 182, 30)),
            (4326, 32631, (0, 85, 1, 90)),
            (4326, 32631, (-88, -1, 94, 1)),
            (32631, 4326, (-1e12, -1e12, 1e12, 1e12)),
            (4326, 3035, (-10, 35, 30, 70)),
            (4326, 4979, (0, 0, 1, 1)),
        ]:
            with self.subTest(source=source, target=target, bounds=bounds), self.assertRaises(UnsupportedError) as caught:
                transform_bounds(source, target, *bounds)
            self.assertEqual(caught.exception.code, 2)

    def test_resource_failures(self):
        with self.assertRaises(CugeoRasterError) as caught:
            aligned_target(Affine(1e300, 0, 0, 0, -1e300, 0), 1000000000, 1, 1)
        self.assertEqual(caught.exception.code, 3)
        with self.assertRaises(CugeoRasterError) as caught:
            transform_bounds(32631, 32631, 0, 0, 1, 1, (1 << 64)-1)
        self.assertEqual(caught.exception.code, 8)

    def test_native_failure_outputs(self):
        error = error_record()
        output = _Grid(ct.sizeof(_Grid), 0, 17, 29, (ct.c_double * 6)(*([7]*6)))
        code = library().cugeo_raster_aligned_target(None, 1, 1, ct.byref(output), ct.byref(error))
        self.assertEqual((code, error.code), (1, 1))
        self.assertEqual((output.width, output.height, tuple(output.transform)), (0, 0, (0,)*6))
        bounds = (ct.c_double * 4)(0, 0, 1, 1)
        result = (ct.c_double * 4)(7, 7, 7, 7)
        code = library().cugeo_raster_transform_bounds(b"EPSG:4326", b"EPSG:32631", bounds,
                                                       (1 << 64)-1, result, ct.byref(error))
        self.assertEqual((code, error.code), (8, 8))
        self.assertEqual(tuple(result), (0,)*4)
        for source, target, values, expected in [
            (None, b"EPSG:32631", (0, 0, 1, 1), 1),
            (b"invalid-crs", b"EPSG:32631", (0, 0, 1, 1), 1),
            (b"EPSG:4326", b"EPSG:3035", (-10, 35, 30, 70), 2),
            (b"EPSG:4326", b"EPSG:32631", (0, 0, 1, math.nan), 1),
        ]:
            with self.subTest(source=source, target=target, values=values):
                result = (ct.c_double * 4)(7, 7, 7, 7)
                code = library().cugeo_raster_transform_bounds(
                    source, target, (ct.c_double * 4)(*values), 21, result, ct.byref(error))
                self.assertEqual((code, error.code), (expected, expected))
                self.assertEqual(tuple(result), (0,)*4)


if __name__ == "__main__":
    unittest.main()
