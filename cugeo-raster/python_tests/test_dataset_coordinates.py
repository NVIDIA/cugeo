# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier public helpers: analytic and pinned independent Rasterio oracles."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import cugeo.raster as raster
from scripts.generate_dataset_metadata import tiff
from scripts import generate_dataset_coordinates_reference as reference


class DatasetCoordinates(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.serial = 0

    def reader(self, transform):
        self.serial += 1
        path = Path(self.directory.name) / f"grid-{self.serial}.tif"
        image = {"bands": 1}
        if transform is not None:
            a, b, c, d, e, f = transform
            image["matrix"] = [a, b, 0, c, d, e, 0, f, 0, 0, 1, 0, 0, 0, 0, 1]
        path.write_bytes(tiff([image]))
        reader = raster.open(path)
        self.addCleanup(reader.close)
        return reader

    def test_pinned_reference(self):
        oracle = json.loads(reference.PATH.read_text())
        self.assertEqual(oracle["reference"]["rasterio"], "1.4.4")
        self.assertTrue(oracle["reference"]["linked_gdal"])
        self.assertEqual(oracle["generator_sha256"], hashlib.sha256(Path(reference.__file__).read_bytes()).hexdigest())
        self.assertEqual(oracle["inputs"], reference.cases())
        for kind, cases in oracle["inputs"].items():
            self.assertTrue(cases)
            self.assertEqual(len(cases), len(oracle["outputs"][kind]))
            for case, expected in zip(cases, oracle["outputs"][kind]):
                with self.subTest(kind=kind, case=case), self.reader(case["transform"]) as reader:
                    if kind == "xy":
                        actual = reader.xy(case["row"], case["col"], offset=case["offset"])
                        for value, target in zip(actual, expected):
                            self.assertEqual(np.shape(value), np.shape(target))
                            np.testing.assert_allclose(value, target, rtol=0, atol=1e-12)
                    else:
                        op = {None: None, "floor": math.floor, "ceil": math.ceil, "round": round}[case["op"]]
                        self.assertEqual(reader.index(case["x"], case["y"], op=op), tuple(expected))

    def test_analytic_offsets_full_affine_and_shapes(self):
        reader = self.reader([2, 1, 10, -1, 3, 20])
        # Independent substitution of column=-3.5 and row=2.25.
        base = (5.25, 30.25)
        for offset, delta in {"ul": (0, 0), "ur": (2, -1), "ll": (1, 3),
                              "lr": (3, 2), "center": (1.5, 1)}.items():
            self.assertEqual(reader.xy(2.25, -3.5, offset=offset),
                             (base[0] + delta[0], base[1] + delta[1]))
        for row, col in (([2.25], -3.5), (2.25, [-3.5]), ([2.25], [-3.5])):
            x, y = reader.xy(row, col)
            self.assertEqual((x.dtype, y.dtype), (np.dtype("float64"),) * 2)
            np.testing.assert_array_equal(x, [6.75])
            np.testing.assert_array_equal(y, [31.25])
        x, y = reader.xy(np.float64(2.25), np.int64(-3), offset="ul")
        self.assertIs(type(x), float)
        self.assertIs(type(y), float)
        np.testing.assert_array_equal(reader.xy([0, 1], np.array([3, 8, 4, 9])[::2])[0], [17.5, 20.5])
        subprocess.run([sys.executable, "-c", """
import sys
import cugeo.raster as raster
with raster.open(sys.argv[1]) as reader:
    reader.xy([0, 1], 2)
    reader.index(10, 20)
assert not {'cupy', 'rasterio', 'osgeo', 'cuda.bindings.driver'} & sys.modules.keys()
""", reader.name], check=True)

    def test_empty_broadcasts_and_owned_results(self):
        reader = self.reader([1, 0, 0, 0, 1, 0])
        for row, col in (([], []), ([], 2), (2, []), ([], [2]), ([2], [])):
            x, y = reader.xy(row, col)
            self.assertEqual((x.shape, y.shape), ((0,), (0,)))
            self.assertEqual((x.dtype, y.dtype), (np.dtype("float64"),) * 2)
        x, y = reader.xy([0, -1, 20], 2)
        x[0] = 7
        reader.xy([100, 200], [3, 4])
        self.assertEqual(reader.xy(0, 2), (2.5, .5))
        Path(reader.name).write_bytes(tiff([{"bands": 1, "matrix": [
            2, 0, 0, 10, 0, 3, 0, 20, 0, 0, 1, 0, 0, 0, 0, 1,
        ]}]))
        reader.refresh()
        self.assertEqual(reader.xy(0, 2), (15, 21.5))
        reader.close()
        np.testing.assert_array_equal(x, [7, 2.5, 2.5])
        np.testing.assert_array_equal(y, [.5, -.5, 20.5])
        for call in (lambda: reader.xy(0, 0), lambda: reader.index(0, 0)):
            with self.assertRaises(ValueError):
                call()

    def test_invalid_shapes_types_values_keywords(self):
        reader = self.reader([1, 0, 0, 0, 1, 0])
        class DeviceCoordinates:
            __cuda_array_interface__ = {"shape": (1,), "typestr": "<f8", "data": (0, False), "version": 3}
            def __iter__(self):
                raise AssertionError("device input must be rejected before iteration")
        for value in ("1", b"2", 1j, ["3"], [1j], [[1]], np.ones((1, 1)),
                      np.array(1.), DeviceCoordinates(), None):
            for axis in (0, 1):
                args = [0, 0]
                args[axis] = value
                with self.subTest(value=repr(value), axis=axis), self.assertRaises(TypeError):
                    reader.xy(*args)
        for value in (math.nan, math.inf, -math.inf, [math.nan], [math.inf]):
            for args in ((value, 0), (0, value)):
                with self.assertRaises(ValueError):
                    reader.xy(*args)
        for lengths in (([], [1, 2]), ([1, 2], []), ([1, 2], [1, 2, 3])):
            with self.assertRaises(ValueError):
                reader.xy(*lengths)
        for offset in ("bad", "CENTER", None, []):
            with self.assertRaises(ValueError):
                reader.xy(0, 0, offset=offset)
        for value in ([0], np.array([0]), "0", 1j, np.array(0.)):
            for args in ((value, 0), (0, value)):
                with self.assertRaises(TypeError):
                    reader.index(*args)
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                reader.index(value, 0)
            with self.assertRaises(ValueError):
                reader.index(0, value)
        with self.assertRaises(TypeError):
            reader.index(0, 0, op=3)
        for keyword in ("z", "precision", "image", "rpc_options"):
            for method in (reader.xy, reader.index):
                with self.assertRaises(TypeError):
                    method(0, 0, **{keyword: 0})

        for method in (reader.xy, reader.index):
            with self.assertRaises(ValueError):
                method(0, 0, transform_method=0)

    def test_index_continuous_callable_and_unbounded_python_ints(self):
        reader = self.reader([2, 0, 0, 0, 4, 0])
        self.assertEqual(reader.index(-.25, -1), (-1, -1))
        self.assertEqual(reader.index(5, -9, op=math.ceil), (-2, 3))
        self.assertEqual(reader.index(5, -10, op=round), (-2, 2))
        received = []
        def fractional(value):
            received.append(value)
            return value
        self.assertEqual(reader.index(5, -9, op=fractional), (-2, 2))
        self.assertEqual(received, [-2.25, 2.5])
        for op in (np.floor, np.ceil, math.floor, math.ceil):
            self.assertEqual(reader.index(5, -9, op=op), (int(op(-2.25)), int(op(2.5))))
        marker = RuntimeError("callable failure")
        def fail(value):
            raise marker
        with self.assertRaises(RuntimeError) as caught:
            reader.index(0, 0, op=fail)
        self.assertIs(caught.exception, marker)
        received.clear()
        def fail_column(value):
            received.append(value)
            if len(received) == 2:
                raise marker
            return value
        with self.assertRaises(RuntimeError) as caught:
            reader.index(5, -9, op=fail_column)
        self.assertIs(caught.exception, marker)
        self.assertEqual(received, [-2.25, 2.5])
        for result, failure in ((None, TypeError), (math.nan, ValueError), (math.inf, OverflowError)):
            with self.assertRaises(failure):
                reader.index(0, 0, op=lambda _: result)
        class BadInt:
            def __int__(self):
                raise marker
        with self.assertRaises(RuntimeError) as caught:
            reader.index(0, 0, op=lambda _: BadInt())
        self.assertIs(caught.exception, marker)
        for x, y in ((2.**70, -2.**72), (1e300, -1e300)):
            actual = reader.index(x, y)
            self.assertEqual(actual, (math.floor(y / 4), math.floor(x / 2)))
            self.assertTrue(all(type(v) is int for v in actual))
        self.assertEqual(reader.index(0, 0, op=lambda _: 2**100), (2**100, 2**100))

    def test_missing_affine_is_a_capability_gap(self):
        missing = self.reader(None)
        self.assertEqual(missing.transform, raster.Affine.identity())
        for method in (missing.xy, missing.index):
            with self.assertRaises(raster.UnsupportedError) as caught:
                method(0, 0)
            self.assertEqual(caught.exception.code, 2)
        stored = self.reader([1, 0, 0, 0, 1, 0])
        self.assertIsNone(stored.crs)
        self.assertEqual(stored.xy(-2, 10), (10.5, -1.5))
        self.assertEqual(stored.index(-2.25, 10.75), (10, -3))

    def test_sensor_metadata_does_not_supply_an_affine(self):
        try:
            from osgeo import gdal
        except ImportError:
            self.skipTest("GDAL 3.8.4 Python bindings unavailable for sensor fixtures")
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        gdal.UseExceptions()
        for kind in ("gcp", "rpc"):
            path = Path(self.directory.name) / f"{kind}.tif"
            source = gdal.GetDriverByName("GTiff").Create(str(path), 8, 6, 1)
            if kind == "gcp":
                source.SetGCPs([gdal.GCP(10, 20, 0, 0, 0), gdal.GCP(30, 40, 0, 1, 1)], "")
            else:
                values = {name: "0" for name in ("LINE_OFF", "SAMP_OFF", "LAT_OFF", "LONG_OFF", "HEIGHT_OFF")}
                values.update({name: "1" for name in ("LINE_SCALE", "SAMP_SCALE", "LAT_SCALE", "LONG_SCALE", "HEIGHT_SCALE")})
                values.update({name: "1 " + "0 " * 19 for name in ("LINE_NUM_COEFF", "LINE_DEN_COEFF", "SAMP_NUM_COEFF", "SAMP_DEN_COEFF")})
                source.SetMetadata(values, "RPC")
            source = None
            with raster.open(path) as reader:
                self.assertIsNone(reader.metadata.georeference.transform)
                for method in (reader.xy, reader.index):
                    with self.assertRaises(raster.UnsupportedError) as caught:
                        method(0, 0)
                    self.assertEqual(caught.exception.code, 2)

    def test_jpeg2000_helpers_without_pixel_decode(self):
        root = Path(__file__).resolve().parents[1]
        with raster.open(root / "tests/data/dataset_metadata/jp2_georeference.jp2") as reader:
            # GDAL fixture map: x=100+2*col+.5*row, y=200-.25*col-3*row.
            self.assertEqual(reader.xy(2, 3), (108.25, 191.625))
            self.assertEqual(reader.index(108.25, 191.625), (2, 3))
        with raster.open(root / "tests/data/dataset_properties/jp2_small_tiles.jp2") as reader:
            for method in (reader.xy, reader.index):
                with self.assertRaises(raster.UnsupportedError) as caught:
                    method(0, 0)
                self.assertEqual(caught.exception.code, 2)

    def test_native_numerical_admission_and_no_callable_on_failure(self):
        for transform in ([1, 2, 0, 2, 4, 0], [1, 1, 0, 1, 1 + 2**-52, 0],
                          [math.nan, 0, 0, 0, 1, 0], [1, 0, math.inf, 0, 1, 0]):
            reader = self.reader(transform)
            for method in (reader.xy, reader.index):
                with self.assertRaises(raster.CugeoRasterError) as caught:
                    method(0, 0)
                self.assertEqual(caught.exception.code, 1)
            with self.assertRaises(raster.CugeoRasterError) as caught:
                reader.xy([], [])
            self.assertEqual(caught.exception.code, 1)
        tiny = self.reader([1e-320, 0, 0, 0, 1, 0])
        self.assertEqual(tiny.xy(2, 0, offset="ul"), (0, 2))
        def forbidden(value):
            self.fail("callable ran before native numerical admission")
        for reader, x, y in ((tiny, 0, 0),
                             (self.reader([.5, 0, 0, 0, 1, 0]), sys.float_info.max, 0)):
            with self.assertRaises(raster.CugeoRasterError) as caught:
                reader.index(x, y, op=forbidden)
            self.assertEqual(caught.exception.code, 1)
        huge = self.reader([sys.float_info.max, 0, 0, 0, 1, 0])
        with self.assertRaises(raster.CugeoRasterError) as caught:
            huge.xy(0, 2)
        self.assertEqual(caught.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
