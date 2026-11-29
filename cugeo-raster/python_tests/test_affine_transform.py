# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier public affine transforms against Rasterio 1.4.4 and analytic inputs."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import affine
import numpy as np

import cugeo.raster as raster
from cugeo.raster import transform
from scripts.generate_dataset_metadata import tiff


MAPS = ((2, 0, 10, 0, -3, 20), (-2, 0, 10, 0, 3, 20),
        (0, -2, 10, 3, 0, 20), (2, 1, 10, -1, 3, 20))
OFFSETS = ("center", "ul", "ur", "ll", "lr")


class AffineTransformTests(unittest.TestCase):
    def test_constructors_and_writer(self):
        self.assertIs(transform.Affine, affine.Affine)
        self.assertIs(transform.Affine, raster.Affine)
        self.assertIs(transform.Affine, raster.io.Affine)
        self.assertEqual(transform.from_origin(10, 20, -2, -3),
                         affine.Affine(-2, 0, 10, 0, 3, 20))
        self.assertEqual(transform.from_bounds(2, 1, 12, 13, -2.5, 3),
                         affine.Affine(-4, 0, 2, 0, -4, 13))
        expected = affine.Affine(2, 0, 10, 0, -3, 20)
        with tempfile.TemporaryDirectory() as directory:
            for value in (transform.from_origin(10, 20, 2, 3),
                          transform.from_bounds(10, 11, 18, 20, 4, 3)):
                path = Path(directory) / "affine.tif"
                with raster.open(path, "w", driver="GTiff", width=4, height=3,
                                 count=1, dtype="uint8", transform=value,
                                 crs=raster.CRS.from_epsg(32631)) as writer:
                    writer.write(np.zeros((3, 4), dtype=np.uint8), indexes=1)
                with raster.open(path) as reader:
                    self.assertIs(type(reader.transform), transform.Affine)
                    self.assertEqual(reader.transform, expected)
                    self.assertEqual(tuple(reader.bounds), (10., 11., 18., 20.))
                    self.assertEqual(reader.xy(0, 0), (11., 18.5))
                path.unlink()

    def test_bounds_analytic(self):
        expected_bounds = ((10, 11, 18, 20), (10, 29, 2, 20),
                           (4, 20, 10, 32), (10, 16, 21, 29))
        for coefficients, expected in zip(MAPS, expected_bounds):
            with self.subTest(coefficients=coefficients):
                result = transform.array_bounds(3, 4, affine.Affine(*coefficients))
                self.assertEqual(result, expected)
                self.assertTrue(all(type(value) is float for value in result))
        singular = affine.Affine(2, 0, 10, 0, 0, 20)
        self.assertEqual(transform.array_bounds(0, 1.5, singular), (10, 20, 13, 20))

    def test_reader_bounds_rotation_and_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "affine.tif"
            for scale, is_finite in ((2, True), (sys.float_info.max, False)):
                path.write_bytes(tiff([{"bands": 1, "matrix": [
                    scale, 1, 0, 10, -1, 3, 0, 20, 0, 0, 1, 0, 0, 0, 0, 1,
                ]}]))
                with raster.open(path) as reader:
                    if is_finite:
                        self.assertEqual(tuple(reader.bounds),
                                         (10, 20 - reader.width,
                                          10 + 2 * reader.width + reader.height,
                                          20 + 3 * reader.height))
                    else:
                        with self.assertRaises(raster.CugeoRasterError) as caught:
                            _ = reader.bounds
                        self.assertEqual(caught.exception.code, 3)

    def test_coordinates_analytic_and_transformer_lifetime(self):
        mapping = affine.Affine(*MAPS[-1])
        transformer = transform.AffineTransformer(mapping)
        with transformer as entered:
            self.assertIs(entered, transformer)
            for offset, expected in zip(OFFSETS, ((6.75, 31.25), (5.25, 30.25),
                                                 (7.25, 29.25), (6.25, 33.25),
                                                 (8.25, 32.25))):
                result = entered.xy(2.25, -3.5, offset=offset)
                self.assertEqual(result, expected)
                self.assertTrue(all(type(value) is float for value in result))
            retained = entered.xy([2.25, -2], [-3.5])
            self.assertEqual(entered.rowcol(7.25, 31.), (2, -3))
        np.testing.assert_array_equal(retained, ([6.75, 2.5], [31.25, 18.5]))
        np.testing.assert_array_equal(transformer.xy([-2], [-3.5, 9]),
                                      ([2.5, 27.5], [18.5, 6]))
        for result in (transform.rowcol(mapping, 7.25, 31.),
                       transformer.rowcol(7.25, 31.)):
            self.assertEqual(result, (2, -3))
            self.assertTrue(all(type(value) is np.int64 for value in result))
        with self.assertRaisesRegex(RuntimeError, "from context"):
            with transformer:
                raise RuntimeError("from context")

    def test_broadcasting_empty_and_callable_results(self):
        identity = affine.Affine.identity()
        for xs, ys in (([1, 2], 3), (np.array([1, 99, 2, 99])[::2], [3])):
            result = transform.rowcol(identity, xs, ys)
            np.testing.assert_array_equal(result, ([3, 3], [1, 2]))
            self.assertTrue(all(value.dtype == np.int64 for value in result))
        for xs, ys in (([], []), ([], 2), (2, []), ([], [2]), ([2], [])):
            for pair, dtype in ((transform.xy(identity, xs, ys), np.float64),
                                (transform.rowcol(identity, xs, ys), np.int64),
                                (transform.rowcol(identity, xs, ys, op=self.fail), np.float64)):
                for value in pair:
                    self.assertEqual(value.shape, (0,))
                    self.assertEqual(value.dtype, dtype)
        for op in (math.floor, math.ceil, round, np.floor, np.ceil, np.float32, lambda x: x):
            row, col = transform.rowcol(identity, [2.25, -3.5], -.75, op=op)
            np.testing.assert_array_equal(row, [op(-.75), op(-.75)])
            np.testing.assert_array_equal(col, [op(2.25), op(-3.5)])
            self.assertEqual(col.dtype, np.asarray([op(2.25)]).dtype)
        self.assertEqual(transform.rowcol(identity, 2.25, -.75, op=lambda x: x), (-.75, 2.25))
        marker = RuntimeError("callable failed")
        def fail(_):
            raise marker
        with self.assertRaises(RuntimeError) as caught:
            transform.rowcol(identity, 0, 0, op=fail)
        self.assertIs(caught.exception, marker)

    def test_floor_without_snap_or_integer_wrap(self):
        mapping = affine.Affine.scale(2, 4)
        points = [math.nextafter(-1., -math.inf), -1., math.nextafter(-1., math.inf),
                  math.nextafter(1., -math.inf), 1., math.nextafter(1., math.inf)]
        rows, cols = transform.rowcol(mapping, np.array(points) * 2, np.array(points) * -4)
        np.testing.assert_array_equal(rows, [1, 1, 0, -1, -1, -2])
        np.testing.assert_array_equal(cols, [-2, -1, -1, 0, 1, 1])
        identity = affine.Affine.identity()
        upper = math.nextafter(float(2**63), 0)
        self.assertEqual(transform.rowcol(identity, -2.**63, upper), (int(upper), -(2**63)))
        self.assertEqual(transform.rowcol(identity, 2.**31, -2.**31 - 1),
                         (-(2**31) - 1, 2**31))
        for value in (2.**63, math.nextafter(-2.**63, -math.inf)):
            for xs, ys in ((value, 0), ([0], [value])):
                with self.assertRaises(OverflowError):
                    transform.rowcol(identity, xs, ys)

    def test_argument_and_numerical_admission(self):
        identity = affine.Affine.identity()
        for value in ("1", 1j, np.array(1.), [1]):
            with self.assertRaises(TypeError):
                transform.from_origin(value, 0, 1, 1)
            with self.assertRaises(TypeError):
                transform.from_bounds(0, 0, 1, 1, value, 1)
            with self.assertRaises(TypeError):
                transform.array_bounds(1, value, identity)
        for value in (math.nan, math.inf, 10**400):
            with self.assertRaises(ValueError):
                transform.from_origin(0, 0, 1, value)
            with self.assertRaises(ValueError):
                transform.from_bounds(0, 0, 1, 1, 1, value)
        with self.assertRaises(ValueError):
            transform.from_bounds(-1e308, 0, 1e308, 1, 1, 1)
        with self.assertRaises(ZeroDivisionError):
            transform.from_bounds(0, 0, 1, 1, 1, -0.)
        for value in (-1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                transform.array_bounds(value, 1, identity)
        with self.assertRaises(TypeError):
            transform.AffineTransformer(identity[:6])
        with self.assertRaises(TypeError):
            transform.array_bounds(1, 1, identity[:6])
        with self.assertRaises(ValueError):
            transform.xy(identity, [], [], offset="bad")
        with self.assertRaises(TypeError):
            transform.rowcol(identity, [], [], op=1)
        for operation in (transform.xy, transform.rowcol):
            with self.assertRaises(TypeError):
                operation(identity[:6], 0, 0)
            with self.assertRaises(TypeError):
                operation(identity, [[1]], 1)
            with self.assertRaises(ValueError):
                operation(identity, [1, 2], [1, 2, 3])
            with self.assertRaises(ValueError):
                operation(identity, [math.nan], 0)
            with self.assertRaises(TypeError):
                operation(identity, 0, 0, zs=0)

        for mapping in (affine.Affine.scale(0, 1), affine.Affine.scale(math.inf, 1)):
            for call in (transform.AffineTransformer,
                         lambda value: transform.xy(value, [], []),
                         lambda value: transform.rowcol(value, [], [])):
                with self.assertRaises(raster.CugeoRasterError) as caught:
                    call(mapping)
                self.assertEqual(caught.exception.code, 1)
        for mapping in (affine.Affine.scale(math.inf, 1), affine.Affine.scale(1e308, 1),
                        affine.Affine(1e308, 1, 0, 1, 1, 0)):
            with self.assertRaises(raster.CugeoRasterError) as caught:
                transform.array_bounds(2, 2, mapping)
            self.assertEqual(caught.exception.code, 3)
        forward_only = transform.AffineTransformer(affine.Affine.scale(1e-320, 1))
        self.assertEqual(forward_only.xy(1, 2, offset="ul"), (2e-320, 1))
        with self.assertRaises(raster.CugeoRasterError) as caught:
            forward_only.rowcol([], [], op=self.fail)
        self.assertEqual(caught.exception.code, 1)

    def test_rasterio_reference(self):
        reference_python = os.environ.get("CUGEO_RASTER_RASTERIO_PYTHON", sys.executable)
        result = subprocess.run([reference_python, "-I", "-c", """
import json
import sys
import numpy as np
import rasterio
from rasterio.transform import Affine, AffineTransformer, array_bounds, from_bounds, from_origin

assert rasterio.__version__ == "1.4.4" and rasterio.__gdal_version__
maps, offsets = json.load(sys.stdin)
cases = []
for coefficients in maps:
    mapping = Affine(*coefficients)
    with AffineTransformer(mapping) as transformer:
        coordinates = [np.asarray(transformer.xy([2.25, -2], [-3.5, 9], offset=offset)).tolist()
                       for offset in offsets]
        pixels = np.asarray(transformer.rowcol([7.25, 23.25], [18.75, 5.125])).tolist()
        ceiled = np.asarray(transformer.rowcol([7.25, 23.25], [18.75, 5.125], op=np.ceil)).tolist()
    cases.append([array_bounds(3, 4, mapping), coordinates, pixels, ceiled])
json.dump({"gdal": rasterio.__gdal_version__, "cases": cases,
           "origin": tuple(from_origin(10, 20, -2, -3)),
           "bounds": tuple(from_bounds(2, 1, 12, 13, -2.5, 3))}, sys.stdout)
"""], input=json.dumps([MAPS, OFFSETS]), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = json.loads(result.stdout)
        print(f"Affine transform reference: Rasterio 1.4.4, linked GDAL {expected['gdal']}")
        self.assertEqual(len(expected["cases"]), len(MAPS))
        self.assertEqual(tuple(transform.from_origin(10, 20, -2, -3)), tuple(expected["origin"]))
        self.assertEqual(tuple(transform.from_bounds(2, 1, 12, 13, -2.5, 3)), tuple(expected["bounds"]))
        for coefficients, (bounds, coordinates, pixels, ceiled) in zip(MAPS, expected["cases"]):
            with self.subTest(coefficients=coefficients):
                mapping = affine.Affine(*coefficients)
                np.testing.assert_allclose(transform.array_bounds(3, 4, mapping), bounds,
                                           rtol=0, atol=1e-12)
                self.assertEqual(len(coordinates), len(OFFSETS))
                for offset, xy in zip(OFFSETS, coordinates):
                    np.testing.assert_allclose(transform.xy(mapping, [2.25, -2], [-3.5, 9],
                                                            offset=offset), xy, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(
                    transform.rowcol(mapping, [7.25, 23.25], [18.75, 5.125]), pixels)
                np.testing.assert_array_equal(
                    transform.rowcol(mapping, [7.25, 23.25], [18.75, 5.125], op=np.ceil), ceiled)
