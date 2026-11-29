# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier Window reference, analytic geometry and public boundary checks."""

import ctypes as ct
import dataclasses
import json
import math
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np

import cugeo.raster as raster
from cugeo.raster import _core, _read_geometry, windows
from cugeo.raster._ffi.errors import ErrorCode, WindowError, error_record
from cugeo.raster._ffi.library import _lib
from cugeo.raster._ffi.structures import _ReadGeometryRequest, _ReadGeometry
from cugeo.raster._operations.read_requests import _read_window_abi
from scripts.generate_window_reference import MANIFEST, PATH, cases, evaluate, verify_provenance


class WindowTests(unittest.TestCase):
    def test_complete_pinned_reference_matrix(self):
        verify_provenance()
        reference = json.loads(PATH.read_text())
        self.assertEqual((reference["rasterio"], reference["gdal"]), ("1.4.4", "3.8.4"))
        self.assertTrue(reference["cases"])
        self.assertEqual([case["input"] for case in reference["cases"]], cases())
        for case in reference["cases"]:
            with self.subTest(case=case["input"]):
                expected = case["expected"]
                if "error" in expected:
                    error = {"ValueError": ValueError, "TypeError": TypeError, "WindowError": WindowError}[expected["error"]]
                    with self.assertRaises(error):
                        evaluate(case["input"], windows)
                else:
                    self.assertEqual(evaluate(case["input"], windows), expected["value"])

    def test_reference_provenance_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.json"
            manifest = Path(directory) / "manifest.json"
            reference.write_bytes(PATH.read_bytes())
            manifest.write_bytes(MANIFEST.read_bytes())
            verify_provenance(reference, manifest)
            for section in ("generator", "files"):
                for replacement in (None, "0" * 64):
                    value = json.loads(MANIFEST.read_text())
                    record = value[section] if section == "generator" else value[section]["reference.json"]
                    if replacement is None:
                        del record["sha256"]
                    else:
                        record["sha256"] = replacement
                    manifest.write_text(json.dumps(value))
                    with self.subTest(section=section, hash=replacement), self.assertRaises(ValueError):
                        verify_provenance(reference, manifest)
            manifest.write_bytes(MANIFEST.read_bytes())
            reference.write_bytes(PATH.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                verify_provenance(reference, manifest)
            manifest.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_provenance(reference, manifest)

    def test_identity_real_scalars_immutability_and_exact_integer_path(self):
        self.assertIs(raster.lowlevel.Window, windows.Window)
        for namespace in (raster, raster.io):
            self.assertFalse(hasattr(namespace, "Window"))
            self.assertNotIn("Window", namespace.__all__)
        self.assertIs(raster.errors.WindowError, WindowError)
        self.assertFalse(hasattr(raster, "WindowError"))
        value = raster.windows.Window(np.int64(2), np.float64(-1.25), np.float32(2.5), 0)
        self.assertEqual(value.flatten(), (2, -1.25, 2.5, 0))
        self.assertEqual(hash(value), hash(raster.windows.Window(2, -1.25, 2.5, 0)))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            value.width = 1
        with self.assertRaises(TypeError):
            tuple(value)
        for name in ("x", "y"):
            self.assertFalse(hasattr(value, name))
        large = (1 << 53) + 1
        exact = _read_window_abi(raster.windows.Window(large, 0, 1, 1))
        self.assertEqual(exact.x, large)
        self.assertEqual(_core.ReadRequest(raster.windows.Window(0., 0., 2., 3.)).window.flatten(), (0, 0, 2, 3))
        external = types.SimpleNamespace(col_off=1.25, row_off=-2, width=3, height=4)
        self.assertEqual(windows._as_window(external), raster.windows.Window(1.25, -2, 3, 4))

    def test_malformed_values_and_pair_stages(self):
        for bad in (None, "1", 1j, np.array(1), np.array([1])):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                raster.windows.Window(bad, 0, 1, 1)
        with self.assertRaises(ValueError):
            raster.windows.Window(0, 0, -1, 1)
        for bad in ((0, 0, 2, 3), "window", object()):
            with self.assertRaises(TypeError):
                windows._as_window(bad, pairs=True)
        with self.assertRaises(WindowError):
            windows._as_window(((0, 2), (0, 3, 4)), pairs=True)
        with self.assertRaises(WindowError):
            raster.windows.Window.from_slices((0, None), (0, 2))
        for bad in (math.nan, math.inf, -math.inf):
            value = raster.windows.Window(bad, 0, 1, 1)
            with self.assertRaises(ValueError):
                value.toslices()

    def test_valid_advanced_capability_gaps(self):
        for value in (raster.windows.Window(.25, 0, 2, 2), raster.windows.Window(-1, 0, 2, 2), raster.windows.Window(0, 0, 0, 2)):
            with self.assertRaises(raster.UnsupportedError) as caught:
                _core.ReadRequest(value)
            self.assertEqual(caught.exception.code, ErrorCode.UNSUPPORTED)

    def test_analytic_rotated_metadata(self):
        transform = raster.Affine(2, 1, 10, -1, -3, 20)
        window = raster.windows.Window(1, 2, 3, 4)
        self.assertEqual(windows.transform(window, transform), raster.Affine(2, 1, 14, -1, -3, 13))
        self.assertEqual(windows.bounds(window, transform), (18, 1, 20, 10))

    def test_native_geometry_analytic_map_empty_and_coverage(self):
        info = types.SimpleNamespace(width=5, height=4)
        def normalize(value, shape=None, boundless=False):
            return _read_geometry.normalize(value, info, shape, boundless=boundless, fill_value=7)
        fractional = normalize(raster.windows.Window(.75, .25, 2.5, 2.5), (2, 3))
        np.testing.assert_allclose(tuple(fractional.destination_to_source), [.75, 5/6, 0, .25, 0, 5/4], rtol=1e-12, atol=1e-12)
        self.assertEqual((fractional.output_height, fractional.output_width), (2, 3))
        clipped = normalize(raster.windows.Window(-2, -1, 4, 3))
        self.assertEqual(tuple(clipped.effective), (0, 0, 2, 2))
        self.assertEqual((clipped.output_height, clipped.output_width), (2, 2))
        boundless = normalize(raster.windows.Window(-2, -1, 4, 3), boundless=True)
        self.assertEqual(tuple(boundless.effective), (-2, -1, 4, 3))
        self.assertEqual(tuple(boundless.coverage), (0, 0, 2, 2))
        self.assertEqual(boundless.fill_value, 7)
        empty = normalize(raster.windows.Window(6, 0, 1, 2.5))
        self.assertEqual((empty.output_height, empty.output_width, empty.has_source_map), (3, 0, 0))
        with self.assertRaises(raster.UnsupportedError) as caught:
            normalize(raster.windows.Window(0, 0, 0, 1), (2, 2))
        self.assertEqual(caught.exception.code, ErrorCode.UNSUPPORTED)
        with self.assertRaises(WindowError) as caught:
            normalize(raster.windows.Window(2**53, 0, 2, 1))
        self.assertEqual(caught.exception.code, ErrorCode.INVALID_ARGUMENT)

    def test_scalar_invalid_envelope_and_resource_classes(self):
        info = types.SimpleNamespace(width=5, height=4)
        def normalize(value, shape=None):
            return _read_geometry.normalize(value, info, shape, boundless=False, fill_value=None)
        self.assertFalse(normalize(raster.windows.Window(2**53-1, 0, 2, 1)).has_source_map)
        for fields in ((2**53, 0, 2, 1), (2**53+1, 0, 0, 1),
                       (2**53+2, 0, 0, 1), (1e300, 0, 0, 1),
                       (10**400, 0, 0, 1), (1e308, 0, 1e308, 1),
                       (2**53-1, 0, 3, 1)):
            with self.subTest(fields=fields), self.assertRaises(WindowError) as caught:
                normalize(raster.windows.Window(*fields))
            self.assertEqual(caught.exception.code, ErrorCode.INVALID_ARGUMENT)
        with self.assertRaises(raster.CugeoRasterError) as caught:
            normalize(raster.windows.Window(0, 0, 1, 1), (2**40, 2**40))
        self.assertIs(type(caught.exception), raster.errors.ResourceLimitError)
        self.assertEqual(caught.exception.code, ErrorCode.RESOURCE_LIMIT)

    def test_strict_native_records(self):
        request = _ReadGeometryRequest()
        request.abi_size = ct.sizeof(request)
        request.window[:] = [0, 0, 1, 1]
        request.image_width = request.image_height = 4
        output = _ReadGeometry()
        function = _lib().cugeo_raster_normalize_read_geometry
        for field, value in (("abi_size", 0), ("flags", 1), ("boundless", 2), ("has_fill_value", 2), ("output_width", 1)):
            original = getattr(request, field)
            setattr(request, field, value)
            output.abi_size = ct.sizeof(output)
            error = error_record()
            self.assertEqual(function(ct.byref(request), ct.byref(output), ct.byref(error)), ErrorCode.INVALID_ARGUMENT)
            setattr(request, field, original)
        request.reserved[0] = 1
        self.assertEqual(function(ct.byref(request), ct.byref(output), ct.byref(error)), ErrorCode.INVALID_ARGUMENT)
        request.reserved[0] = 0
        output.reserved0 = 1
        self.assertEqual(function(ct.byref(request), ct.byref(output), ct.byref(error)), ErrorCode.INVALID_ARGUMENT)


if __name__ == "__main__":
    unittest.main()
