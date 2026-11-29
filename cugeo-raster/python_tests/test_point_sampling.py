# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier point-sample argument admission and independent oracle controls."""

import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import cugeo.raster as raster
from scripts.generate_dataset_metadata import tiff


class PointSampleArguments(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        path = Path(self.directory.name) / "grid.tif"
        path.write_bytes(tiff([{"bands": 1, "matrix": [1, 0, 0, 0, 0, 1, 0, 0,
            0, 0, 1, 0, 0, 0, 0, 1]}]))
        self.reader = raster.open(path)
        self.addCleanup(self.reader.close)

    def test_host_coordinates_and_masked_refusals(self):
        for value in ([], [(0, 0)], np.empty((0, 2)), np.ones((3, 2)), iter([(0, 0)])):
            with self.subTest(value=type(value).__name__), self.assertRaises(TypeError):
                self.reader.sample(value)
        for masked in (None, 0, 1, np.bool_(False)):
            with self.assertRaises(TypeError):
                self.reader.sample([], masked=masked)
        with self.assertRaises(raster.UnsupportedError) as failure:
            self.reader.sample([], masked=True)
        self.assertEqual(failure.exception.code, 2)
        for keyword in ("out", "memory_budget_bytes", "return_receipt", "context"):
            with self.assertRaises(TypeError):
                self.reader.sample([], **{keyword: None})

    def test_array_protocol_shape_and_dtype_before_device_access(self):
        # Invalid descriptors exercise the public protocol boundary without a GPU.
        class Coordinates:
            pass
        for shape in ((), (2,), (1, 3), (1, 2, 1), (-1, 2)):
            array = Coordinates()
            array.__cuda_array_interface__ = {"version": 3, "shape": shape, "typestr": "<f8", "data": (0, True)}
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.reader.sample(array)
        for dtype in ("<i4", "<u2", "<c16", ">f8", "|b1"):
            array = Coordinates()
            array.__cuda_array_interface__ = {"version": 3, "shape": (0, 2), "typestr": dtype, "data": (0, True)}
            with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                self.reader.sample(array)
        self.reader.close()
        with self.assertRaises(ValueError):
            self.reader.sample([])

    def test_protocol_mask_is_a_capability_gap(self):
        class Coordinates:
            __cuda_array_interface__ = dict(
                version=3, shape=(1, 2), typestr="<f8", data=(4096, True),
                mask=object(),
            )

        with self.assertRaises(raster.UnsupportedError):
            self.reader.sample(Coordinates())

    def test_native_empty_schema_span_and_feature_admission(self):
        from cugeo.raster import _core
        from cugeo.raster.io._point_sampling import _library, _PointSampleIo
        io = _PointSampleIo()
        io.abi_size = ct.sizeof(io)
        io.coordinate_element_bytes = 8
        io.row_stride_bytes, io.axis_stride_bytes = 16, 8
        library = _library()
        output = ct.c_void_p(197)
        error = _core._error()
        io.flags = 1
        code = library.cugeo_raster_point_sample_enqueue_v1(self.reader._source._source,
            None, ct.byref(io), None, 0, ct.byref(output), ct.byref(error))
        self.assertEqual(code, 1)
        self.assertIsNone(output.value)
        io.flags, io.point_count = 0, 1
        code = library.cugeo_raster_point_sample_enqueue_v1(self.reader._source._source,
            None, ct.byref(io), None, 0, ct.byref(output), ct.byref(error))
        self.assertEqual(code, 3)
        io.point_count = 0
        io.coordinate_element_bytes = 2
        code = library.cugeo_raster_point_sample_enqueue_v1(self.reader._source._source,
            None, ct.byref(io), None, 0, ct.byref(output), ct.byref(error))
        self.assertEqual(code, 2)
        io.coordinate_element_bytes = 8
        # The feature-disabled entry point remains callable without a GPU.
        if not raster.diagnostics.capabilities()["cuda"]:
            code = library.cugeo_raster_point_sample_enqueue_v1(self.reader._source._source,
                None, ct.byref(io), None, 0, ct.byref(output), ct.byref(error))
            self.assertEqual(code, 2)
            self.assertIsNone(output.value)


@unittest.skipUnless(os.environ.get("CUGEO_RASTERIO_FILL_PYTHON"),
                     "pinned Rasterio 1.4.4 reference interpreter not selected")
class PointSampleOracleControls(unittest.TestCase):
    def test_independent_affine_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            generator = Path(__file__).resolve().parents[1] / "scripts/generate_point_sampling_reference.py"
            subprocess.run([os.environ["CUGEO_RASTERIO_FILL_PYTHON"],
                            str(generator), directory], check=True)
