# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier imagery axes and addressing against GDAL 3.8.4 and input offsets."""

import ctypes as ct
import pathlib
import tempfile
import unittest

import numpy as np
from osgeo import gdal

import cugeo.raster
from cugeo.raster import _core
from cugeo.raster._ffi.arrays import _cuda_interface, _raster


class ArrayContractTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(gdal.VersionInfo(), "3080400")
        gdal.UseExceptions()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def image(self, shape):
        channels, height, width = shape
        values = np.fromfunction(lambda c, h, w: 1000 * c + 20 * h + w, shape, dtype=int).astype(np.uint16)
        path = pathlib.Path(self.directory.name) / "input.tif"
        dataset = gdal.GetDriverByName("GTiff").Create(str(path), width, height, channels, gdal.GDT_UInt16)
        for channel in range(channels):
            dataset.GetRasterBand(channel + 1).WriteArray(values[channel])
        dataset = None
        dataset = gdal.Open(str(path))
        expected = dataset.ReadAsArray()
        if expected.ndim == 2:
            expected = expected[None, ...]
        return path, expected

    def test_chw_storage_addressing_and_untouched_backing(self):
        for shape in ((3, 4, 5), (3, 3, 3), (1, 1, 5), (3, 4, 1)):
            path, expected = self.image(shape)
            channels, height, width = shape
            for packing in ("bip", "bil", "bsq", "stepped"):
                with self.subTest(shape=shape, packing=packing):
                    item = expected.itemsize
                    strides = {
                        "bip": (item, (width + 3) * channels * item, channels * item),
                        "bil": ((width + 3) * item, channels * (width + 3) * item, item),
                        "bsq": ((height + 2) * (width + 3) * item, (width + 3) * item, item),
                        "stepped": ((height + 2) * (2 * width + 3) * item, (2 * width + 3) * item, 2 * item),
                    }[packing]
                    extent = sum((length - 1) * stride for length, stride in zip(shape, strides)) + item
                    offset = 14
                    backing = np.full(offset + extent + 18, 0xAD, dtype=np.uint8)
                    out = np.ndarray(shape, dtype=np.uint16, buffer=backing, offset=offset, strides=strides)
                    wanted = backing.copy()
                    for c in range(channels):
                        for h in range(height):
                            for w in range(width):
                                address = offset + c * strides[0] + h * strides[1] + w * strides[2]
                                wanted[address:address + item] = np.asarray([expected[c, h, w]]).view(np.uint8)
                    with cugeo.raster.open(path) as source:
                        result = source.read(out=out)
                    self.assertIs(result, out)
                    np.testing.assert_array_equal(out, expected)
                    np.testing.assert_array_equal(backing, wanted)

    def test_scalar_sequence_order_repetitions_and_singleton_rank(self):
        for shape in ((3, 4, 5), (1, 4, 5)):
            path, expected = self.image(shape)
            with cugeo.raster.open(path) as source:
                for indexes in (1, [1], [shape[0], 1, shape[0]], None):
                    scalar = isinstance(indexes, int)
                    selected = [indexes] if scalar else list(range(1, shape[0] + 1)) if indexes is None else indexes
                    wanted = expected[np.asarray(selected) - 1]
                    wanted = wanted[0] if scalar else wanted
                    out = np.empty(wanted.shape, dtype=wanted.dtype)
                    self.assertIs(source.read(indexes=indexes, out=out), out)
                    np.testing.assert_array_equal(out, wanted)

    def test_copy_compute_write_and_singleton_retention(self):
        for shape in ((3, 4, 5), (1, 4, 5)):
            path, expected = self.image(shape)
            backing = np.empty((shape[1], shape[2], shape[0]), dtype=np.uint16)
            image = backing.transpose(2, 0, 1)
            with cugeo.raster.open(path) as source:
                source.read(out=image)
            copied = cugeo.raster.lowlevel.copy_layout(image).array
            self.assertEqual(copied.shape, shape)
            result = cugeo.raster.warp_affine(copied, cugeo.raster.Affine(1, 0, 0, 0, 1, 0), destination_shape=shape[-2:])
            self.assertEqual(result.shape, shape)
            output_path = pathlib.Path(self.directory.name) / "output.tif"
            profile = cugeo.raster.RasterWriteProfile(driver="GTiff", width=shape[2], height=shape[1], count=shape[0], dtype="uint16", transform=None, crs=None, pixel_interpretation=None, colorinterp=("gray",) if shape[0] == 1 else ("red", "green", "blue"))
            with cugeo.raster.open(output_path, "w", profile=profile) as writer:
                writer.write(result)
            reopened = gdal.Open(str(output_path)).ReadAsArray().reshape(shape)
            np.testing.assert_array_equal(reopened, expected)

    def test_cuda_metadata_uses_chw_and_contiguous_bsq(self):
        class Device:
            __cuda_array_interface__ = {"version": 3, "shape": (3, 4, 5), "typestr": "<u2", "data": (0x1000, False), "strides": None}
        descriptor, _ = _cuda_interface(Device(), writable=True)
        self.assertEqual((descriptor.bands, descriptor.height, descriptor.width), (3, 4, 5))
        self.assertEqual((descriptor.band_stride_bytes, descriptor.row_stride_bytes, descriptor.pixel_stride_bytes), (40, 10, 2))
        self.assertEqual(descriptor.extent_bytes, 120)

    def test_forward_bounds_and_overflow(self):
        backing = np.empty(20, dtype=np.uint16)
        valid = np.ndarray((1, 2, 3), dtype=np.uint16, buffer=backing, offset=8, strides=(24, 8, 2))
        descriptor = _raster(valid, writable=True)
        self.assertEqual(descriptor.extent_bytes, 14)
        bad = np.lib.stride_tricks.as_strided(backing, shape=(3, 4, 5), strides=(100, 20, 2))
        with self.assertRaises(ValueError):
            _raster(bad, writable=True)
        class Device:
            __cuda_array_interface__ = {"version": 3, "shape": (3, 4, 5), "typestr": "<u2", "data": (ct.c_size_t(-1).value - 4, False), "strides": None}
        with self.assertRaises((OverflowError, ValueError)):
            _cuda_interface(Device(), writable=True)

    def test_equal_axes_wrong_axis_and_stride_controls(self):
        path, expected = self.image((3, 3, 3))
        actual = np.empty_like(expected)
        with cugeo.raster.open(path) as source:
            source.read(out=actual)
        np.testing.assert_array_equal(actual, expected)
        with self.assertRaises(AssertionError):
            np.testing.assert_array_equal(actual.transpose(1, 2, 0), expected)
        physical = np.empty((3, 3, 3), dtype=np.uint16)
        correct = physical.transpose(2, 0, 1)
        with cugeo.raster.open(path) as source:
            source.read(out=correct)
        with self.assertRaises(AssertionError):
            np.testing.assert_array_equal(physical, expected)

    def test_equal_axes_copy_uses_independent_band_values(self):
        path, expected = self.image((3, 3, 3))
        source = np.empty(expected.shape, dtype=np.uint16)
        with cugeo.raster.open(path) as dataset:
            dataset.read(out=source)
        actual = cugeo.raster.lowlevel.copy_layout(source).array
        np.testing.assert_array_equal(actual, expected)

    def test_missing_cupy_and_explicit_host_read(self):
        import subprocess
        import sys
        path, expected = self.image((3, 4, 7))
        code = """
import sys
import numpy as np
import cugeo.raster as r
blocked = sys.argv[2] == 'blocked'
if blocked:
    sys.modules['cupy'] = None
with r.open(sys.argv[1]) as source:
    expected = np.fromfunction(lambda c,y,x:1000*c+20*y+x, (3,4,7), dtype=int).astype('uint16')
    features = r.diagnostics.capabilities()
    cuda = features['cuda']
    if not cuda:
        allocated = source.read()
        assert type(allocated) is np.ndarray
        np.testing.assert_array_equal(allocated, expected, strict=True)
    elif blocked:
        try:
            source.read()
        except r.UnsupportedError as error:
            assert error.code == 2
            if features['nvtiff']:
                assert isinstance(error.__cause__, ImportError)
        else:
            raise AssertionError('allocation admitted without CuPy')
    output = np.empty((3,4,7), dtype=np.uint16)
    assert source.read(out=output) is output
    np.testing.assert_array_equal(output, expected, strict=True)
    assert sys.modules.get('cupy') is None
    if not blocked:
        assert 'cupy' not in sys.modules
    if not cuda:
        from pathlib import Path
        maps = Path('/proc/self/maps').read_text()
        assert 'libcuda.so' not in maps and 'libcudart.so' not in maps
"""
        for mode in ('blocked', 'fresh'):
            subprocess.run([sys.executable, '-c', code, str(path), mode], check=True)

    def test_cpu_benchmark_caller_matches_gdal_canonical_pixels(self):
        import argparse
        from benchmarks.benchmark_cpu_io import CugeoRasterReader, Request
        for channels in (1, 3):
            path, expected = self.image((channels, 9, 11))
            reader = CugeoRasterReader([path], 0, argparse.Namespace())
            try:
                actual = reader.canonical(reader.read(Request(0,2,1,7,5)))
                wanted = expected[:,1:6,2:9]
                wanted = wanted[0] if channels == 1 else wanted.transpose(1,2,0)
                np.testing.assert_array_equal(actual, wanted)
            finally:
                reader.close()


class ConvertedArrayContractTests(unittest.TestCase):
    """Merge tier: exact HW/CHW selection and addressing for all native pairs."""

    def test_converted_padded_stepped_and_permuted_storage(self):
        from scripts.generate_read_conversion import DEST, verify

        compared = 0
        for case in verify():
            with np.load(DEST / case["oracle"], allow_pickle=False) as oracle, cugeo.raster.open(DEST / case["source"]) as reader:
                full = oracle["expected_" + case["destination_dtype"]]
                for indexes in (1, [1], [3, 1, 3], None):
                    expected = full[0] if indexes == 1 else full if indexes is None else full[np.array(indexes) - 1]
                    for packing in ("bsq", "bip", "bil", "stepped"):
                        shape, item = expected.shape, expected.itemsize
                        channels, height, width = (1, *shape) if len(shape) == 2 else shape
                        chw = {
                            "bsq": ((height + 1) * (width + 2) * item, (width + 2) * item, item),
                            "bip": (item, (width + 2) * channels * item, channels * item),
                            "bil": ((width + 2) * item, channels * (width + 2) * item, item),
                            "stepped": ((height + 1) * (2 * width + 2) * item, (2 * width + 2) * item, 2 * item),
                        }[packing]
                        strides = chw[-2:] if len(shape) == 2 else chw
                        offset = 2 * item
                        extent = sum((n - 1) * s for n, s in zip(shape, strides)) + item
                        backing = np.full(offset + extent + 2 * item, 0xad, "uint8")
                        out = np.ndarray(shape, dtype=expected.dtype, buffer=backing, offset=offset, strides=strides)
                        expected_backing = backing.copy()
                        expected_view = np.ndarray(shape, dtype=expected.dtype, buffer=expected_backing, offset=offset, strides=strides)
                        expected_view[...] = expected
                        with self.subTest(pair=case["id"], indexes=indexes, packing=packing):
                            self.assertIs(reader.read(indexes=indexes, out=out, out_dtype="float16"), out)
                            np.testing.assert_array_equal(out, expected, strict=True)
                            # NaN payloads may change across widths; padding may not.
                            touched = np.zeros(backing.shape, "uint8")
                            np.ndarray(shape, dtype=np.dtype(f"V{item}"), buffer=touched, offset=offset,
                                       strides=strides)[...] = bytes([1]) * item
                            np.testing.assert_array_equal(backing[touched == 0], expected_backing[touched == 0])
                            np.testing.assert_array_equal(np.signbit(out[out == 0]), np.signbit(expected[expected == 0]))
                            compared += expected.size
        self.assertGreater(compared, 0)

    def test_destination_bytes_and_source_decode_budget_are_independent(self):
        from python_tests.test_io_facade import FIXTURE

        gdal.UseExceptions()
        source = gdal.Open(FIXTURE)
        expected_source = source.ReadAsArray()
        source = None
        receipts = []
        with cugeo.raster.open(FIXTURE) as reader:
            for dtype in ("uint8", "float64"):
                out = np.full(expected_source.shape, 17, dtype)
                with self.assertRaises(cugeo.raster.errors.ResourceLimitError) as caught:
                    reader.read(out=out, memory_budget_bytes=2 * 1024 * 1024, max_workers=1)
                self.assertEqual(caught.exception.code, 8)
                self.assertEqual(caught.exception.context["operation"], "dataset.read")
                self.assertTrue(np.all(out == 17))
                result, receipt = reader.read(out=out, memory_budget_bytes=8 * 1024 * 1024,
                                               max_workers=1, return_receipt=True)
                self.assertIs(result, out)
                expected = expected_source.astype("float64") if dtype == "float64" else np.minimum(expected_source, 255).astype("uint8")
                np.testing.assert_array_equal(result, expected, strict=True)
                self.assertEqual(receipt.output_bytes, out.nbytes)
                self.assertEqual(receipt.caller_output_bytes, out.nbytes)
                self.assertEqual(receipt.decoded_bytes, expected_source.nbytes)
                self.assertLessEqual(receipt.transient_host_bytes + receipt.retained_host_bytes, 8 * 1024 * 1024)
                receipts.append(receipt)
        self.assertEqual(receipts[0].decoded_bytes, receipts[1].decoded_bytes)

    @unittest.skipUnless(__import__("os").environ.get("CUGEO_RASTER_RUN_DTYPE_ALLOCATION_GPU") == "1",
                         "on-demand dtype allocation GPU qualification")
    def test_empty_allocations_keep_selected_dtype_and_rank(self):
        import cupy as cp
        from scripts.generate_read_conversion import DEST, TYPES

        with cugeo.raster.open(DEST / "uint16.tif") as reader:
            for options in ({}, {"out_dtype": None}):
                out = reader.read(window=cugeo.raster.windows.Window(0, 0, 0, 1), **options)
                self.assertIs(type(out), cp.ndarray)
                self.assertEqual(out.dtype, np.dtype("uint16"))
                self.assertEqual(out.shape, (3, 1, 0))
            for indexes in (1, [1], [3, 1, 3], None):
                for dtype in TYPES:
                    for spelling in (dtype, np.dtype(dtype), np.dtype(dtype).type):
                        with self.subTest(indexes=indexes, spelling=spelling):
                            out = reader.read(indexes, window=cugeo.raster.windows.Window(0, 0, 0, 1), out_dtype=spelling)
                            self.assertIs(type(out), cp.ndarray)
                            self.assertEqual(out.dtype, np.dtype(dtype))
                            self.assertEqual(out.shape, (1, 0) if indexes == 1 else
                                (3 if indexes is None else len(indexes), 1, 0))
            for dtype in ("int8", "uint32", "int64", "uint64", "float16", "complex64", ">u2"):
                with self.subTest(dtype=dtype), self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                    reader.read(window=cugeo.raster.windows.Window(0, 0, 0, 1), out_dtype=dtype)
                self.assertEqual(caught.exception.code, 2)
            for dtype in ("bool", "object", "datetime64[D]"):
                with self.assertRaises(TypeError):
                    reader.read(window=cugeo.raster.windows.Window(0, 0, 0, 1), out_dtype=dtype)
