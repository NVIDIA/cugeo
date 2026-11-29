# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier host warning admission against the native executor and GDAL 3.8.4."""

import ctypes as ct
from pathlib import Path
import shutil
import tempfile
import unittest
import warnings

import numpy as np
from osgeo import gdal

import cugeo.raster as cr
from cugeo.raster import _core, _read_geometry, errors
from cugeo.raster._ffi.structures import _ReadPolicyV1
from cugeo.raster._operations.read_requests import _native_read_descriptor
from cugeo.raster.io import _masks
from python_tests.test_dataset_masks_host import grid_model, set_last_directory_tag


class HostWarningAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if gdal.VersionInfo('RELEASE_NAME') != '3.8.4':
            raise RuntimeError('GDAL 3.8.4 is required')
        gdal.UseExceptions()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.cases = []
        for name, width, height, options in (
                ('rows', 512, 64, ['BLOCKYSIZE=1', 'INTERLEAVE=PIXEL', 'COMPRESS=NONE']),
                ('planes', 256, 128, ['INTERLEAVE=BAND', 'COMPRESS=NONE']),
                ('tiles', 128, 64, ['TILED=YES', 'BLOCKXSIZE=32', 'BLOCKYSIZE=32', 'COMPRESS=DEFLATE'])):
            path = Path(cls.temporary.name) / (name + '.tif')
            source = gdal.GetDriverByName('GTiff').Create(
                str(path), width, height, 4, gdal.GDT_Byte, ['PHOTOMETRIC=RGB', *options])
            rows, cols = np.indices((height, width))
            for band, color in enumerate((3, 4, 5, 6)):
                value = source.GetRasterBand(band + 1)
                value.SetColorInterpretation(color)
                value.SetNoDataValue(0)
            for band in range(4):
                value = source.GetRasterBand(band + 1)
                value.WriteArray(np.where((rows + cols + band) % 7,
                    (rows * 7 + cols * 3 + band * 11) % 250 + 1, 0).astype('uint8'))
            value = source = None
            source = gdal.Open(str(path))
            masks = np.stack([source.GetRasterBand(b + 1).GetMaskBand().ReadAsArray() for b in range(4)])
            source = None
            cls.cases.append((name, path, masks))

    @staticmethod
    def native_read(reader, indexes, output, window, boundless, budget):
        """Use the C executor as the authority for admission transparency."""
        info = reader.metadata.images[0]
        geometry = _read_geometry.request(cr.windows.Window(*window), info, output.shape[-2:], boundless=boundless, fill_value=None)
        selection = None if indexes is None else (ct.c_uint32 * len(indexes))(*indexes)
        destination = _native_read_descriptor(output, 1 if indexes is None else len(indexes))
        policy = _ReadPolicyV1()
        policy.abi_size = ct.sizeof(policy)
        policy.backend = 1
        policy.memory_budget_bytes = budget
        policy.allow_sub_batches = 1
        policy.max_workers = 8
        error = _core._error()
        _core._check(_masks._library().cugeo_raster_dataset_read_masks_host(
            reader._source._source, 0, ct.byref(geometry), 1, selection,
            0 if indexes is None else len(indexes), indexes is None,
            ct.byref(destination), ct.byref(policy), None, ct.byref(error)), error)

    def minimum(self, reader, indexes, output, window, boundless):
        low, high = 1, 1 << 24
        self.native_read(reader, indexes, output, window, boundless, high)
        while low < high:
            middle = low + (high - low) // 2
            try:
                self.native_read(reader, indexes, output, window, boundless, middle)
                high = middle
            except errors.ResourceLimitError as failure:
                self.assertEqual(failure.code, 8)
                low = middle + 1
        return high

    def test_worker_policy_and_exact_budget_follow_host_executor(self):
        # python-errors-contract.md requires admission before warning; the native
        # executor owns budget admission, while GDAL owns every expected mask.
        scenarios = (
            (1, (7, 3, 16, 9), (9, 16), False, False),
            ([1], (7, 3, 16, 9), (9, 16), False, True),
            ([1, 1], (7.25, 3.25, 16.5, 9.5), (5, 7), False, True),
            ([3, 1], (-3, -2, 16, 9), (7, 11), True, False),
            ([4], (-3, -2, 16, 9), (9, 16), True, True),
            ([1, 2, 3, 4], (7, 3, 16, 9), (9, 16), False, True),
            (None, (7.25, 3.25, 16.5, 9.5), (5, 7), False, True))
        for name, path, masks in self.cases:
            with cr.open(path) as reader:
                for indexes, window, size, boundless, strided in scenarios:
                    with self.subTest(source=name, indexes=indexes, boundless=boundless, strided=strided):
                        dataset = indexes is None
                        selected = [indexes] if isinstance(indexes, int) else indexes
                        shape = size if dataset or isinstance(indexes, int) else (len(indexes), *size)
                        backing = np.full(tuple(n * 2 for n in shape) if strided else shape, 79, 'uint8')
                        slices = tuple(slice(None, None, 2) for _ in shape) if strided else (...,)
                        output = backing[slices]
                        minimum = self.minimum(reader, selected, output, window, boundless)
                        expected, _ = grid_model(masks, window, size, boundless)
                        expected = (expected[3] if dataset
                                    else expected[indexes - 1] if isinstance(indexes, int)
                                    else expected[np.asarray(indexes) - 1])
                        call = reader.dataset_mask if dataset else lambda **kw: reader.read_masks(indexes, **kw)
                        for action in ('always', 'error'):
                            backing.fill(79)
                            before = (backing.tobytes(), output.shape, output.strides, output.dtype, output.ctypes.data)
                            with warnings.catch_warnings(record=True) as seen:
                                warnings.simplefilter(action, errors.NodataShadowWarning)
                                with self.assertRaises(errors.ResourceLimitError) as caught:
                                    call(out=output, window=cr.windows.Window(*window), boundless=boundless,
                                         memory_budget_bytes=minimum - 1, max_workers=8)
                            self.assertEqual(caught.exception.code, 8)
                            self.assertEqual(seen, [])
                            self.assertEqual(before, (backing.tobytes(), output.shape, output.strides,
                                                       output.dtype, output.ctypes.data))
                        backing.fill(79)
                        before = (backing.tobytes(), output.shape, output.strides, output.dtype, output.ctypes.data)
                        with warnings.catch_warnings():
                            warnings.simplefilter('error', errors.NodataShadowWarning)
                            with self.assertRaises(errors.NodataShadowWarning):
                                call(out=output, window=cr.windows.Window(*window), boundless=boundless,
                                     memory_budget_bytes=minimum, max_workers=8)
                        self.assertEqual(before, (backing.tobytes(), output.shape, output.strides,
                                                   output.dtype, output.ctypes.data))
                        for sub_batches in (False, True):
                            backing.fill(79)
                            with warnings.catch_warnings(record=True) as seen:
                                warnings.simplefilter('always', errors.NodataShadowWarning)
                                self.assertIs(call(out=output, window=cr.windows.Window(*window), boundless=boundless,
                                    memory_budget_bytes=minimum, max_workers=8, allow_sub_batches=sub_batches), output)
                            self.assertEqual([w.category for w in seen], [errors.NodataShadowWarning] * 4)
                            want = np.full_like(backing, 79)
                            want[slices] = expected
                            np.testing.assert_array_equal(backing, want)

    def test_fill_order_refusal_precedes_promoted_warning(self):
        source = gdal.GetDriverByName('GTiff').Create(
            str(Path(self.temporary.name) / 'canonical.tif'), 33, 19, 4,
            gdal.GDT_Byte, ['PHOTOMETRIC=RGB', 'COMPRESS=NONE'])
        for b in range(4):
            band = source.GetRasterBand(b + 1)
            band.SetColorInterpretation((3, 4, 5, 6)[b])
            band.SetNoDataValue(0)
            band.Fill(13 + b)
        band = source = None
        path = Path(self.temporary.name) / 'fill-order.tif'
        shutil.copyfile(Path(self.temporary.name) / 'canonical.tif', path)
        source = gdal.Open(str(path))
        band = source.GetRasterBand(1)
        offset = int(band.GetMetadataItem('BLOCK_OFFSET_0_0', 'TIFF'))
        length = int(band.GetMetadataItem('BLOCK_SIZE_0_0', 'TIFF'))
        expected = source.ReadAsArray()
        band = source = None
        content = bytearray(path.read_bytes())
        content[offset:offset + length] = bytes(int(f'{v:08b}'[::-1], 2) for v in content[offset:offset + length])
        path.write_bytes(content)
        set_last_directory_tag(path, 266, 3, 2)
        reference = gdal.Open(str(path))
        np.testing.assert_array_equal(reference.ReadAsArray(), expected)
        reference = None
        with cr.open(path) as reader:
            for indexes in (1, [1, 1], [4], None):
                shape = (19, 33) if indexes is None or isinstance(indexes, int) else (len(indexes), 19, 33)
                backing = np.full(tuple(n * 2 for n in shape), 79, 'uint8')
                output = backing[tuple(slice(None, None, 2) for _ in shape)]
                before = (backing.tobytes(), output.shape, output.strides, output.dtype, output.ctypes.data)
                with self.subTest(indexes=indexes), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter('error', errors.NodataShadowWarning)
                    with self.assertRaises(errors.UnsupportedError) as caught:
                        if indexes is None:
                            reader.dataset_mask(out=output)
                        else:
                            reader.read_masks(indexes, out=output)
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(seen, [])
                self.assertEqual(before, (backing.tobytes(), output.shape, output.strides, output.dtype, output.ctypes.data))
