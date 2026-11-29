# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier ordinary native masks, checked against independent GDAL sources."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import struct
import tempfile
import unittest

import numpy as np
from osgeo import gdal

import cugeo.raster as cr
from cugeo.raster import UnsupportedError, CugeoRasterError, errors

CORPUS = Path(__file__).resolve().parents[1] / "tests/data/dataset_masks"
CASES = json.loads((CORPUS / "oracles.json").read_text())


def stored_pixels(case):
    return np.stack([np.frombuffer(bytes.fromhex(plane), dtype=case['dtype']).reshape(case['shape'][1:])
                     for plane in case['pixels_hex']])


def set_last_directory_tag(path, tag, kind, value):
    """Retain GDAL payloads and graph edges while replacing one scalar IFD tag."""
    content = bytearray(path.read_bytes())
    assert content[:4] == b'II*\0'
    link = 4
    while True:
        offset = struct.unpack_from('<I', content, link)[0]
        count = struct.unpack_from('<H', content, offset)[0]
        next_link = offset + 2 + count*12
        if struct.unpack_from('<I', content, next_link)[0] == 0:
            break
        link = next_link
    entries = [bytes(content[offset+2+i*12:offset+2+(i+1)*12]) for i in range(count)]
    entries = [entry for entry in entries if struct.unpack_from('<H', entry)[0] != tag]
    entries.append(struct.pack('<HHII', tag, kind, 1, value))
    entries.sort(key=lambda entry: struct.unpack_from('<H', entry)[0])
    struct.pack_into('<I', content, link, len(content))
    content.extend(struct.pack('<H', len(entries))+b''.join(entries)+struct.pack('<I', 0))
    path.write_bytes(content)


def grid_model(values, window, size, boundless, padding=0):
    """Independent array-index model from stored GDAL samples and corner bounds."""
    _, height, width = values.shape
    x, y, w, h = window
    if not boundless:
        x, end_x = np.clip([x, x+w], 0, width)
        y, end_y = np.clip([y, y+h], 0, height)
        w, h = end_x-x, end_y-y
    rows = np.floor(np.linspace(y, y+h, 2*size[0]+1)[1::2]).astype(int)
    cols = np.floor(np.linspace(x, x+w, 2*size[1]+1)[1::2]).astype(int)
    coverage = ((rows[:, None] >= 0) & (rows[:, None] < height) &
                (cols[None, :] >= 0) & (cols[None, :] < width))
    result = values[:, rows.clip(0, height-1)[:, None], cols.clip(0, width-1)[None, :]].copy()
    result[:, ~coverage] = padding
    return result, coverage


class DatasetMasksHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not CASES:
            raise RuntimeError("the independent source-mask corpus is empty")
        if gdal.VersionInfo('RELEASE_NAME') != '3.8.4':
            raise RuntimeError("GDAL 3.8.4 is required")
        gdal.UseExceptions()

    def test_host_build_allocating_pixels(self):
        if cr.diagnostics.capabilities()['cuda']:
            self.skipTest('requires a host-only build')
        pixels = stored_pixels(CASES['all_valid'])
        with cr.open(CORPUS / 'all_valid.tif') as ds:
            np.testing.assert_array_equal(ds.read(1), pixels[0], strict=True)
            for indexes in (None, 1, [1], [1, 1]):
                selected = pixels if indexes is None else pixels[[0] if indexes == 1 else [b-1 for b in indexes]]
                if indexes == 1:
                    selected = selected[0]
                for options, expected in (
                    ({}, selected),
                    ({'out_dtype': 'float64'}, selected.astype('float64')),
                    ({'window': ((0, 2), (1, 3))}, selected[..., :2, 1:3]),
                    ({'out_shape': (8, 8) if indexes == 1 else (len(selected), 8, 8)},
                     np.repeat(np.repeat(selected, 2, axis=-2), 2, axis=-1)),
                ):
                    with self.subTest(indexes=indexes, options=options):
                        actual, receipt = ds.read(indexes, return_receipt=True, **options)
                        self.assertIs(type(actual), np.ndarray)
                        np.testing.assert_array_equal(actual, expected, strict=True)
                        # io._types.DatasetReadReceipt specifies ownership extents and transfers.
                        self.assertEqual(receipt.output_residency, 'host')
                        self.assertEqual(receipt.allocated_output_bytes, actual.nbytes)
                        self.assertEqual(receipt.caller_output_bytes, 0)
                        self.assertEqual(receipt.host_to_device_bytes, 0)
                        self.assertEqual(receipt.device_to_host_bytes, 0)
                        self.assertTrue(receipt.synchronized)
                destination = np.empty((*selected.shape[:-1], selected.shape[-1]*2), dtype='float32')[..., ::2]
                self.assertIs(ds.read(indexes, out=destination, out_dtype='float16'), destination)
                np.testing.assert_array_equal(destination, selected.astype('float32'), strict=True)
            _, allocated = ds.read(return_receipt=True)
            _, supplied = ds.read(out=np.empty_like(pixels), return_receipt=True)
            # DatasetReadReceipt counts the output allocation with execution allocations.
            self.assertEqual(allocated.operation_allocation_count, supplied.operation_allocation_count + 1)
            empty, receipt = ds.read(1, window=((0, 0), (0, 2)), return_receipt=True)
            self.assertEqual(empty.shape, (0, 2))
            self.assertEqual(receipt.output_residency, 'host')
            self.assertEqual(receipt.allocated_output_bytes, 0)
            self.assertTrue(receipt.synchronized)
            expected = np.pad(pixels[0], ((1, 0), (1, 0)), constant_values=23)
            actual = ds.read(1, window=cr.windows.Window(-1, -1, 5, 5),
                             boundless=True, fill_value=23)
            np.testing.assert_array_equal(actual, expected, strict=True)

    def test_host_build_read_execution_selectors(self):
        if cr.diagnostics.capabilities()['cuda']:
            self.skipTest('requires a host-only build')
        from enum import Enum
        from cugeo.raster import io

        class Codec(Enum):
            NVTIFF = 'nvtiff'

        expected = stored_pixels(CASES['all_valid'])[0]
        with cr.open(CORPUS / 'all_valid.tif') as ds:
            for options in ({'stream': 123}, {'context': 1}, {'backend': 'nvtiff'},
                            {'backend': Codec.NVTIFF}):
                with self.subTest(options=options):
                    with self.assertRaises(UnsupportedError) as caught:
                        ds.read(1, **options)
                    self.assertEqual(caught.exception.code, 2)
            for backend in (None, 'auto', 'native', 'native-tiff',
                            io.ReadBackendPolicy.AUTO, io.ReadBackendPolicy.NATIVE_TIFF):
                with self.subTest(backend=backend):
                    actual = ds.read(1, backend=backend)
                    self.assertIs(type(actual), np.ndarray)
                    np.testing.assert_array_equal(actual, expected, strict=True)
            for backend in ('invalid', 'nvjpeg2k', 0, True, []):
                for window in (None, cr.windows.Window(0, 0, 0, 2)):
                    with self.subTest(backend=backend, window=window), self.assertRaises(ValueError):
                        ds.read(1, backend=backend, window=window)

    def test_all_corpus_sources_flags_pixels_and_strided_selection(self):
        for name, case in CASES.items():
            with self.subTest(case=name), cr.open(CORPUS / (name + '.tif')) as ds:
                want = np.asarray(case['band_masks'], dtype='uint8')
                self.assertEqual([sum(map(int, flags)) for flags in ds.mask_flag_enums], case['mask_flags'])
                for indexes in (None, 1, [1], [ds.count, 1, ds.count]):
                    selected = list(range(ds.count)) if indexes is None else [indexes-1] if isinstance(indexes, int) else [b-1 for b in indexes]
                    expected = want[selected]
                    pixels = stored_pixels(case)[selected]
                    if isinstance(indexes, int):
                        expected, pixels = expected[0], pixels[0]
                    backing = np.full(tuple(2*v for v in expected.shape), 79, dtype='uint8')
                    output = backing[tuple(slice(None, None, 2) for _ in expected.shape)]
                    self.assertIs(ds.read_masks(indexes, out=output), output)
                    np.testing.assert_array_equal(output, expected)
                    self.assertTrue(np.all(backing[..., 1::2] == 79))
                    data = np.empty(pixels.shape, dtype=case['dtype'])
                    self.assertIs(ds.read(indexes, out=data, masked=False), data)
                    np.testing.assert_array_equal(data, pixels)
                output = np.empty(case['shape'][1:], dtype='uint8')
                returned, receipt = ds.dataset_mask(out=output, return_receipt=True)
                self.assertIs(returned, output)
                self.assertEqual(receipt.output_residency, 'host')
                self.assertEqual(receipt.codec, 'native-mask-sources')
                self.assertEqual(receipt.source_bands, tuple(range(1, ds.count+1)))
                np.testing.assert_array_equal(output, case['dataset_mask'])

    def test_nearest_geometry_and_fill_are_per_band(self):
        grids = [((0, 0, 4, 4), (2, 3), False), ((.3, .2, 3.2, 2.7), (5, 7), False),
                 ((-2, -.5, 5, 4.5), (3, 5), False), ((-1, -2, 7, 8), (5, 7), True),
                 ((8, 9, 3, 2), (2, 3), True)]
        for name in ('all_valid', 'nodata', 'internal', 'shared_sidecar', 'per_band_sidecar'):
            case = CASES[name]
            raw, masks = stored_pixels(case), np.asarray(case['band_masks'], dtype='uint8')
            with cr.open(CORPUS / (name + '.tif')) as ds:
                for window, size, boundless in grids:
                    for indexes in (1, [2, 1, 2]):
                        selection = [0] if indexes == 1 else [1, 0, 1]
                        for fill in (None, 7):
                            with self.subTest(case=name, window=window, size=size, indexes=indexes, fill=fill):
                                expected_mask, covered = grid_model(masks, window, size, boundless)
                                padding = fill if fill is not None else (case['nodata'] or 0)
                                expected, _ = grid_model(raw, window, size, boundless, padding)
                                if not boundless and fill is not None:
                                    expected[expected_mask == 0] = fill
                                expected, expected_mask = expected[selection], expected_mask[selection]
                                if indexes == 1:
                                    expected, expected_mask = expected[0], expected_mask[0]
                                output = np.full(expected.shape, 81, dtype=raw.dtype)
                                mask = np.full(expected.shape, 82, dtype='uint8')
                                ds.read(indexes, out=output, window=cr.windows.Window(*window), boundless=boundless, fill_value=fill)
                                ds.read_masks(indexes, out=mask, window=cr.windows.Window(*window), boundless=boundless)
                                np.testing.assert_array_equal(output, expected)
                                np.testing.assert_array_equal(mask, expected_mask)
                                combined = np.empty(size, dtype='uint8')
                                ds.dataset_mask(out=combined, window=cr.windows.Window(*window), boundless=boundless)
                                all_masks, _ = grid_model(masks, window, size, boundless)
                                want = all_masks[0] if case['mask_flags'][0] & 2 else np.any(all_masks, axis=0).astype('uint8')*255
                                np.testing.assert_array_equal(combined, want)

    def test_default_window_uses_bounded_fill_with_boundless_flag(self):
        case = CASES['nodata']
        with cr.open(CORPUS/'nodata.tif') as ds:
            out = np.empty(case['shape'], dtype='uint8')
            ds.read(out=out, boundless=True, fill_value=7)
            want = stored_pixels(case).copy()
            want[np.asarray(case['band_masks']) == 0] = 7
            np.testing.assert_array_equal(out, want)

    def test_overview_association_and_unrelated_directory(self):
        case = CASES['internal_overview']
        with cr.open(CORPUS/'internal_overview.tif') as ds:
            overviews = [image for image in ds.metadata.images if image.role == 'overview']
            self.assertTrue(overviews)
            for image, oracle in zip(overviews, case['overviews'], strict=True):
                out = np.empty((ds.count, *oracle['shape']), dtype='uint8')
                ds.read_masks(out=out, image=image.index)
                np.testing.assert_array_equal(out, oracle['band_masks'])
        case = CASES['unrelated_directory']['unrelated_directory']
        with cr.open(CORPUS/'unrelated_directory.tif') as ds:
            out = np.empty((1, *case['shape']), dtype='uint8')
            ds.read_masks(out=out, image=case['directory']-1)
            np.testing.assert_array_equal(out[0], case['band_mask'])

    def test_sidecar_snapshot_and_refresh(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            shutil.copyfile(CORPUS/'shared_sidecar.tif', path)
            shutil.copyfile(CORPUS/'shared_sidecar.tif.msk', str(path)+'.msk')
            with cr.open(path) as ds:
                sidecar = Path(str(path)+'.msk')
                sidecar.unlink()
                out = np.empty((ds.count, ds.height, ds.width), dtype='uint8')
                ds.read_masks(out=out)
                np.testing.assert_array_equal(out, CASES['shared_sidecar']['band_masks'])
                ds.refresh()
                ds.read_masks(out=out)
                np.testing.assert_array_equal(out, CASES['nodata']['band_masks'])
                sidecar.write_bytes(b'broken sidecar')
                ds.refresh()
                with self.assertRaises(CugeoRasterError) as failure:
                    ds.read_masks(out=out)
                self.assertEqual(failure.exception.code, 4)
                np.testing.assert_array_equal(out, CASES['nodata']['band_masks'])
                sidecar.unlink()
                ds.refresh()
                ds.read_masks(out=out)
                np.testing.assert_array_equal(out, CASES['nodata']['band_masks'])
            np.testing.assert_array_equal(out, CASES['nodata']['band_masks'])

    def test_relative_source_path_survives_working_directory_change(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            shutil.copyfile(CORPUS/'shared_sidecar.tif', path/'source.tif')
            shutil.copyfile(CORPUS/'shared_sidecar.tif.msk', path/'source.tif.msk')
            try:
                os.chdir(path)
                with cr.open('source.tif') as ds:
                    os.chdir(original)
                    out = np.empty((ds.count, ds.height, ds.width), dtype='uint8')
                    ds.read_masks(out=out)
                    np.testing.assert_array_equal(out, CASES['shared_sidecar']['band_masks'])
                    ds.refresh()
                    ds.read_masks(out=out)
                    np.testing.assert_array_equal(out, CASES['shared_sidecar']['band_masks'])
            finally:
                os.chdir(original)

    def test_recognized_capability_gaps_do_not_modify_output(self):
        class Device:
            @property
            def __cuda_array_interface__(self):
                raise AssertionError('masked rejection must precede device interface access')
        with cr.open(CORPUS/'nodata.tif') as ds:
            out = np.full((2, 4, 4), 91, dtype='uint8')
            for call in (lambda: ds.read(out=out, masked=True),
                         lambda: ds.read(out=Device(), masked=True),
                         lambda: ds.read_masks(out=out, resampling=cr.enums.Resampling.bilinear),
                         lambda: ds.read_masks(), lambda: ds.dataset_mask(),
                         lambda: ds.read_masks(out=out, window=cr.windows.Window(-.5, 0, 4, 4), boundless=True),
                         lambda: ds.read(out=np.ma.array(out))):
                with self.assertRaises(UnsupportedError) as failure:
                    call()
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)
            with self.assertRaises(errors.ResourceLimitError) as failure:
                ds.read_masks(out=out, memory_budget_bytes=1)
            self.assertEqual(failure.exception.code, 8)
            np.testing.assert_array_equal(out, 91)

    def test_fractional_bounded_fill_uses_destination_conversion(self):
        from scripts.dtype_model import converted

        case = CASES['nodata']
        expected = stored_pixels(case).copy()
        expected[np.asarray(case['band_masks']) == 0] = converted(1.5, 'uint8')
        with cr.open(CORPUS/'nodata.tif') as ds:
            out = np.full(expected.shape, 91, 'uint8')
            self.assertIs(ds.read(out=out, fill_value=1.5), out)
            np.testing.assert_array_equal(out, expected)

    def test_invalid_arguments_do_not_modify_output(self):
        with cr.open(CORPUS/'nodata.tif') as ds:
            out = np.full((2, 4, 4), 91, dtype='uint8')
            for call in (lambda: ds.read_masks(out=out, out_shape=out.shape),
                         lambda: ds.read_masks(0, out=out[0]),
                         lambda: ds.read_masks(out=out.astype('uint16')),
                         lambda: ds.read_masks(out=out[:, :, ::-1]),
                         lambda: ds.read(out=out, masked=1)):
                with self.assertRaises((ValueError, TypeError, IndexError)):
                    call()
                np.testing.assert_array_equal(out, 91)

    def test_sample_domain_nodata_and_portable_pixel_codecs(self):
        declarations = [('uint8', gdal.GDT_Byte, 1.5, [0, 1, 2, 7]),
                        ('uint16', gdal.GDT_UInt16, 1.5, [0, 1, 2, 7]),
                        ('int16', gdal.GDT_Int16, -1.5, [-2, -1, 0, 7]),
                        ('int32', gdal.GDT_Int32, -1.5, [-2, -1, 0, 7]),
                        ('float32', gdal.GDT_Float32, .1, [0, .1, 2, 7]),
                        ('float64', gdal.GDT_Float64, np.nan, [0, np.nan, 2, 7]),
                        ('uint16', gdal.GDT_UInt16, 65536, [0, 1, 2, 7]),
                        ('int16', gdal.GDT_Int16, -32769, [-2, -1, 0, 7]),
                        ('uint8', gdal.GDT_Byte, np.nan, [0, 1, 2, 7])]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'domain.tif'
            for dtype, native_type, nodata, values in declarations:
                for codec in ('NONE', 'LZW', 'DEFLATE'):
                    with self.subTest(dtype=dtype, nodata=nodata, codec=codec):
                        data = np.array([values, values[::-1]], dtype=dtype)
                        ds = gdal.GetDriverByName('GTiff').Create(str(path), 4, 2, 1, native_type, ['COMPRESS='+codec])
                        ds.GetRasterBand(1).WriteArray(data)
                        ds.GetRasterBand(1).SetNoDataValue(nodata)
                        ds = None
                        reference = gdal.Open(str(path))
                        expected = reference.GetRasterBand(1).GetMaskBand().ReadAsArray()
                        reference = None
                        with cr.open(path) as reader:
                            out = np.empty((2, 4), dtype='uint8')
                            reader.read_masks(1, out=out)
                            np.testing.assert_array_equal(out, expected)
                            pixels = np.empty_like(data)
                            reader.read(1, out=pixels)
                            np.testing.assert_array_equal(pixels, data)
                            if (dtype == 'uint16' and nodata == 65536) or (dtype == 'int16' and nodata == -32769) or (dtype == 'uint8' and np.isnan(nodata)):
                                self.assertEqual(reader.mask_flag_enums, ([cr.MaskFlags.all_valid],))

    def test_gray_alpha_and_compressed_external_masks(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            for dtype, native in [('uint8', gdal.GDT_Byte), ('uint16', gdal.GDT_UInt16)]:
                data = np.array([[0, 1, 128, 255], [255, 128, 1, 0]], dtype=dtype)
                ds = gdal.GetDriverByName('GTiff').Create(str(path), 4, 2, 2, native)
                ds.GetRasterBand(1).WriteArray(data)
                ds.GetRasterBand(2).WriteArray(data)
                ds.GetRasterBand(2).SetColorInterpretation(gdal.GCI_AlphaBand)
                ds = None
                reference = gdal.Open(str(path))
                masks = np.stack([reference.GetRasterBand(i).GetMaskBand().ReadAsArray() for i in (1, 2)])
                flags = [reference.GetRasterBand(i).GetMaskFlags() for i in (1, 2)]
                reference = None
                with cr.open(path) as reader:
                    out = np.empty((2, 2, 4), dtype='uint8')
                    reader.read_masks(out=out)
                    np.testing.assert_array_equal(out, masks)
                    self.assertEqual([sum(map(int, row)) for row in reader.mask_flag_enums], flags)
                    combined = np.empty((2, 4), dtype='uint8')
                    reader.dataset_mask(out=combined)
                    np.testing.assert_array_equal(combined, masks[0])
            for codec in ('NONE', 'LZW', 'DEFLATE'):
                shutil.copyfile(CORPUS/'all_valid.tif', path)
                side = gdal.GetDriverByName('GTiff').Create(str(path)+'.msk', 4, 4, 1, gdal.GDT_Byte, ['COMPRESS='+codec])
                side.SetMetadata({'INTERNAL_MASK_FLAGS_1': '2', 'INTERNAL_MASK_FLAGS_2': '2'})
                mask = np.array(CASES['shared_sidecar']['band_masks'][0], dtype='uint8')
                side.GetRasterBand(1).WriteArray(mask)
                side = None
                with cr.open(path) as reader:
                    out = np.empty((2, 4, 4), dtype='uint8')
                    reader.read_masks(out=out)
                    np.testing.assert_array_equal(out, np.stack([mask, mask]))

    def test_pam_tuple_and_malformed_required_sidecars_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            shutil.copyfile(CORPUS/'all_valid.tif', path)
            variants = [('.msk', b'bad TIFF', 4),
                        ('.aux.xml', b'<PAMDataset><PAMRasterBand band="1"><NoDataValue>0</NoDataValue></PAMRasterBand></PAMDataset>', 2),
                        ('.aux.xml', b'<PAMDataset><PAMRasterBand band="2"><ColorInterp>Alpha</ColorInterp></PAMRasterBand></PAMDataset>', 2)]
            for suffix, payload, code in variants:
                side = Path(str(path)+suffix)
                side.write_bytes(payload)
                with cr.open(path) as reader:
                    reader.refresh()
                    out = np.full((2, 4, 4), 91, dtype='uint8')
                    with self.assertRaises(CugeoRasterError) as failure:
                        reader.read_masks(out=out)
                    self.assertEqual(failure.exception.code, code)
                    np.testing.assert_array_equal(out, 91)
                side.unlink()
            ds = gdal.Open(str(path), gdal.GA_Update)
            ds.SetMetadataItem('NODATA_VALUES', '0 0')
            ds = None
            with cr.open(path) as reader:
                reader.refresh()
                out = np.full((2, 4, 4), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)
            shutil.copyfile(CORPUS/'shared_sidecar.tif.msk', str(path)+'.msk')
            with cr.open(path) as reader:
                out = np.empty((2, 4, 4), dtype='uint8')
                reader.read_masks(out=out)
                np.testing.assert_array_equal(out, CASES['shared_sidecar']['band_masks'])
            Path(str(path)+'.msk').unlink()
            shutil.copyfile(CORPUS/'internal.tif', path)
            Path(str(path)+'.msk').write_bytes(b'irrelevant broken TIFF')
            with cr.open(path) as reader:
                reader.refresh()
                out = np.empty((2, 4, 4), dtype='uint8')
                reader.read_masks(out=out)
                np.testing.assert_array_equal(out, CASES['internal']['band_masks'])

    def test_uppercase_mask_sidecar_matches_gdal(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            shutil.copyfile(CORPUS/'shared_sidecar.tif', path)
            shutil.copyfile(CORPUS/'shared_sidecar.tif.msk', str(path)+'.MSK')
            oracle = gdal.Open(str(path))
            expected = np.stack([oracle.GetRasterBand(i+1).GetMaskBand().ReadAsArray()
                                 for i in range(oracle.RasterCount)])
            flags = [oracle.GetRasterBand(i+1).GetMaskFlags() for i in range(oracle.RasterCount)]
            oracle = None
            self.assertEqual(flags, CASES['shared_sidecar']['mask_flags'])
            with cr.open(path) as reader:
                self.assertEqual([sum(map(int, f)) for f in reader.mask_flag_enums], flags)
                out = np.empty(expected.shape, dtype='uint8')
                reader.read_masks(out=out)
                np.testing.assert_array_equal(out, expected)
                reader.refresh()
                reader.read_masks(out=out)
                np.testing.assert_array_equal(out, expected)

    def test_pam_alpha_is_detected_and_benign_pam_is_admitted(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            shutil.copyfile(CORPUS/'all_valid.tif', path)
            pam = Path(str(path)+'.aux.xml')
            pam.write_text('<PAMDataset><PAMRasterBand band="2"><ColorInterp>Alpha</ColorInterp></PAMRasterBand></PAMDataset>')
            with gdal.config_option('GDAL_PAM_ENABLED', 'YES'):
                oracle = gdal.Open(str(path))
                self.assertEqual([oracle.GetRasterBand(i).GetMaskFlags() for i in (1, 2)], [6, 1])
                oracle = None
            with cr.open(path) as reader:
                reader.refresh()
                out = np.full((2, 4, 4), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)
            pam.write_text('<PAMDataset><Metadata><MDI key="description">ordinary image</MDI></Metadata></PAMDataset>')
            with cr.open(path) as reader:
                out = np.empty((2, 4, 4), dtype='uint8')
                reader.read_masks(out=out)
                np.testing.assert_array_equal(out, CASES['all_valid']['band_masks'])

    def test_dataset_combination_refuses_unqualified_color_override(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            values = np.array([[[0, 1, 0, 1]], [[0, 0, 1, 1]],
                               [[1, 0, 0, 1]], [[1, 1, 1, 0]]], dtype='uint8')
            source = gdal.GetDriverByName('GTiff').Create(str(path), 4, 1, 4, gdal.GDT_Byte,
                                                        ['PHOTOMETRIC=MINISBLACK'])
            for i, plane in enumerate(values):
                source.GetRasterBand(i+1).WriteArray(plane)
                source.GetRasterBand(i+1).SetNoDataValue(0)
            source.GetRasterBand(1).SetColorInterpretation(gdal.GCI_RedBand)
            source = None
            oracle = gdal.Open(str(path))
            self.assertEqual(oracle.GetRasterBand(1).GetColorInterpretation(), gdal.GCI_RedBand)
            expected = np.stack([oracle.GetRasterBand(i+1).GetMaskBand().ReadAsArray() for i in range(4)])
            oracle = None
            with cr.open(path) as reader:
                per_band = np.empty(values.shape, dtype='uint8')
                reader.read_masks(out=per_band)
                np.testing.assert_array_equal(per_band, expected)
                out = np.full((1, 4), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.dataset_mask(out=out)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)

    def test_multiblock_mask_geometry_and_partial_edges(self):
        cases = {name: case for name, case in CASES.items() if name.startswith('multiblock_')}
        self.assertTrue(cases)
        for name, case in cases.items():
            masks = np.asarray(case['band_masks'], dtype='uint8')
            pixels = stored_pixels(case)
            for window, shape, boundless in [((0, 0, 37, 23), (13, 19), False),
                                              ((13.25, 3.75, 21, 17), (11, 17), False),
                                              ((-3, -2, 43, 29), (29, 43), True)]:
                with self.subTest(case=name, window=window), cr.open(CORPUS/(name+'.tif')) as reader:
                    out = np.full((1, shape[0]*2, shape[1]*2), 91, dtype='uint8')[:, ::2, ::2]
                    want, _ = grid_model(masks, window, shape, boundless)
                    self.assertIs(reader.read_masks(out=out, window=cr.windows.Window(*window), boundless=boundless), out)
                    np.testing.assert_array_equal(out, want)
                    data = np.empty_like(out)
                    reader.read(out=data, window=cr.windows.Window(*window), boundless=boundless)
                    want_data, _ = grid_model(pixels, window, shape, boundless)
                    np.testing.assert_array_equal(data, want_data)

    def test_mask_association_refusal_boundaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            shutil.copyfile(CORPUS/'unrelated_directory.tif', path)
            page = gdal.GetDriverByName('GTiff').Create(str(path), 4, 4, 1, gdal.GDT_Byte,
                                                      ['APPEND_SUBDATASET=YES', 'NBITS=1'])
            page.GetRasterBand(1).WriteArray(np.zeros((4, 4), dtype='uint8'))
            page = None
            set_last_directory_tag(path, 254, 4, 4)
            set_last_directory_tag(path, 262, 3, 4)
            oracle = gdal.Open('GTIFF_DIR:2:'+str(path))
            expected = oracle.GetRasterBand(1).GetMaskBand().ReadAsArray()
            oracle = None
            with cr.open(path) as reader:
                out = np.full((2, 4, 4), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)
                other = np.empty((1, 4, 4), dtype='uint8')
                reader.read_masks(out=other, image=1)
                np.testing.assert_array_equal(other[0], expected)
            shutil.copyfile(CORPUS/'internal_uncompressed.tif', path)
            set_last_directory_tag(path, 256, 4, 3)
            with cr.open(path) as reader:
                out = np.full((1, 4, 4), 91, dtype='uint8')
                with self.assertRaises(errors.RasterIOError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 4)
                self.assertEqual(failure.exception.context["operation"], "dataset.read")
                np.testing.assert_array_equal(out, 91)
            shutil.copyfile(CORPUS/'all_valid.tif', path)
            side = gdal.GetDriverByName('GTiff').Create(str(path)+'.msk', 4, 4, 1, gdal.GDT_Byte)
            side.GetRasterBand(1).WriteArray(np.zeros((4, 4), dtype='uint8'))
            side = None
            with cr.open(path) as reader:
                out = np.full((2, 4, 4), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)
            image = gdal.Open(str(path), gdal.GA_Update)
            image.BuildOverviews('NEAREST', [2])
            image = None
            side = gdal.Open(str(path)+'.msk', gdal.GA_Update)
            side.SetMetadata({'INTERNAL_MASK_FLAGS_1': '2', 'INTERNAL_MASK_FLAGS_2': '2'})
            side.BuildOverviews('NEAREST', [2])
            side = None
            side_path = Path(str(path)+'.msk')
            side = gdal.GetDriverByName('GTiff').Create(str(side_path), 2, 2, 1, gdal.GDT_Byte,
                                                      ['APPEND_SUBDATASET=YES'])
            side = None
            set_last_directory_tag(side_path, 254, 4, 1)
            with cr.open(path) as reader:
                overview = next(image for image in reader.metadata.images if image.role == 'overview')
                out = np.full((2, 2, 2), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out, image=overview.index)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)

    def test_unqualified_xml_color_meaning_is_not_all_valid(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            content = bytearray((CORPUS/'all_valid.tif').read_bytes())
            root = struct.unpack_from('<I', content, 4)[0]
            count = struct.unpack_from('<H', content, root)[0]
            entries = [bytes(content[root+2+i*12:root+2+(i+1)*12]) for i in range(count)]
            xml = b'<GDALMetadata><Item name="COLORINTERP" sample="1" role="colorinterp">Alpha</Item></GDALMetadata>\0'
            offset = len(content)
            content.extend(xml)
            entries.append(struct.pack('<HHII', 42112, 2, len(xml), offset))
            entries.sort(key=lambda entry: struct.unpack_from('<H', entry)[0])
            new_root = len(content)
            content.extend(struct.pack('<H', len(entries))+b''.join(entries)+struct.pack('<I', 0))
            struct.pack_into('<I', content, 4, new_root)
            path.write_bytes(content)
            with cr.open(path) as reader:
                out = np.full((2, 4, 4), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)

    def test_base_mask_fallback_and_associated_external_overview(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            for external in (False, True):
                shutil.copyfile(CORPUS/'nodata.tif', path)
                ds = gdal.Open(str(path), gdal.GA_Update)
                ds.BuildOverviews('NEAREST', [2])
                if not external:
                    with gdal.config_option('GDAL_TIFF_INTERNAL_MASK', 'YES'):
                        ds.CreateMaskBand(gdal.GMF_PER_DATASET)
                    ds.GetRasterBand(1).GetMaskBand().WriteArray(np.asarray(CASES['internal']['band_masks'][0], dtype='uint8'))
                ds = None
                if external:
                    shutil.copyfile(CORPUS/'shared_sidecar.tif.msk', str(path)+'.msk')
                    side = gdal.Open(str(path)+'.msk', gdal.GA_Update)
                    side.BuildOverviews('NEAREST', [2])
                    side.GetRasterBand(1).GetOverview(0).WriteArray(np.full((2, 2), 128, dtype='uint8'))
                    side = None
                    expected = np.full((2, 2), 128, dtype='uint8')
                else:
                    reference = gdal.Open(str(path))
                    expected = reference.GetRasterBand(1).GetMaskBand().ReadAsArray(buf_xsize=2, buf_ysize=2)
                    reference = None
                with cr.open(path) as reader:
                    overview = next(image for image in reader.metadata.images if image.role == 'overview')
                    output = np.empty((2, 2, 2), dtype='uint8')
                    reader.read_masks(out=output, image=overview.index)
                    np.testing.assert_array_equal(output, np.stack([expected, expected]))
                    pixels = np.empty((2, 2, 2), dtype='uint8')
                    reader.read(out=pixels, image=overview.index)
                    reference = gdal.Open(str(path))
                    want = np.stack([reference.GetRasterBand(b).GetOverview(0).ReadAsArray() for b in (1, 2)])
                    np.testing.assert_array_equal(pixels, want)
                    reference = None

    def test_mismatched_and_corrupt_required_storage_is_io_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            shutil.copyfile(CORPUS/'all_valid.tif', path)
            side = gdal.GetDriverByName('GTiff').Create(str(path)+'.msk', 3, 4, 1, gdal.GDT_Byte)
            side.SetMetadata({'INTERNAL_MASK_FLAGS_1': '2', 'INTERNAL_MASK_FLAGS_2': '2'})
            side = None
            with cr.open(path) as reader:
                out = np.full((2, 4, 4), 91, dtype='uint8')
                with self.assertRaises(errors.RasterIOError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 4)
                self.assertEqual(failure.exception.context["operation"], "dataset.read")
                np.testing.assert_array_equal(out, 91)
            Path(str(path)+'.msk').unlink()
            shutil.copyfile(CORPUS/'internal.tif', path)
            reference = gdal.Open('GTIFF_DIR:2:'+str(path))
            offset = int(reference.GetRasterBand(1).GetMetadataItem('BLOCK_OFFSET_0_0', 'TIFF'))
            reference = None
            content = bytearray(path.read_bytes())
            content[offset] ^= 255
            path.write_bytes(content)
            with cr.open(path) as reader:
                out = np.full((2, 4, 4), 91, dtype='uint8')
                with self.assertRaises(errors.RasterIOError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 4)
                self.assertEqual(failure.exception.context["operation"], "dataset.read")
                np.testing.assert_array_equal(out, 91)

    def test_unsupported_mask_encodings_and_flags_are_capability_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            shutil.copyfile(CORPUS/'internal_uncompressed.tif', path)
            content = bytearray(path.read_bytes())
            image_ifd = struct.unpack_from('<I', content, 4)[0]
            mask_ifd = struct.unpack_from('<I', content, image_ifd+2+12*struct.unpack_from('<H', content, image_ifd)[0])[0]
            for index in range(struct.unpack_from('<H', content, mask_ifd)[0]):
                entry = mask_ifd + 2 + 12*index
                if struct.unpack_from('<H', content, entry)[0] == 258:
                    struct.pack_into('<H', content, entry+8, 8)
            path.write_bytes(content)
            with cr.open(path) as reader:
                out = np.full((1, 4, 4), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)

    def test_internal_mask_does_not_attach_to_same_size_unrelated_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            shutil.copyfile(CORPUS/'internal.tif', path)
            page = gdal.GetDriverByName('GTiff').Create(str(path), 4, 4, 1, gdal.GDT_Byte, ['APPEND_SUBDATASET=YES'])
            page.GetRasterBand(1).WriteArray(np.zeros((4, 4), dtype='uint8'))
            page = None
            reference = gdal.Open('GTIFF_DIR:3:'+str(path))
            expected = reference.GetRasterBand(1).GetMaskBand().ReadAsArray()
            reference = None
            with cr.open(path) as reader:
                out = np.empty((1, 4, 4), dtype='uint8')
                reader.read_masks(out=out, image=2)
                np.testing.assert_array_equal(out[0], expected)
                base = np.empty((2, 4, 4), dtype='uint8')
                reader.read_masks(out=base)
                np.testing.assert_array_equal(base, CASES['internal']['band_masks'])

    def test_ambiguous_overview_and_nonbyte_sidecar_level_are_unsupported(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            shutil.copyfile(CORPUS/'internal_overview.tif', path)
            page = gdal.GetDriverByName('GTiff').Create(str(path), 2, 2, 2, gdal.GDT_Byte, ['APPEND_SUBDATASET=YES'])
            page = None
            set_last_directory_tag(path, 254, 4, 1)
            with cr.open(path) as reader:
                overview = next(image for image in reader.metadata.images if image.role == 'overview')
                out = np.full((2, 2, 2), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out, image=overview.index)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)
            shutil.copyfile(CORPUS/'shared_sidecar.tif', path)
            ds = gdal.Open(str(path), gdal.GA_Update)
            ds.BuildOverviews('NEAREST', [2])
            ds = None
            side_path = Path(str(path)+'.msk')
            shutil.copyfile(CORPUS/'shared_sidecar.tif.msk', side_path)
            side = gdal.GetDriverByName('GTiff').Create(str(side_path), 2, 2, 1, gdal.GDT_UInt16, ['APPEND_SUBDATASET=YES'])
            side.GetRasterBand(1).WriteArray(np.zeros((2, 2), dtype='uint16'))
            side = None
            set_last_directory_tag(side_path, 254, 4, 1)
            with cr.open(path) as reader:
                overview = next(image for image in reader.metadata.images if image.role == 'overview')
                out = np.full((2, 2, 2), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out, image=overview.index)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)
            shutil.copyfile(CORPUS/'shared_sidecar.tif', path)
            shutil.copyfile(CORPUS/'shared_sidecar.tif.msk', str(path)+'.msk')
            side = gdal.Open(str(path)+'.msk', gdal.GA_Update)
            side.SetMetadataItem('INTERNAL_MASK_FLAGS_1', '16')
            side = None
            with cr.open(path) as reader:
                out = np.full((2, 4, 4), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)


    def test_noncanonical_byte_mask_storage_refuses_composition(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'source.tif'
            side_path = Path(str(path)+'.msk')
            shutil.copyfile(CORPUS/'shared_sidecar.tif', path)
            shutil.copyfile(CORPUS/'shared_sidecar.tif.msk', side_path)
            reference = gdal.Open(str(side_path))
            band = reference.GetRasterBand(1)
            expected = band.ReadAsArray()
            offset = int(band.GetMetadataItem('BLOCK_OFFSET_0_0', 'TIFF'))
            count = int(band.GetMetadataItem('BLOCK_SIZE_0_0', 'TIFF'))
            band = reference = None
            content = bytearray(side_path.read_bytes())
            content[offset:offset+count] = bytes(int(f'{byte:08b}'[::-1], 2) for byte in content[offset:offset+count])
            side_path.write_bytes(content)
            set_last_directory_tag(side_path, 266, 3, 2)
            reference = gdal.Open(str(side_path))
            np.testing.assert_array_equal(reference.GetRasterBand(1).ReadAsArray(), expected)
            reference = None
            with cr.open(path) as reader:
                self.assertEqual(reader.mask_flag_enums, ([cr.MaskFlags.per_dataset],)*2)
                out = np.full((2, 4, 4), 91, dtype='uint8')
                with self.assertRaises(UnsupportedError) as failure:
                    reader.read_masks(out=out)
                self.assertEqual(failure.exception.code, 2)
                np.testing.assert_array_equal(out, 91)

    @unittest.skipUnless(os.environ.get('CUGEO_RASTERIO_FILL_PYTHON'), 'pinned Rasterio 1.4.4 reference interpreter not selected')
    def test_rasterio_144_ordinary_fill_wrapper(self):
        reference_python = os.environ['CUGEO_RASTERIO_FILL_PYTHON']
        program = '''import json,sys,rasterio
from rasterio.windows import Window
assert (rasterio.__version__, rasterio.__gdal_version__) == ('1.4.4','3.8.4')
result=[]
with rasterio.open(sys.argv[1]) as ds:
 for window in (None, Window(0,0,4,4), Window(-1,-1,6,6)):
  for boundless in (False,True):
   for fill in (None,7):
    result.append(ds.read(window=window, boundless=boundless, fill_value=fill, masked=False).tolist())
print(json.dumps(result))'''
        for name in ('nodata', 'internal', 'per_band_sidecar'):
            path = CORPUS/(name+'.tif')
            expected = iter(json.loads(subprocess.check_output([reference_python, '-c', program, str(path)], text=True)))
            with cr.open(path) as reader:
                for window in (None, cr.windows.Window(0, 0, 4, 4), cr.windows.Window(-1, -1, 6, 6)):
                    for boundless in (False, True):
                        for fill in (None, 7):
                            want = next(expected)
                            out = np.empty(np.asarray(want).shape, dtype='uint8')
                            reader.read(out=out, window=window, boundless=boundless, fill_value=fill, masked=False)
                            np.testing.assert_array_equal(out, want)


if __name__ == '__main__':
    unittest.main()
