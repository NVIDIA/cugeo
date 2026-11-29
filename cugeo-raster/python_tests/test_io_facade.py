# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cugeo.raster.windows import Window as _WindowValue

import dataclasses
import inspect
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import cugeo.raster
from cugeo.raster.io._jpeg2000_masks import _Jpeg2000RecordCost
from cugeo.raster import _core
from cugeo.raster._ffi.lifecycle import require_creator_process
from cugeo.raster.io import _abi, _presentation


_LIBRARY_ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURE = str(_LIBRARY_ROOT / "tests/data/sentinel2_bgr_10m_1001x1001.tif")
JP2_FIXTURE = str(_LIBRARY_ROOT / "tests/data/jpeg2000/geojp2_u8_c1.jp2")


def _write_reader_nodata_fixture(path, source, nodata):
    from osgeo import gdal

    data_type = {"uint8": gdal.GDT_Byte, "uint16": gdal.GDT_UInt16,
                 "float32": gdal.GDT_Float32}[source.dtype.name]
    output = gdal.GetDriverByName("GTiff").Create(
        str(path), source.shape[1], source.shape[0], 1, data_type)
    output.GetRasterBand(1).WriteArray(source)
    output = None
    output = gdal.Open(str(path), gdal.GA_Update)
    output.GetRasterBand(1).SetNoDataValue(nodata)
    output = None


class _DeviceOutput:
    def __init__(
        self,
        shape,
        typestr,
        strides,
        *,
        stream=123,
        pointer=0x1000,
        read_only=False,
    ):
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": shape,
            "typestr": typestr,
            "data": (pointer, read_only),
            "strides": strides,
            "stream": stream,
        }


class _Stream:
    ptr = 123


class _SynchronousExecution:
    def __init__(self, *, failure=None, diagnostics=None):
        self.failure = failure
        self.diagnostics = diagnostics or {
            "storage": "file",
            "container_parser": "nvtiff",
            "codec": "nvtiff",
            "device_complete": True,
        }
        self.waited = False
        self.closed = False

    def wait(self):
        self.waited = True
        if self.failure is not None:
            raise self.failure

    def explain(self):
        return self.diagnostics

    def close(self):
        self.closed = True


def _short_entry(tag, value):
    return struct.pack("<HHIH", tag, 3, 1, value) + b"\0\0"


def _long_entry(tag, value):
    return struct.pack("<HHII", tag, 4, 1, value)


def _classic_rgb_tiff(photometric=2, metadata=None):
    entry_count = 10 + int(metadata is not None)
    metadata_offset = 8 + 2 + entry_count * 12 + 4
    pixel_offset = metadata_offset + (len(metadata) if metadata is not None else 0)
    pixels = bytes(range(1, 13))
    entries = [
        _long_entry(256, 2),
        _long_entry(257, 2),
        _short_entry(258, 8),
        _short_entry(259, 1),
        _short_entry(262, photometric),
        _long_entry(273, pixel_offset),
        _short_entry(277, 3),
        _long_entry(278, 2),
        _long_entry(279, len(pixels)),
        _short_entry(284, 1),
    ]
    if metadata is not None:
        entries.append(struct.pack("<HHII", 42112, 2, len(metadata), metadata_offset))
    return (
        b"II"
        + struct.pack("<HIH", 42, 8, entry_count)
        + b"".join(entries)
        + struct.pack("<I", 0)
        + (metadata or b"")
        + pixels
    )


def _host_read(reader, indexes=None, window=None, **options):
    """Allocate explicit NumPy output for tests of the portable host route."""
    image = reader.metadata.images[options.get("image", 0)]
    if "out_shape" in options:
        shape = options.pop("out_shape")
        _presentation._rasterio_out_shape(shape, band_count=image.bands if indexes is None else 1 if isinstance(indexes, int) else len(indexes), scalar_index=isinstance(indexes, int))
    else:
        height, width = (image.height, image.width) if window is None else _presentation._window(window, height=image.height, width=image.width).flatten()[-2:][::-1]
        scalar = isinstance(indexes, int)
        count = image.bands if indexes is None else 1 if scalar else len(indexes)
        shape = (height, width) if scalar else (count, height, width)
    options.setdefault("out", np.empty(shape, dtype=image.dtype.value))
    return reader.read(indexes=indexes, window=window, **options)


class TestIoFacade(unittest.TestCase):
    def test_boundless_jpeg2000_fill_validates_public_output_rank(self):
        path = _LIBRARY_ROOT / "tests/data/jpeg2000/raw_u8_c4_tiled.j2k"
        with cugeo.raster.open(path) as dataset:
            for indexes, shape in ((None, (5, 7)), (1, (1, 5, 7)),
                                   ([1], (5, 7)), ([1, 2, 3, 4], (3, 5, 7))):
                backing = np.full(shape, 197, dtype=np.uint8)
                descriptor = _DeviceOutput(shape, backing.dtype.str, None,
                                           pointer=backing.ctypes.data)
                with self.subTest(indexes=indexes, shape=shape):
                    with self.assertRaises(ValueError):
                        dataset.read(out=descriptor, indexes=indexes,
                                     window=_WindowValue(-2, -1, 7, 5), boundless=True, fill_value=17)
                    np.testing.assert_array_equal(backing, 197)

    def test_boundless_jpeg2000_fill_validates_public_scalar_type(self):
        path = _LIBRARY_ROOT / "tests/data/jpeg2000/raw_u8_c4_tiled.j2k"
        backing = np.full((5, 9, 4), 197, dtype=np.uint8)
        view = backing[:, 1:-1].transpose(2, 0, 1)
        descriptor = _DeviceOutput(view.shape, view.dtype.str, view.strides,
                                   pointer=view.ctypes.data)
        with cugeo.raster.open(path) as dataset:
            with self.assertRaises(TypeError):
                dataset.read(out=descriptor, window=_WindowValue(-2, -1, 7, 5),
                             boundless=True, fill_value="17")
            np.testing.assert_array_equal(backing, 197)

    def test_device_fill_keeps_bounded_refusals(self):
        jpeg = _LIBRARY_ROOT / "tests/data/jpeg2000/raw_u8_c4_tiled.j2k"
        tiff = _LIBRARY_ROOT / "tests/data/dataset_masks/all_valid.tif"
        for path in (jpeg, tiff):
            with cugeo.raster.open(path) as dataset:
                backing = np.full((5, 9, dataset.count), 197, dtype=np.uint8)
                view = backing[:, 1:-1].transpose(2, 0, 1)
                descriptor = _DeviceOutput(view.shape, view.dtype.str, view.strides,
                                           pointer=view.ctypes.data)
                options = [dict(window=_WindowValue(0, 0, 7, 5)),
                           dict(boundless=True)]
                if path == jpeg:
                    options = [{**request, "resampling": cugeo.raster.enums.Resampling.bilinear}
                               for request in options] + [
                                   {**request, "backend": "nvimagecodec"} for request in options]
                for request in options:
                    with self.subTest(path=path.name, request=request):
                        with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                            dataset.read(out=descriptor, fill_value=17, **request)
                        self.assertEqual(caught.exception.code, 2)
                        np.testing.assert_array_equal(backing, 197)

    def test_scalar_geometry_controls_and_exclusivity(self):
        from cugeo.raster.errors import WindowError
        with cugeo.raster.open(FIXTURE) as dataset:
            out = np.empty((3, 2, 3), dtype=np.uint16)
            window = cugeo.raster.windows.Window(10., 20., 3., 2.)
            self.assertIs(dataset.read(out=out, window=window), out)
            expected = _host_read(dataset, window=cugeo.raster.windows.Window(10, 20, 3, 2))
            np.testing.assert_array_equal(out, expected)
            pair = (slice(20, 22, 7), (10, 13))
            self.assertIs(dataset.read(window=pair, out=out), out)
            np.testing.assert_array_equal(out, expected)
            for call in (lambda: dataset.read(window=window, out=out, out_shape=out.shape),
                         lambda: dataset.read(window=window, out=_DeviceOutput(out.shape, "<u2", None), out_shape=out.shape)):
                with self.assertRaises(ValueError):
                    call()
            for value in (cugeo.raster.windows.Window(.25, 0, 2, 2), cugeo.raster.windows.Window(-1, 0, 2, 2)):
                self.assertIs(dataset.read(window=value, out=out), out)
            for value in (cugeo.raster.windows.Window(1001, 0, 1, 1),):
                with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                    dataset.read(window=value, out=out)
                self.assertEqual(caught.exception.code, 2)
            self.assertIs(dataset.read(out=out, window=window, boundless=True, fill_value=7), out)
            self.assertIs(dataset.read(out=out, window=window, fill_value=7), out)
            np.testing.assert_array_equal(out, expected)
            with self.assertRaises(TypeError):
                dataset.read(window=(10, 20, 3, 2), out=out)
            with self.assertRaises(WindowError):
                dataset.read(window=((0, 2), (0, 3, 4)), out=out)
            with self.assertRaises(TypeError):
                dataset.read(out=out, window=window, fill_value="7")
            with self.assertRaises(ValueError):
                dataset.read(out_shape=(3, 0, 2))
            with self.assertRaises(ValueError):
                dataset.read(out=np.empty((3, 0, 2), dtype=np.uint16))
            with self.assertRaises(ValueError):
                dataset.read(window=cugeo.raster.windows.Window(float("nan"), 0, 1, 1))

    def test_empty_supplied_outputs_preserve_buffer_and_capability_rules(self):
        # The window contract rejects explicit zero outputs and empty-to-nonempty sampling.
        with cugeo.raster.open(FIXTURE) as dataset, mock.patch.dict(sys.modules, {"cupy": None}):
            for window in (_WindowValue(0, 0, 0, 1), _WindowValue(dataset.width, 0, 1, 1)):
                for receipt in (False, True):
                    for dtype, writable in ((np.uint16, True), (np.uint16, False), (np.float32, True)):
                        out = np.full((3, 1, 1), 17, dtype=dtype)
                        out.flags.writeable = writable
                        before = out.copy()
                        with self.subTest(window=window, receipt=receipt, dtype=dtype, writable=writable):
                            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                                dataset.read(window=window, out=out, return_receipt=receipt)
                            self.assertEqual(caught.exception.code, 2)
                            np.testing.assert_array_equal(out, before)
                    for shape in ((3, 0, 1), (1, 1), (2, 1, 1)):
                        with self.subTest(shape=shape, receipt=receipt), self.assertRaises(ValueError):
                            dataset.read(window=window, out=np.empty(shape, np.uint16), return_receipt=receipt)

    def test_supplied_host_output_receipt_without_cupy(self):
        with cugeo.raster.open(FIXTURE) as dataset, mock.patch.dict(sys.modules, {"cupy": None}):
            out = np.empty((3, 2, 3), dtype=np.uint16)
            actual, receipt = dataset.read(window=_WindowValue(10, 20, 3, 2), out=out, return_receipt=True)
            self.assertIs(actual, out)
            self.assertEqual(receipt.output_residency, "host")
            self.assertEqual(receipt.caller_output_bytes, out.nbytes)
            self.assertEqual(receipt.host_to_device_bytes, 0)
            self.assertEqual(receipt.intermediate_device_capacity_bytes, 0)

    def test_dataset_window_metadata_helpers_preserve_requested_footprint(self):
        from cugeo.raster.windows import bounds, transform
        with cugeo.raster.open(FIXTURE) as dataset:
            window = cugeo.raster.windows.Window(-1.25, 2.5, 3, 4)
            self.assertEqual(dataset.window_transform(window), transform(window, dataset.transform))
            self.assertEqual(dataset.window_bounds(window), bounds(window, dataset.transform))

    def test_metadata_pairs_use_zero_dimensions(self):
        with cugeo.raster.open(FIXTURE) as dataset:
            for pair, evaluated in ((((1, None), (2, 5)), _WindowValue(2, 1, 3, 0)),
                                    (((-1, 2), (0, 2)), _WindowValue(0, -1, 2, 3))):
                with self.subTest(pair=pair):
                    self.assertEqual(dataset.window_transform(pair), dataset.window_transform(evaluated))
                    self.assertEqual(dataset.window_bounds(pair), dataset.window_bounds(evaluated))

    def test_invalid_allocated_window_precedes_route_method_admission(self):
        with cugeo.raster.open(FIXTURE) as dataset, mock.patch.dict(sys.modules, {"cupy": None}):
            with self.assertRaises(ValueError):
                dataset.read(1, window=_WindowValue(float("nan"), 0, 1, 1),
                             resampling=cugeo.raster.enums.Resampling.bilinear)

    def test_empty_tiff_method_refusal_precedes_allocation_and_descriptor(self):
        class DescriptorTrap:
            __cuda_array_interface__ = None

            @property
            def shape(self):
                raise AssertionError("unavailable method inspected the output")

        with cugeo.raster.open(FIXTURE) as dataset, mock.patch.dict(sys.modules, {"cupy": None}):
            for window in (_WindowValue(0, 0, 0, 3), _WindowValue(dataset.width, 0, 4, 3)):
                for out in (None, DescriptorTrap()):
                    for receipt in (False, True):
                        with self.subTest(window=window, supplied=out is not None, receipt=receipt):
                            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                                dataset.read(1, window=window, out=out,
                                             resampling=cugeo.raster.enums.Resampling.cubic,
                                             return_receipt=receipt)
                            self.assertEqual(caught.exception.code, 2)

    def test_empty_boundless_capability_refused_before_allocation(self):
        with cugeo.raster.open(FIXTURE) as dataset:
            for window, resampling in ((_WindowValue(0, 0, 0, 1), cugeo.raster.enums.Resampling.bilinear),
                                       (_WindowValue(.25, 0, 0, 1), cugeo.raster.enums.Resampling.nearest)):
                with self.subTest(window=window, resampling=resampling):
                    with mock.patch.dict(sys.modules, {"cupy": None}):
                        with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                            dataset.read(window=window, boundless=True, resampling=resampling)
                    self.assertEqual(caught.exception.code, 2)

    def setUp(self):
        patch = mock.patch("cugeo.raster.io._reader_cuda._current_read_stream", return_value=_Stream())
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch("cugeo.raster.io._chips._current_read_stream", return_value=_Stream())
        patch.start()
        self.addCleanup(patch.stop)

    def test_negative_fractional_nodata_preserves_valid_zero(self):
        # Merge tier: GDAL supplies source validity; the pixel contract preserves zero.
        from osgeo import gdal
        from python_tests.warp_nodata_oracle import expected

        gdal.UseExceptions()
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        for dtype in ("uint8", "uint16"):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as directory:
                source = np.array([[0, 100], [100, 100]], dtype=dtype)
                path = pathlib.Path(directory) / "nodata.tif"
                _write_reader_nodata_fixture(path, source, -0.1)
                reference = gdal.Open(str(path))
                validity = reference.GetRasterBand(1).GetMaskBand().ReadAsArray() != 0
                oracle, _, _ = expected(source[:, :, None], validity, None, "bilinear",
                    (0, 2 / 3, 0, 0, 0, 2 / 3), (3, 3), output_fill=0)
                with cugeo.raster.open(path) as dataset:
                    actual = _host_read(dataset, 1, out_shape=(3, 3), resampling=cugeo.raster.enums.Resampling.bilinear)
                    np.testing.assert_array_equal(actual, oracle[:, :, 0])
                    out = np.empty((3, 3), dtype=dtype)
                    self.assertIs(dataset.read(out=out, indexes=1, resampling=cugeo.raster.enums.Resampling.bilinear), out)
                    np.testing.assert_array_equal(out, oracle[:, :, 0])

    def test_host_resampling_normalizes_declared_nodata(self):
        # Merge tier: GDAL maps metadata into the stored-sample and fill domains.
        from osgeo import gdal

        gdal.UseExceptions()
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        for dtype, nodata, sample in (
            ("uint16", -9999, 0), ("uint16", 70000, 0),
            ("uint16", np.nan, 0), ("uint16", 0.5, 0), ("uint16", 1.5, 1),
            ("uint16", 65535.1, 65535), ("uint16", 65535.9, 65535),
            ("uint8", 255.1, 255), ("uint8", 255.9, 255),
            ("uint8", 0.5, 0), ("uint8", 254.9, 254),
            ("uint8", -0.1, 10), ("uint16", -0.1, 10),
            ("float32", -1.7976931348623157e308, 0),
            ("float32", -9999.9, -9999.9), ("float32", -3.4e38, -3.4e38),
            ("float32", -3.4028235e38, np.finfo(np.float32).min),
            ("float32", 3.4028235e38, np.finfo(np.float32).max),
            ("float32", -3.4028236e38, np.finfo(np.float32).min),
            ("float32", 3.4028236e38, np.finfo(np.float32).max),
        ):
            for uniform in (False, True):
                with self.subTest(dtype=dtype, nodata=nodata, uniform=uniform), tempfile.TemporaryDirectory() as directory:
                    source = np.full((2, 2), sample if uniform else 100, dtype=dtype)
                    source[0, 0] = sample
                    path = pathlib.Path(directory) / "nodata.tif"
                    _write_reader_nodata_fixture(path, source, nodata)
                    reference = gdal.Open(str(path))
                    expected = reference.GetRasterBand(1).ReadAsArray(
                        buf_xsize=3, buf_ysize=3, resample_alg=gdal.GRIORA_Bilinear,
                    )
                    with cugeo.raster.open(path) as dataset:
                        np.testing.assert_array_equal(_host_read(dataset, 1), source)
                        actual = _host_read(dataset, 1, out_shape=(3, 3), resampling=cugeo.raster.enums.Resampling.bilinear)
                        np.testing.assert_array_equal(actual, expected)
                        backing = np.full((3, 5), 19, dtype=dtype)
                        out = backing[:, :3]
                        self.assertIs(dataset.read(out=out, indexes=1, resampling=cugeo.raster.enums.Resampling.bilinear), out)
                        np.testing.assert_array_equal(out, expected)
                        np.testing.assert_array_equal(backing[:, 3:], 19)

    def test_host_resampling_uses_selected_image_nodata(self):
        # Merge tier: each IFD owns its declaration; an absent tag is not inherited.
        from osgeo import gdal

        gdal.UseExceptions()
        for declarations in ((0, 255), (0, None), (None, 255)):
            with self.subTest(nodata=declarations), tempfile.TemporaryDirectory() as directory:
                path = pathlib.Path(directory) / "pages.tif"
                controls = []
                for index, nodata in enumerate(declarations):
                    source = np.array([[nodata if nodata is not None else 0, 100],
                                       [100, 100]], dtype=np.uint8)
                    reference = gdal.GetDriverByName("MEM").Create("", 2, 2, 1, gdal.GDT_Byte)
                    reference.GetRasterBand(1).WriteArray(source)
                    if nodata is not None:
                        reference.GetRasterBand(1).SetNoDataValue(nodata)
                    encoded = gdal.GetDriverByName("GTiff").CreateCopy(str(path), reference,
                        options=["APPEND_SUBDATASET=YES"] if index else [])
                    encoded = None
                    controls.append(reference.GetRasterBand(1).ReadAsArray(
                        buf_xsize=3, buf_ysize=3, resample_alg=gdal.GRIORA_Bilinear,
                    ))
                with cugeo.raster.open(path) as dataset:
                    for index, expected in enumerate(controls):
                        self.assertEqual(dataset.metadata.images[index].band_info[0].nodata, declarations[index])
                        actual = _host_read(dataset, 1, image=index, out_shape=(3, 3), resampling=cugeo.raster.enums.Resampling.bilinear)
                        np.testing.assert_array_equal(actual, expected)
                        out = np.empty((3, 3), np.uint8)
                        self.assertIs(dataset.read(out=out, indexes=1, image=index, resampling=cugeo.raster.enums.Resampling.bilinear), out)
                        np.testing.assert_array_equal(out, expected)

    def test_host_resampling_preserves_dataset_nodata(self):
        # Merge tier: GDAL controls finite scalar pixels; the independent model
        # supplies the pixel contract's NaN contributor normalization.
        from osgeo import gdal

        from python_tests.warp_nodata_oracle import expected as sample_expected

        gdal.UseExceptions()
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        for dtype, nodata in (("uint16", 0), ("uint16", 65535),
                              ("float32", np.nan), ("uint16", None)):
            for all_invalid in (False, True):
                with self.subTest(dtype=dtype, nodata=nodata, all_invalid=all_invalid), tempfile.TemporaryDirectory() as directory:
                    source = np.full((2, 2), 100, dtype=dtype)
                    source[0, 0] = nodata if nodata is not None else 0
                    if all_invalid:
                        source[:] = source[0, 0]
                    path = pathlib.Path(directory) / "nodata.tif"
                    profile = cugeo.raster.RasterWriteProfile(
                        driver="GTiff", width=2, height=2, count=1,
                        dtype=dtype, nodata=nodata, colorinterp=("gray",),
                    )
                    with cugeo.raster.open(path, "w", profile=profile) as writer:
                        writer.write(source, indexes=1)
                    reference = gdal.Open(str(path))
                    expected = reference.GetRasterBand(1).ReadAsArray(
                        buf_xsize=3, buf_ysize=3, resample_alg=gdal.GRIORA_Bilinear,
                    )
                    if nodata is not None and np.isnan(nodata):
                        expected = sample_expected(
                            source[:, :, None], np.ones((2, 2), bool), nodata,
                            "bilinear", (0, 2 / 3, 0, 0, 0, 2 / 3), (3, 3),
                            output_fill=nodata,
                        )[0][:, :, 0]
                    with cugeo.raster.open(path) as dataset:
                        np.testing.assert_array_equal(_host_read(dataset, 1), source)
                        actual = _host_read(dataset, 1, out_shape=(3, 3), resampling=cugeo.raster.enums.Resampling.bilinear)
                        np.testing.assert_array_equal(actual, expected)
                        backing = np.full((3, 5), 19, dtype=dtype)
                        out = backing[:, :3]
                        self.assertIs(dataset.read(out=out, indexes=1, resampling=cugeo.raster.enums.Resampling.bilinear), out)
                        np.testing.assert_array_equal(out, expected)
                        np.testing.assert_array_equal(backing[:, 3:], 19)

    def test_host_resampling_nodata_precedes_band_presentation(self):
        # Merge tier: pixel-contract.md rejects nodata in any source band.
        from python_tests.warp_nodata_oracle import expected

        for dtype, nodata in (("uint16", 0), ("uint16", 65535),
                              ("float32", np.nan), ("uint16", None)):
            source = np.array([[[0, 10, 20], [30, 40, 50]],
                               [[60, 70, 80], [90, 100, 110]]], dtype=dtype)
            if nodata is not None:
                source[0, 0, 0] = nodata
                source[1, 0, 2] = nodata
            oracle, _, _ = expected(
                source, np.ones((2, 2), bool), nodata, "bilinear",
                (0, 2 / 3, 0, 0, 0, 2 / 3), (3, 3),
                output_fill=nodata if nodata is not None else 0,
            )
            with tempfile.TemporaryDirectory() as directory:
                path = pathlib.Path(directory) / "rgb.tif"
                with cugeo.raster.open(path, "w", profile=cugeo.raster.RasterWriteProfile(
                    driver="GTiff", width=2, height=2, count=3, dtype=dtype,
                    nodata=nodata, colorinterp=("red", "green", "blue"),
                )) as writer:
                    writer.write(source.transpose(2, 0, 1))
                with cugeo.raster.open(path) as dataset:
                    for indexes in ((1, 2, 3), (3, 1, 3), (2,), 2):
                        selected = (indexes,) if isinstance(indexes, int) else indexes
                        for layout in ("bip", "bsq"):
                            with self.subTest(dtype=dtype, nodata=nodata, indexes=indexes, layout=layout):
                                wanted = oracle[:, :, [index - 1 for index in selected]]
                                raw = source[:, :, [index - 1 for index in selected]]
                                if isinstance(indexes, int):
                                    wanted, raw = wanted[:, :, 0], raw[:, :, 0]
                                else:
                                    wanted, raw = wanted.transpose(2, 0, 1), raw.transpose(2, 0, 1)
                                np.testing.assert_array_equal(_host_read(dataset, indexes), raw)
                                shape = (3, 3) if isinstance(indexes, int) else (len(selected), 3, 3)
                                actual = _host_read(dataset, indexes,  out_shape=shape, resampling=cugeo.raster.enums.Resampling.bilinear)
                                np.testing.assert_array_equal(actual, wanted)
                                backing = np.full((*wanted.shape[:-1], wanted.shape[-1] + 2), 19, dtype=dtype)
                                out = backing[..., :-2]
                                self.assertIs(dataset.read(out=out, indexes=indexes, resampling=cugeo.raster.enums.Resampling.bilinear), out)
                                np.testing.assert_array_equal(out, wanted)
                                np.testing.assert_array_equal(backing[..., -2:], 19)

    def test_shared_batch_presentation_follows_requested_channel_shape_contract(self):
        windows = (cugeo.raster.windows.Window(0, 0, 3, 3),) * 2
        for strides, packing in (((54, 2, 18, 6), "bip"), ((54, 18, 6, 2), "bsq")):
            out = _DeviceOutput((2, 3, 3, 3), "<u2", strides)
            self.assertEqual(_presentation._batch_output_presentation(out, indexes=(1,2,3), windows=windows), (packing, (2,3,3,3)))
        for shape in ((2,0,3,3), (2,3,3), (1,3,3,3)):
            with self.assertRaises(ValueError):
                _presentation._batch_output_presentation(_DeviceOutput(shape, "<u2", None), indexes=(1,2,3), windows=windows)

    def test_requested_output_bytes_classifies_invalid_and_overflow(self):
        # Merge tier: invalid dimensions/sample sizes differ from resource exhaustion.
        requested_bytes = _presentation._requested_output_bytes
        self.assertEqual(requested_bytes((2, 3, 3, 3), 2), 108)
        self.assertEqual(requested_bytes((sys.maxsize,), 1), sys.maxsize)
        with self.assertRaises(_core.CugeoRasterError) as caught:
            requested_bytes((sys.maxsize, 2), 2)
        self.assertIsInstance(caught.exception, cugeo.raster.errors.ResourceLimitError)
        self.assertEqual(caught.exception.code, 8)
        for shape, itemsize in (((0, 3), 2), ((-1, 3), 2), ((2, 3), 0), ((2, 3), -1)):
            with self.subTest(shape=shape, itemsize=itemsize), self.assertRaises(ValueError):
                requested_bytes(shape, itemsize)

    def test_ordinary_batch_shape_preflight_keeps_output_untouched(self):
        # Merge tier: real metadata and CAI descriptors exercise preflight only.
        try:
            from osgeo import gdal
        except ImportError:
            self.skipTest("GDAL Python bindings are unavailable for the external oracle")

        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "c1.tif"
            source = gdal.GetDriverByName("GTiff").Create(
                str(path), 3, 3, 1, gdal.GDT_UInt16, options=["TILED=YES", "COMPRESS=DEFLATE"],
            )
            source = None
            for filename in (path, JP2_FIXTURE, str(_LIBRARY_ROOT / "tests/data/jpeg2000/geojp2_u16_c3.jp2")):
                with self.subTest(source=str(filename)), cugeo.raster.open(filename) as reader:
                    backing = np.full((2, reader.count, 3, 3), 65535, dtype=np.uint16)
                    output = _DeviceOutput(
                        backing.shape, backing.dtype.str, backing.strides, pointer=backing.ctypes.data,
                    )
                    for method in (reader.read_many, reader.submit_many):
                        with self.assertRaises(ValueError):
                            method((cugeo.raster.windows.Window(0, 0, 3, 3),), out=output)
                        np.testing.assert_array_equal(backing, 65535)
                    if reader.count > 1:
                        valid = _DeviceOutput((1, 3, 3, 3), "<u2", None)
                        shape = _presentation._batch_output_presentation(valid, indexes=(1, 2, 3), windows=(cugeo.raster.windows.Window(0,0,3,3),))[1]
                        self.assertEqual(shape, (1,3,3,3))
                    else:
                        # docs/python-api.md: identical C1 ties and unique BIP
                        # presentation pass before the CUDA execution boundary.
                        class ExecutionBoundaryReached(Exception):
                            pass

                        for size in (1, 3):
                            windows = (cugeo.raster.windows.Window(0, 0, size, size),) * 2
                            dtype = np.dtype(reader.metadata.images[0].dtype.value)
                            backing = np.full((2, 1, size, size), np.iinfo(dtype).max, dtype=dtype)
                            output = _DeviceOutput(
                                backing.shape, dtype.str, backing.strides, pointer=backing.ctypes.data,
                            )
                            for indexes in (None, 1, (1,)):
                                for method in (reader.read_many, reader.submit_many):
                                    with self.subTest(size=size, indexes=indexes, method=method.__name__):
                                        boundary = ExecutionBoundaryReached()
                                        with mock.patch(
                                            "cugeo.raster.cuda.Jpeg2000Pool.lookup_default", side_effect=boundary,
                                        ), mock.patch(
                                            "cugeo.raster.io.jpeg2000._current_cuda_context", side_effect=boundary,
                                        ), self.assertRaises(ExecutionBoundaryReached) as caught:
                                            method(windows, indexes=indexes, out=output, stream=_Stream())
                                        self.assertIs(caught.exception, boundary)
                                        np.testing.assert_array_equal(backing, np.iinfo(dtype).max)

    def test_host_presentation_and_receipt_match_gdal_selected_samples(self):
        # Merge tier: docs/python-api.md scalar/sequence ranks and raw source association.
        try:
            from osgeo import gdal
        except ImportError:
            self.skipTest("GDAL Python bindings are unavailable for the external oracle")

        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "rgb.tif"
            path.write_bytes(_classic_rgb_tiff())
            expected = gdal.Open(str(path)).ReadAsArray()
            with cugeo.raster.open(path) as reader:
                metadata = reader.metadata.images[0]
                for indexes in (2, (2,), (3, 1, 3, 2)):
                    selected = (indexes,) if isinstance(indexes, int) else indexes
                    samples = expected[indexes - 1] if isinstance(indexes, int) else expected[np.array(indexes) - 1]
                    for layout in ("bsq", "bip"):
                        oracle = samples
                        with self.subTest(indexes=indexes, layout=layout):
                            result, receipt = _host_read(reader, indexes,  return_receipt=True)
                            np.testing.assert_array_equal(result, oracle)
                            backing = np.full((*oracle.shape[:-1], oracle.shape[-1] * 2), 255, dtype=np.uint8)
                            out = backing[..., ::2]
                            result, receipt = reader.read(out=out, indexes=indexes, return_receipt=True)
                            self.assertIs(result, out)
                            np.testing.assert_array_equal(out, oracle)
                            np.testing.assert_array_equal(backing[..., 1::2], 255)
                            self.assertEqual(receipt.source_bands, selected)
                            self.assertEqual(receipt.output_shape, oracle.shape)
                            self.assertEqual(receipt.output_bytes, oracle.nbytes)
                            self.assertEqual(reader.metadata.images[0], metadata)
                result = _host_read(reader, 2)
                self.assertEqual(result.shape, (2, 2))

    def test_selected_device_guards_and_iterator_keyword_errors_remain_binding_owned(self):
        for path, failure in (
            (FIXTURE, _core.UnsupportedError),
            (_LIBRARY_ROOT / "tests/data/jpeg2000/geojp2_u16_c3.jp2", ValueError),
        ):
            with cugeo.raster.open(path) as reader:
                for selected in ((1,), (3, 1, 3)):
                    for method in (reader.read_many, reader.submit_many):
                        with self.subTest(path=path, method=method.__name__, indexes=selected):
                            with self.assertRaises(failure):
                                method((cugeo.raster.windows.Window(0, 0, 3, 3),),
                                       indexes=selected, out=_DeviceOutput((1, 4, 3, 3), "<u2", None))
                    if failure is _core.UnsupportedError:
                        with self.assertRaises(_core.UnsupportedError):
                            next(reader.iter_chips(3, indexes=selected))
                    else:
                        with self.assertRaisesRegex(ValueError, "batch_size"):
                            next(reader.iter_chips(3, indexes=selected, batch_size=0))
        with cugeo.raster.open(JP2_FIXTURE) as reader:
            for indexes, kind in (((), ValueError), ((0,), IndexError), ({1}, TypeError)):
                with self.subTest(indexes=indexes), self.assertRaises(kind):
                    next(reader.iter_chips(1, indexes=indexes))
            with self.assertRaises(_core.UnsupportedError) as caught:
                next(reader.iter_chips(1, stream=0))
            self.assertIn(caught.exception.code, (None, 2))

    def test_typed_metadata_and_window_vocabulary(self):
        window = cugeo.raster.windows.Window(10, 20, 4, 3)
        self.assertEqual((window.col_off, window.row_off), (10, 20))
        self.assertEqual(window.flatten(), (10, 20, 4, 3))
        with cugeo.raster.open(FIXTURE) as dataset:
            image = dataset.metadata.images[0]
            self.assertIsInstance(dataset.metadata, cugeo.raster.io.DatasetInfo)
            self.assertEqual(dataset.metadata.container, "classic-tiff")
            self.assertEqual(dataset.metadata.byte_order, "little")
            self.assertEqual(image.shape, (3, 1001, 1001))
            self.assertEqual(image.dtype, cugeo.raster.DType.UINT16)
            self.assertIs(image.storage_layout, cugeo.raster.Layout.BIP)
            self.assertEqual(image.indexes, (1, 2, 3))
            self.assertEqual(len(image.band_info), 3)
            self.assertEqual(image.band_info[0].tiff_sample_format, 1)
            self.assertEqual(image.band_info[0].tiff_extra_sample, 0)
            self.assertIs(
                image.band_info[0].scale_status, cugeo.raster.io.MetadataStatus.ABSENT
            )
            self.assertEqual(
                image.band_info[0].scale_metadata,
                cugeo.raster.io.MetadataValue(cugeo.raster.io.MetadataStatus.ABSENT),
            )
            self.assertTrue(image.host_read_supported)
            self.assertEqual(dataset.dtypes, ("uint16",) * 3)
            self.assertTrue(all(type(dtype) is str for dtype in dataset.dtypes))
            self.assertEqual(dataset.crs.to_epsg(), 32631)
            self.assertEqual(
                dataset.transform.to_gdal(),
                (590520.0, 10.0, 0.0, 5790630.0, 0.0, -10.0),
            )

    def test_metadata_status_and_all_known_photometrics_are_preserved(self):
        present = (
            b'<GDALMetadata><Item name="SCALE" sample="0" role="scale">0.5</Item>'
            b'<Item name="OFFSET" sample="1" role="offset">-2</Item>'
            b"</GDALMetadata>\0"
        )
        unsupported = (
            b'<GDALMetadata><Item name="SCALE" role="scale">2</Item></GDALMetadata>\0'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "metadata.tif"
            path.write_bytes(_classic_rgb_tiff(metadata=present))
            with cugeo.raster.open(path) as dataset:
                bands = dataset.metadata.images[0].band_info
                self.assertEqual(bands[0].scale, 0.5)
                self.assertEqual(
                    bands[0].scale_metadata,
                    cugeo.raster.io.MetadataValue(cugeo.raster.io.MetadataStatus.PRESENT, 0.5),
                )
                self.assertEqual(bands[1].offset, -2.0)
                self.assertIs(bands[2].scale_status, cugeo.raster.io.MetadataStatus.ABSENT)

            path.write_bytes(_classic_rgb_tiff(metadata=unsupported))
            with cugeo.raster.open(path) as dataset:
                for band in dataset.metadata.images[0].band_info:
                    self.assertIsNone(band.scale)
                    self.assertIs(
                        band.scale_status, cugeo.raster.io.MetadataStatus.UNSUPPORTED
                    )
                    self.assertEqual(
                        band.scale_metadata,
                        cugeo.raster.io.MetadataValue(
                            cugeo.raster.io.MetadataStatus.UNSUPPORTED
                        ),
                    )
                    self.assertIs(band.offset_status, cugeo.raster.io.MetadataStatus.ABSENT)

            photometrics = {
                8: "cielab",
                9: "icclab",
                10: "itulab",
                32803: "cfa",
                32844: "logl",
                32845: "logluv",
                7: "other",
            }
            for raw_value, expected in photometrics.items():
                path.write_bytes(_classic_rgb_tiff(photometric=raw_value))
                with cugeo.raster.open(path) as dataset:
                    image = dataset.metadata.images[0]
                    self.assertEqual(image.photometric, expected)
                    self.assertEqual(image.tiff_photometric, raw_value)
            semantic_names = (
                "unknown",
                "white-is-zero",
                "black-is-zero",
                "rgb",
                "palette",
                "mask",
                "separated",
                "ycbcr",
                "cielab",
                "icclab",
                "itulab",
                "cfa",
                "logl",
                "logluv",
            )
            self.assertEqual(
                tuple(_abi._photometric(value) for value in range(14)),
                semantic_names,
            )
            self.assertEqual(_abi._photometric(254), "other")

    def test_host_chw_output_matches_gdal_oracle(self):
        from osgeo import gdal
        window = cugeo.raster.windows.Window(10, 20, 4, 3)
        expected = gdal.Open(FIXTURE).ReadAsArray(*window.flatten())
        with cugeo.raster.open(FIXTURE) as dataset:
            output = _host_read(dataset, window=window)
        self.assertEqual(output.shape, (3,3,4))
        np.testing.assert_array_equal(output, expected)

    def test_out_is_reused_and_never_silently_transposed(self):
        window = cugeo.raster.windows.Window(10, 20, 4, 2)
        bip = np.full((2, 4, 3), 65535, dtype=np.uint16).transpose(2, 0, 1)
        with cugeo.raster.open(FIXTURE) as dataset:
            actual = dataset.read(window=window, out=bip)
            self.assertIs(actual, bip)
            oracle = _host_read(dataset, window=window)
            np.testing.assert_array_equal(bip, oracle)
            bsq = np.full((3, 2, 4), 65535, dtype=np.uint16)
            self.assertIs(dataset.read(out=bsq, window=window), bsq)
            np.testing.assert_array_equal(bsq, oracle)

            wrong = np.full((2, 4, 3), 65535, dtype=np.uint16)
            with self.assertRaises(ValueError):
                dataset.read(window=window, out=wrong)
            np.testing.assert_array_equal(wrong, 65535)

    def test_64_request_facade_is_one_native_call_and_reuses_outputs(self):
        windows = tuple(
            cugeo.raster.windows.Window((i % 8) * 8, (i // 8) * 8, 4, 3) for i in range(64)
        )
        outputs = tuple(np.empty((3, 3, 4), dtype=np.uint16) for _ in windows)
        with cugeo.raster.open(FIXTURE) as dataset:
            native = _core._lib().cugeo_raster_dataset_read_many_v1
            calls = 0

            def counted(*args):
                nonlocal calls
                calls += 1
                return native(*args)

            with mock.patch.object(
                _core._lib(), "cugeo_raster_dataset_read_many_v1", side_effect=counted
            ):
                batch = dataset.read_many(windows, out=outputs)
        self.assertEqual(calls, 1)
        self.assertEqual(batch.outputs, outputs)
        self.assertTrue(
            all(actual is expected for actual, expected in zip(batch.outputs, outputs))
        )
        self.assertEqual(batch.receipt.request_count, 64)

    def test_facade_plans_preserve_caller_outputs(self):
        windows = (cugeo.raster.windows.Window(10, 20, 4, 2),)
        original = np.empty((3,2,4), dtype=np.uint16)
        replacement = np.empty_like(original)
        with cugeo.raster.open(FIXTURE) as dataset:
            with dataset.plan_reads(windows, out=(original,)) as plan:
                batch = dataset.read_many(plan, out=(replacement,))
                self.assertIs(batch.outputs[0], replacement)
                np.testing.assert_array_equal(replacement, _host_read(dataset, window=windows[0]))
            with dataset.plan_reads(windows) as plan:
                with self.assertRaises(cugeo.raster.UnsupportedError):
                    dataset.read_many(plan)

    def test_indexes_window_and_open_validation_are_exact(self):
        with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
            cugeo.raster.open(FIXTURE, "r+")
        self.assertEqual(caught.exception.code, 2)
        with cugeo.raster.open(FIXTURE) as dataset:
            _host_read(dataset, indexes=(1, 2, 3), window=_WindowValue(10, 20, 2, 2))
            band = _host_read(dataset, indexes=1, window=_WindowValue(10, 20, 2, 2))
            self.assertEqual(band.shape, (2, 2))
            with self.assertRaises(IndexError):
                _host_read(dataset, indexes=(1, 2, 4), window=_WindowValue(10, 20, 2, 2))
            with self.assertRaises(TypeError):
                _host_read(dataset, indexes="1", window=_WindowValue(10, 20, 2, 2))
            with self.assertRaises(TypeError):
                _host_read(dataset, indexes={1, 2, 3}, window=_WindowValue(10, 20, 2, 2))
            with self.assertRaises(TypeError):
                _host_read(dataset, indexes={1: None, 2: None, 3: None}, window=_WindowValue(10, 20, 2, 2))
            clipped = dataset.read(window=_WindowValue(-1, 0, 2, 2), out=np.empty((3,2,1), np.uint16))
            np.testing.assert_array_equal(clipped, _host_read(dataset, window=_WindowValue(0, 0, 1, 2)))
            with self.assertRaises(TypeError):
                _host_read(dataset, window={0, 1, 2, 3})
            with self.assertRaises(TypeError):
                _host_read(dataset, window={"x": 0, "y": 0, "width": 2, "height": 2})
            with self.assertRaises(TypeError):
                _host_read(dataset, window=(value for value in (0, 0, 2, 2)))
            for image in (-1, len(dataset.metadata.images)):
                with self.subTest(image=image), self.assertRaises(ValueError):
                    dataset.read(image=image)

    def test_band_order_out_shape_resampling_and_receipt_are_explicit(self):
        window = cugeo.raster.windows.Window(10, 20, 6, 4)
        with cugeo.raster.open(FIXTURE) as dataset:
            native = _host_read(dataset, window=window)
            selected, selection_receipt = _host_read(dataset,
                indexes=(3, 1),
                window=window,

                return_receipt=True,
            )
            np.testing.assert_array_equal(selected[0], native[2])
            np.testing.assert_array_equal(selected[1], native[0])
            self.assertEqual(selection_receipt.source_bands, (3, 1))
            self.assertEqual(selection_receipt.output_residency, "host")
            self.assertFalse(selection_receipt.fallback)
            self.assertEqual(selection_receipt.hidden_copy_bytes, 0)
            self.assertGreater(selection_receipt.transient_host_bytes, 0)

            resized, resize_receipt = _host_read(dataset,
                window=window,
                out_shape=(3, 2, 3),
                resampling=cugeo.raster.enums.Resampling.nearest,
                return_receipt=True,
            )
            oracle = cugeo.raster.warp_affine(
                native,
                cugeo.raster.Affine(2.0, 0.0, 0.0, 0.0, 2.0, 0.0),
                destination_shape=(3, 2, 3),
            )
            np.testing.assert_array_equal(resized, oracle)
            self.assertEqual(resize_receipt.resampling, "nearest")
            self.assertEqual(resize_receipt.wait_count, 0)
            self.assertTrue(resize_receipt.synchronized)
            self.assertEqual(resize_receipt.host_to_device_bytes, 0)
            self.assertIn("upper-bound", resize_receipt.memory_accounting)

            out = np.empty((3, 2, 3), dtype=np.uint16)
            actual, bilinear_receipt = dataset.read(
                window=window,
                out=out,

                resampling=cugeo.raster.enums.Resampling.bilinear,
                return_receipt=True,
            )
            self.assertIs(actual, out)
            bilinear_oracle = cugeo.raster.warp_affine(
                native,
                cugeo.raster.Affine(2.0, 0.0, 0.0, 0.0, 2.0, 0.0),
                destination_shape=(3, 2, 3),
                resampling=cugeo.raster.enums.Resampling.bilinear,
            )
            np.testing.assert_array_equal(out, bilinear_oracle)
            self.assertEqual(bilinear_receipt.route, "native-tiff-host-sampled")
            self.assertEqual(bilinear_receipt.hidden_copy_bytes, 0)

            duplicate, duplicate_receipt = _host_read(dataset,
                indexes=(3, 1, 3),
                window=window,

                return_receipt=True,
            )
            np.testing.assert_array_equal(duplicate[0], native[2])
            np.testing.assert_array_equal(duplicate[1], native[0])
            np.testing.assert_array_equal(duplicate[2], native[2])
            self.assertEqual(duplicate_receipt.hidden_copy_bytes, 0)

            singleton = _host_read(dataset, indexes=(2,), window=window)
            scalar = _host_read(dataset, indexes=2, window=window)
            self.assertEqual(singleton.shape, (1, 4, 6))
            self.assertEqual(scalar.shape, (4, 6))
            np.testing.assert_array_equal(singleton[0], scalar)

            with self.assertRaisesRegex(ValueError, "out_shape must be"):
                _host_read(dataset, window=window, out_shape=(2, 2, 3))
            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                dataset.read(window=window, resampling=cugeo.raster.enums.Resampling.cubic)
            self.assertEqual(caught.exception.code, 2)
            converted = np.empty((3, 4, 6), dtype=np.float32)
            self.assertIs(dataset.read(window=window, out=converted), converted)
            np.testing.assert_array_equal(converted, native)

    def test_resampling_is_checked_against_external_gdal_oracle(self):
        try:
            from osgeo import gdal, gdalconst
        except ImportError:
            self.skipTest(
                "GDAL Python bindings are unavailable for the external oracle"
            )
        gdal.UseExceptions()
        oracle_source = gdal.Open(FIXTURE, gdalconst.GA_ReadOnly)
        self.assertIsNotNone(oracle_source)
        nearest = oracle_source.ReadAsArray(
            10,
            20,
            6,
            4,
            buf_xsize=3,
            buf_ysize=2,
            resample_alg=gdalconst.GRIORA_NearestNeighbour,
        )
        bilinear = oracle_source.ReadAsArray(
            10,
            20,
            6,
            4,
            buf_xsize=3,
            buf_ysize=2,
            resample_alg=gdalconst.GRIORA_Bilinear,
        )
        with cugeo.raster.open(FIXTURE) as dataset:
            actual_nearest = _host_read(dataset,
                window=_WindowValue(10, 20, 6, 4),
                out_shape=(3, 2, 3),
                resampling=cugeo.raster.enums.Resampling.nearest,
            )
            actual_bilinear = _host_read(dataset,
                window=_WindowValue(10, 20, 6, 4),
                out_shape=(3, 2, 3),
                resampling=cugeo.raster.enums.Resampling.bilinear,
            )
        np.testing.assert_array_equal(actual_nearest, nearest)
        # GDAL widens its bilinear kernel while decimating. cugeo-raster keeps the
        # documented point-sampling affine kernel; freeze the observed bounded
        # distinction instead of treating the two implementations as identical.
        np.testing.assert_allclose(actual_bilinear, bilinear, rtol=0, atol=8)

    def test_host_outputs_retain_alignment_and_general_stride_checks(self):
        with cugeo.raster.open(FIXTURE) as dataset:
            # Keep the write-detection sentinel representable. NumPy 2.5
            # rejects the legacy out-of-range 65535-to-uint8 construction.
            backing = np.full(32, np.iinfo(np.uint8).max, dtype=np.uint8)
            before = backing.copy()
            odd_stride = np.ndarray(
                (2, 2), dtype=np.uint16, buffer=backing, strides=(5, 2)
            )
            with self.assertRaisesRegex(ValueError, "sample-aligned"):
                dataset.read(
                    indexes=1,
                    window=_WindowValue(0, 0, 2, 2),
                    out=odd_stride,
                )
            np.testing.assert_array_equal(backing, before)

            unusual_storage = np.full(20, 255, dtype=np.uint8)
            unusual = np.ndarray(
                (2, 2, 2),
                dtype=np.uint16,
                buffer=unusual_storage,
                strides=(4, 6, 8),
            )
            native = _host_read(dataset, window=_WindowValue(0, 0, 2, 2))
            self.assertIs(
                dataset.read(
                    indexes=(1, 2),
                    window=_WindowValue(0, 0, 2, 2),
                    out=unusual,

                ),
                unusual,
            )
            np.testing.assert_array_equal(unusual, native[:2])

    def test_cancelled_ordinary_read_raises_and_preserves_caller_output(self):
        output = np.full((2, 2), 65535, dtype=np.uint16)
        with cugeo.raster.open(FIXTURE) as dataset:
            with cugeo.raster.io.ReadCancellation() as cancellation:
                cancellation.cancel()
                with self.assertRaises(cugeo.raster.io.ReadBatchError) as caught:
                    dataset.read(
                        indexes=1,
                        window=_WindowValue(0, 0, 2, 2),
                        out=output,
                        cancellation=cancellation,
                    )
        self.assertIs(
            caught.exception.receipt.completion,
            cugeo.raster.io.ReadBatchCompletion.CANCELLED,
        )
        np.testing.assert_array_equal(output, 65535)

    def test_cuda_interface_route_validates_without_a_gpu_and_waits_before_return(self):
        output = _DeviceOutput((3, 2, 4), "<u2", (2, 32, 6))
        with cugeo.raster.open(FIXTURE) as dataset:
            with self.assertRaisesRegex(ValueError, "scalar band index"):
                dataset.read(1, window=_WindowValue(0, 0, 4, 2), out=output, stream=_Stream())
            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                dataset.read(
                    window=_WindowValue(0, 0, 8, 4),
                    out=output,
                    stream=_Stream(),
                    resampling=cugeo.raster.enums.Resampling.cubic,
                )
            self.assertEqual(caught.exception.code, 2)
            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                dataset.read(
                    window=_WindowValue(0, 0, 4, 2),
                    out=output,
                    stream=_Stream(),
                    resampling=cugeo.raster.enums.Resampling.cubic,
                )
            self.assertEqual(caught.exception.code, 2)
            with self.assertRaises(cugeo.raster.UnsupportedError):
                dataset.read(window=_WindowValue(0, 0, 4, 2), out=output)
            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                dataset.read(
                    window=_WindowValue(0, 0, 4, 2),
                    out=_DeviceOutput((3, 2, 4), "|u1", (1, 12, 3)),
                    stream=_Stream(),
                )
            self.assertEqual(caught.exception.code, 2)
            with self.assertRaisesRegex(ValueError, "read-only"):
                dataset.read(
                    window=_WindowValue(0, 0, 4, 2),
                    out=_DeviceOutput((3, 2, 4), "<u2", (2, 24, 6), read_only=True),
                    stream=_Stream(),
                )
            with self.assertRaisesRegex(ValueError, "pointer is null"):
                dataset.read(
                    window=_WindowValue(0, 0, 4, 2),
                    out=_DeviceOutput((3, 2, 4), "<u2", (2, 24, 6), pointer=0),
                    stream=_Stream(),
                )
            with self.assertRaises((ValueError, cugeo.raster.UnsupportedError)):
                dataset.read(
                    window=_WindowValue(0, 0, 4, 2),
                    out=_DeviceOutput((3, 2, 4), "<u2", (2, 24, 6), pointer=0x1001),
                    stream=_Stream(),
                )
            with self.assertRaisesRegex(ValueError, "dimensions must be positive"):
                dataset.read(
                    window=_WindowValue(0, 0, 4, 2),
                    out=_DeviceOutput((3, 0, 4), "<u2", (2, 24, 6)),
                    stream=_Stream(),
                )
            for strides in ((2, 24, 8), (2, 23, 6), (2, 20, 6)):
                with self.subTest(strides=strides):
                    with self.assertRaises((ValueError, cugeo.raster.UnsupportedError)):
                        dataset.read(
                            window=_WindowValue(0, 0, 4, 2),
                            out=_DeviceOutput((3, 2, 4), "<u2", strides),
                            stream=_Stream(),
                        )
            # Bilinear requires matching declared streams; nearest composition joins them.
            with self.assertRaisesRegex(ValueError, "another or default stream"):
                dataset.read(
                    window=_WindowValue(0, 0, 4, 2),
                    out=_DeviceOutput((3, 2, 4), "<u2", (2, 24, 6), stream=999),
                    stream=_Stream(),
                    resampling=cugeo.raster.enums.Resampling.bilinear,
                )

            from cugeo.raster.io._reader_cuda import _DeviceRoute

            execution = _SynchronousExecution()
            info = dataset.metadata.images[0]
            route = _DeviceRoute(
                route="native-tiff+cuda-masks",
                codec="nvtiff",
                default_parser="cugeo-raster-native-tiff",
                expected_backend=None,
                direct_jpeg2000=False,
                discard_levels=0,
                source_resolution_shape=(info.height, info.width),
                resampling_executed=True,
                execution=execution,
            )
            with mock.patch(
                "cugeo.raster.io._tiff_pixels_cuda.read_composed",
                return_value=(route, 2),
            ):
                actual, receipt = dataset.read(
                    window=_WindowValue(0, 0, 4, 2),
                    out=output,
                    stream=_Stream(),
                    return_receipt=True,
                )
            self.assertIs(actual, output)
            self.assertTrue(execution.waited)
            self.assertTrue(execution.closed)
            self.assertEqual(receipt.route, "native-tiff+cuda-masks")
            self.assertEqual(receipt.output_residency, "cuda-device")
            self.assertIsNone(receipt.host_to_device_bytes)
            self.assertIsNone(receipt.device_scratch_capacity_bytes)
            self.assertFalse(receipt.fallback)

            failed = _SynchronousExecution(
                failure=cugeo.raster.CugeoRasterError("decode failed")
            )
            with mock.patch(
                "cugeo.raster.io._tiff_pixels_cuda.read_composed",
                return_value=(dataclasses.replace(route, execution=failed), 2),
            ):
                with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "decode failed"):
                    dataset.read(
                        window=_WindowValue(0, 0, 4, 2),
                        out=output,
                        stream=_Stream(),
                        return_receipt=True,
                    )
            self.assertTrue(failed.waited)
            self.assertTrue(failed.closed)

    def test_open_recognizes_jpeg2000_without_claiming_a_missing_backend(self):
        dataset = cugeo.raster.open(JP2_FIXTURE)
        with dataset:
            self.assertEqual(dataset.metadata.container, "jp2")
            self.assertEqual(dataset.metadata.images[0].shape, (1, 24, 32))
            self.assertIsNone(dataset.metadata.images[0].ifd_offset)
            self.assertIsNone(dataset.metadata.images[0].tiff_compression)
            self.assertIsNone(dataset.metadata.images[0].tiled)
            self.assertIsNone(dataset.metadata.images[0].band_info[0].tiff_sample_format)
            self.assertIsNone(dataset.metadata.images[0].band_info[0].tiff_extra_sample)

            with self.assertRaises(cugeo.raster.UnsupportedError):
                dataset.read(
                    window=_WindowValue(31, 23, 2, 2),
                    out=_DeviceOutput((1, 2, 2), "|u1", (1, 2, 1)),
                    resampling=cugeo.raster.enums.Resampling.bilinear,
                    stream=_Stream(),
                    context=0xC0FFEE,
                    max_compressed_bytes=1024,
                )

    def test_full_jpeg2000_cuda_read_uses_managed_partition_defaults(self):
        output = _DeviceOutput((24, 32), "|u1", (32, 1))
        diagnostics = {
            "storage": "file",
            "parser": "native-jpeg2000",
            "backend": "direct-nvjpeg2000",
            "fallback": False,
            "device_completion": "complete",
            "window": (0, 0, 32, 24),
            "logical_output_bytes": 768,
            "addressed_output_bytes": 768,
            "caller_output_capacity_bytes": 768,
            "output_allocation_calls": 0,
            "storage_read_bytes": 1024,
            "retained_compressed_bytes": 1024,
            "device_scratch_capacity_bytes": 256 << 20,
            "pinned_scratch_capacity_bytes": 16 << 20,
            "device_scratch_high_water_bytes": 4096,
            "pinned_scratch_high_water_bytes": 1024,
            "conversion_bytes": 0,
            "partition_count": 4,
            "wait_count": 4,
        }
        with cugeo.raster.open(JP2_FIXTURE) as dataset:
            with (
                mock.patch(
                    "cugeo.raster.io.jpeg2000._current_cuda_context",
                    return_value=0xC0FFEE,
                ),
                mock.patch.object(
                    dataset._source,
                    "read_partitioned_device_into",
                    return_value=diagnostics,
                ) as read,
            ):
                actual, receipt = dataset.read(
                    1, out=output, return_receipt=True
                )
        self.assertIs(actual, output)
        read.assert_called_once_with(
            output,
            context=0xC0FFEE,
            producer_stream=123,
            partitions="auto",
            max_compressed_bytes=256 << 20,
            device_scratch_bytes=None,
            pinned_scratch_bytes=None,
            pool=None,
            discard_levels=0,
            indexes=None,
        )
        self.assertEqual(receipt.route, "direct-nvjpeg2000-partitioned-synchronous")
        self.assertEqual(receipt.decoder_partitions_requested, "auto")
        self.assertEqual(receipt.decoder_partitions_effective, 4)
        self.assertEqual(receipt.wait_count, 4)
        self.assertEqual(receipt.source_resolution_level, 0)
        self.assertFalse(receipt.resampling_executed)

    def test_jpeg2000_auto_overview_uses_partitioned_codec_resolution(self):
        output = _DeviceOutput((12, 16), "|u1", (16, 1))
        diagnostics = {
            "storage": "file",
            "parser": "native-jpeg2000",
            "backend": "direct-nvjpeg2000",
            "fallback": False,
            "device_completion": "complete",
            "window": (0, 0, 16, 12),
            "logical_output_bytes": 192,
            "decoded_bytes": 192,
            "addressed_output_bytes": 192,
            "caller_output_capacity_bytes": 192,
            "output_allocation_calls": 0,
            "retained_compressed_bytes": 1024,
            "partition_count": 4,
            "wait_count": 4,
        }
        with cugeo.raster.open(JP2_FIXTURE) as dataset:
            dataset._source.info = dataclasses.replace(
                dataset._source.info, resolution_levels=5
            )
            with (
                mock.patch(
                    "cugeo.raster.io.jpeg2000._current_cuda_context",
                    return_value=0xC0FFEE,
                ),
                mock.patch.object(
                    dataset._source,
                    "read_partitioned_device_into",
                    return_value=diagnostics,
                ) as read,
            ):
                actual, receipt = dataset.read(
                    1,
                    out=output,
                    resampling=cugeo.raster.enums.Resampling.bilinear,
                    return_receipt=True,
                )
        self.assertIs(actual, output)
        read.assert_called_once_with(
            output,
            context=0xC0FFEE,
            producer_stream=123,
            partitions="auto",
            max_compressed_bytes=256 << 20,
            device_scratch_bytes=None,
            pinned_scratch_bytes=None,
            pool=None,
            discard_levels=1,
            indexes=None,
        )
        self.assertEqual(
            receipt.route,
            "direct-nvjpeg2000-resolution-partitioned-synchronous",
        )
        self.assertEqual(receipt.overview_policy, "auto")
        self.assertEqual(receipt.source_resolution_level, 1)
        self.assertEqual(receipt.source_resolution_shape, (12, 16))
        self.assertFalse(receipt.resampling_executed)

    def test_jpeg2000_auto_overview_residual_affine_uses_bounded_managed_stream(self):
        output = _DeviceOutput((11, 15), "|u1", (15, 1))

        class ManagedStream:
            instances = []

            def __init__(self, context):
                self.context = context
                self.ptr = 0x456
                self.closed = False
                self.instances.append(self)

            def close(self):
                self.closed = True

        class Allocation:
            def __init__(self):
                self.info = types.SimpleNamespace(device_pointer=0x9000)
                self.closed = False

            def close(self):
                self.closed = True
                self.info = None

        class LayoutPlan:
            def __init__(self, *_args, **_kwargs):
                pass

            def allocate_bip(self, **_kwargs):
                return Allocation()

            def close(self):
                pass

        execution = _SynchronousExecution(
            diagnostics={
                "storage": "file",
                "parser": "native-jpeg2000",
                "backend": "direct-nvjpeg2000",
                "fallback": False,
                "device_completion": "complete",
                "window": (0, 0, 16, 12),
                "logical_output_bytes": 165,
                "output_allocation_calls": 0,
                "intermediate_device_capacity_bytes": 165,
                "intermediate_device_allocation_count": 1,
            }
        )

        class Prepared:
            scratch_shape = ()
            scratch_dtype = "uint8"
            _receipt = types.SimpleNamespace(sampled_scratch=types.SimpleNamespace(extent_bytes=0))

            def __init__(self):
                self.closed = False

            def enqueue(self, **_buffers):
                return execution

            def close(self):
                self.closed = True

        prepared = Prepared()
        with cugeo.raster.open(JP2_FIXTURE) as dataset:
            dataset._source.info = dataclasses.replace(
                dataset._source.info, resolution_levels=5
            )
            with (
                mock.patch(
                    "cugeo.raster.io.jpeg2000._current_cuda_context",
                    return_value=0xC0FFEE,
                ),
                mock.patch(
                    "cugeo.raster.io.jpeg2000._ManagedCudaStream", ManagedStream
                ),
                mock.patch("cugeo.raster.io.jpeg2000._synchronize_stream") as synchronize,
                mock.patch("cugeo.raster._layout_cuda.CudaLayoutCopy", LayoutPlan),
                mock.patch("cugeo.raster.io._jpeg2000_masks.record_cost", return_value=_Jpeg2000RecordCost()),
                mock.patch.object(
                    dataset._source,
                    "_prepare_window_device",
                    return_value=prepared,
                ) as prepare,
            ):
                actual, receipt = dataset.read(
                    1,
                    out=output,
                    resampling=cugeo.raster.enums.Resampling.bilinear,
                    return_receipt=True,
                )

        self.assertIs(actual, output)
        synchronize.assert_not_called()
        prepare.assert_called_once_with(
            destination_shape=(11, 15),
            geometry=mock.ANY,
            context=0xC0FFEE,
            stream=mock.ANY,
            max_compressed_bytes=256 << 20,
            resampling=cugeo.raster.enums.Resampling.bilinear,
            source_nodata=None,
            discard_levels=1,
            device_scratch_bytes=None,
            pinned_scratch_bytes=None,
            pool=None,
            indexes=None,
        )
        self.assertTrue(execution.waited)
        self.assertTrue(execution.closed)
        self.assertTrue(prepared.closed)
        self.assertEqual(ManagedStream.instances, [])
        self.assertEqual(receipt.source_resolution_level, 1)
        self.assertEqual(receipt.source_resolution_shape, (12, 16))
        self.assertTrue(receipt.resampling_executed)

    def test_jpeg2000_scalar_affine_preserves_distinct_window_offsets(self):
        output = _DeviceOutput((8, 5), "|u1", (5, 1))
        observed = []

        def unavailable(**options):
            request = options["geometry"]
            observed.append(request)
            self.assertEqual(tuple(request.window), (7, 3, 20, 16))
            self.assertEqual((request.output_height, request.output_width), (8, 5))
            raise _core.UnsupportedError("controlled affine execution boundary")

        with cugeo.raster.open(JP2_FIXTURE) as dataset:
            with (
                mock.patch(
                    "cugeo.raster.io.jpeg2000._current_cuda_context",
                    return_value=0xC0FFEE,
                ),
                mock.patch.object(dataset._source, "_prepare_window_device", unavailable),
                self.assertRaises(_core.UnsupportedError),
            ):
                dataset.read(
                    1, window=cugeo.raster.windows.Window(7, 3, 20, 16), out=output,
                    resampling=cugeo.raster.enums.Resampling.bilinear, overview_policy="base", stream=123,
                )
        self.assertTrue(observed)

    def test_full_jpeg2000_affine_read_uses_managed_partitions(self):
        output = _DeviceOutput((12, 16), "|u1", (16, 1))
        diagnostics = {
            "storage": "file",
            "parser": "native-jpeg2000",
            "backend": "direct-nvjpeg2000",
            "compute_backend": "cugeo-raster-cuda-affine",
            "fallback": False,
            "device_completion": "complete",
            "window": (0, 0, 32, 24),
            "logical_output_bytes": 192,
            "decoded_bytes": 864,
            "addressed_output_bytes": 192,
            "caller_output_capacity_bytes": 192,
            "output_allocation_calls": 0,
            "storage_read_bytes": 1024,
            "retained_compressed_bytes": 1024,
            "device_scratch_capacity_bytes": 256 << 20,
            "pinned_scratch_capacity_bytes": 16 << 20,
            "intermediate_device_capacity_bytes": 1056,
            "intermediate_device_allocation_count": 8,
            "operation_allocation_count": None,
            "decoded_pixel_host_round_trip_bytes": 0,
            "partition_count": 4,
            "wait_count": 4,
        }
        with cugeo.raster.open(JP2_FIXTURE) as dataset:
            with (
                mock.patch(
                    "cugeo.raster.io.jpeg2000._current_cuda_context",
                    return_value=0xC0FFEE,
                ),
                mock.patch.object(
                    dataset._source,
                    "read_partitioned_affine_device_into",
                    return_value=diagnostics,
                ) as read,
            ):
                actual, receipt = dataset.read(
                    1,
                    out=output,
                    resampling=cugeo.raster.enums.Resampling.bilinear,
                    overview_policy="base",
                    return_receipt=True,
                )
        self.assertIs(actual, output)
        read.assert_called_once_with(
            output,
            destination_shape=(12, 16),
            destination_to_source=cugeo.raster.Affine.scale(2),
            resampling=cugeo.raster.enums.Resampling.bilinear,
            source_nodata=None,
            context=0xC0FFEE,
            producer_stream=123,
            partitions="auto",
            max_compressed_bytes=256 << 20,
            device_scratch_bytes=None,
            pinned_scratch_bytes=None,
            pool=None,
            _read_geometry=mock.ANY,
            discard_levels=0,
            indexes=None,
        )
        self.assertEqual(
            receipt.route,
            "direct-nvjpeg2000+cugeo-raster-cuda-affine-partitioned-synchronous",
        )
        self.assertEqual(receipt.decoder_partitions_effective, 4)
        self.assertEqual(receipt.intermediate_device_allocation_count, 8)
        self.assertIsNone(receipt.operation_allocation_count)
        self.assertEqual(receipt.decoded_pixel_host_round_trip_bytes, 0)
        self.assertEqual(receipt.decoded_bytes, 864)

    def test_explicit_jpeg2000_partitions_reject_windowed_affine(self):
        output = _DeviceOutput((6, 8), "|u1", (8, 1))
        with cugeo.raster.open(JP2_FIXTURE) as dataset:
            with mock.patch(
                "cugeo.raster.io.jpeg2000._current_cuda_context",
                return_value=0xC0FFEE,
            ):
                with self.assertRaisesRegex(
                    cugeo.raster.UnsupportedError, "full-source"
                ):
                    dataset.read(
                        1,
                        window=_WindowValue(0, 0, 16, 12),
                        out=output,
                        resampling=cugeo.raster.enums.Resampling.bilinear,
                        stream=_Stream(),
                        decoder_partitions=4,
                    )

    def test_jpeg2000_parser_errors_are_not_rewritten_as_codec_errors(self):
        class InvalidSource:
            def __init__(self, path):
                raise cugeo.raster.UnsupportedError(
                    "signed JPEG2000 components are unsupported"
                )

        with mock.patch("cugeo.raster.io.jpeg2000.Jpeg2000Source", InvalidSource):
            with self.assertRaisesRegex(
                cugeo.raster.UnsupportedError,
                "signed JPEG2000 components are unsupported",
            ):
                cugeo.raster.open(JP2_FIXTURE)

    def test_jpeg2000_open_uses_existing_owner_and_delegates_device_execution(self):
        execution = _SynchronousExecution(
            diagnostics={
                "storage": "file",
                "parser": "native-jpeg2000",
                "codec": "direct-nvjpeg2000",
                "backend": "direct-nvjpeg2000",
                "fallback": False,
                "storage_read_bytes": 128,
                "retained_compressed_bytes": 128,
                "device_scratch_capacity_bytes": 4096,
                "pinned_scratch_capacity_bytes": 2048,
                "device_scratch_high_water_bytes": 3072,
                "pinned_scratch_high_water_bytes": 1024,
                "foreign_device_capacity_bytes": None,
                "foreign_device_high_water_bytes": None,
                "foreign_pinned_capacity_bytes": None,
                "foreign_pinned_high_water_bytes": None,
                "logical_output_bytes": 6,
                "addressed_output_bytes": 6,
                "caller_output_capacity_bytes": 6,
                "output_allocation_calls": 0,
                "window": (0, 0, 3, 2),
                "device_completion": "complete",
                "allocator_calls_may_synchronize_device": True,
            }
        )

        class Source:
            def __init__(self, path):
                self._creator_pid = os.getpid()
                self.path = os.fspath(path)
                self.info = cugeo.raster.io.jpeg2000.Jpeg2000Info(
                    width=3,
                    height=2,
                    components=1,
                    precision=8,
                    dtype=cugeo.raster.DType.UINT8,
                    codec="jpeg2000",
                    container="jp2",
                    metadata_authority="none",
                )
                self.block_shape = (self.info.height, self.info.width)
                self.georeference = None
                self.metadata_catalog = cugeo.raster.io.MetadataCatalog(
                    cugeo.raster.io.MetadataStatus.UNAVAILABLE, (),
                    (cugeo.raster.io.MetadataValue(cugeo.raster.io.MetadataStatus.UNAVAILABLE),),
                    (cugeo.raster.io.MetadataValue(cugeo.raster.io.MetadataStatus.UNAVAILABLE),),
                )
                self.closed = False
                self.retried_failed_read_routes = False

            def _require_creator_process(self):
                require_creator_process(self._creator_pid, "JPEG2000 source")

            def _retry_failed_read_routes(self):
                self.retried_failed_read_routes = True

            def read_device_into(
                self,
                destination,
                *,
                context,
                stream,
                max_compressed_bytes,
                backend="nvjpeg2k",
                device_scratch_bytes=None,
                pinned_scratch_bytes=None,
                discard_levels=0,
                window=None,
                pool=None,
                indexes=None,
                wait_for_slot=False,
            ):
                self.destination = destination
                self.context = context
                self.stream = stream
                self.max_compressed_bytes = max_compressed_bytes
                self.backend = backend
                self.device_scratch_bytes = device_scratch_bytes
                self.pinned_scratch_bytes = pinned_scratch_bytes
                self.discard_levels = discard_levels
                self.window = window
                return execution

            def close(self):
                self.closed = True

        output = _DeviceOutput((1, 2, 3), "|u1", (1, 3, 1))
        with (mock.patch("cugeo.raster.io.jpeg2000.Jpeg2000Source", Source),
              mock.patch("cugeo.raster.io._jpeg2000_masks.record_cost", return_value=_Jpeg2000RecordCost())):
            with cugeo.raster.open(JP2_FIXTURE) as dataset:
                self.assertEqual(dataset.metadata.container, "jp2")
                self.assertEqual(dataset.metadata.images[0].shape, (1, 2, 3))
                self.assertFalse(dataset.metadata.images[0].host_read_supported)
                self.assertIsNone(dataset.metadata.images[0].storage_layout)
                with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                    dataset.read(out=np.empty((1, 2, 3), dtype=np.uint8))
                self.assertEqual(caught.exception.code, 2)
                with self.assertRaisesRegex(ValueError, "index sequence"):
                    dataset.read(
                        out=_DeviceOutput((1, 2), "|u1", (2, 1)),
                        stream=_Stream(),
                        context=0xC0FFEE,
                        max_compressed_bytes=1024,
                        discard_levels=1,
                    )
                with self.assertRaisesRegex(ValueError, "scalar band index"):
                    dataset.read(
                        indexes=1,
                        out=output,
                        stream=_Stream(),
                        context=0xC0FFEE,
                        max_compressed_bytes=1024,
                        discard_levels=1,
                    )
                actual, receipt = dataset.read(
                    out=output,


                    stream=_Stream(),
                    context=0xC0FFEE,
                    max_compressed_bytes=1024,
                    device_scratch_bytes=4096,
                    pinned_scratch_bytes=2048,
                    discard_levels=0,
                    backend="nvjpeg2k",
                    return_receipt=True,
                )
                self.assertIs(actual, output)
                self.assertEqual(receipt.route, "jpeg2000-source-device-synchronous")
                self.assertEqual(receipt.parser, "native-jpeg2000")
                self.assertEqual(receipt.codec, "direct-nvjpeg2000")
                self.assertEqual(receipt.output_residency, "cuda-device")
                self.assertIsNone(receipt.host_to_device_bytes)
                self.assertEqual(receipt.retained_host_bytes, 128)
                self.assertEqual(receipt.device_scratch_capacity_bytes, 4096)
                self.assertEqual(receipt.pinned_scratch_capacity_bytes, 2048)
                self.assertEqual(receipt.device_scratch_high_water_bytes, 3072)
                self.assertEqual(receipt.pinned_scratch_high_water_bytes, 1024)
                self.assertTrue(receipt.device_allocator_calls_may_synchronize_device)
                self.assertIsNone(receipt.foreign_pinned_capacity_bytes)
                self.assertIsNone(receipt.foreign_pinned_high_water_bytes)
                self.assertTrue(dataset._source.retried_failed_read_routes)
                self.assertEqual(dataset._source.backend, "nvjpeg2k")
                self.assertEqual(dataset._source.context, 0xC0FFEE)
                self.assertEqual(dataset._source.discard_levels, 0)
                self.assertIsNone(dataset._source.window)

                execution.diagnostics = {}
                with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "fallback=false"):
                    dataset.read(
                        out=output,

                        stream=_Stream(),
                        context=0xC0FFEE,
                        max_compressed_bytes=1024,
                        discard_levels=0,
                    )

                execution.diagnostics = {
                    "backend": "direct-nvjpeg2000",
                    "fallback": False,
                    "device_completion": "failed",
                    "window": (0, 0, 3, 2),
                }
                with self.assertRaisesRegex(
                    cugeo.raster.CugeoRasterError, "completed device execution"
                ):
                    dataset.read(
                        out=output,

                        stream=_Stream(),
                        context=0xC0FFEE,
                        max_compressed_bytes=1024,
                        discard_levels=0,
                    )
        self.assertTrue(execution.waited)
        self.assertTrue(execution.closed)

    def test_context_lifecycle_and_canonical_lowlevel_api(self):
        dataset = cugeo.raster.open(FIXTURE)
        self.assertFalse(dataset.closed)
        dataset.close()
        dataset.close()
        self.assertTrue(dataset.closed)
        with self.assertRaises(cugeo.raster.errors.RasterIOError):
            dataset.read()
        with self.assertRaises(ValueError):
            _ = dataset.metadata

        self.assertIs(cugeo.raster.lowlevel.RasterSource, cugeo.raster._core.RasterSource)
        self.assertFalse(hasattr(cugeo.raster, "RasterSource"))
        self.assertIs(cugeo.raster.lowlevel.Window, cugeo.raster.windows.Window)
        self.assertIs(cugeo.raster.io.ReadBackendPolicy, cugeo.raster.io.ReadBackendPolicy)
        self.assertIs(cugeo.raster.io.IoBackend, cugeo.raster.io.IoBackend)
        self.assertIs(cugeo.raster.io.IoStrategy, cugeo.raster.io.IoStrategy)
        self.assertIs(cugeo.raster.io.ReadCancellation, cugeo.raster.io.ReadCancellation)
        with cugeo.raster.lowlevel.RasterSource(FIXTURE) as source:
            self.assertEqual(source.read(_WindowValue(10, 20, 2, 2)).shape, (3, 2, 2))

    def test_redundant_python_entry_points_are_absent(self):
        from cugeo.raster.io.nvcomp import DeflateTiffReader

        for owner, names in (
            (cugeo.raster, ("write",)),
            (cugeo.raster.io, ("write",)),
            (cugeo.raster.DatasetReader, ("read_into", "read_gds_tile", "image_info", "rpc_coefficients")),
            (cugeo.raster.DatasetWriter, ("read_into", "flush")),
            (cugeo.raster.DatasetReadPending, ("wait",)),
            (DeflateTiffReader, ("read_many_into",)),
        ):
            for name in names:
                with self.subTest(owner=owner, name=name):
                    self.assertFalse(hasattr(owner, name))

    def test_reader_signatures_receipt_schema_and_resampling_values_are_frozen(self):
        parameters = inspect.signature(cugeo.raster.DatasetReader.read).parameters
        for name in ("boundless", "fill_value"):
            self.assertIs(parameters[name].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(parameters["boundless"].default, False)
        self.assertIsNone(parameters["fill_value"].default)
        self.assertEqual(parameters["boundless"].annotation, "bool")
        self.assertEqual(parameters["fill_value"].annotation, "float | None")
        iterator = inspect.signature(cugeo.raster.DatasetReader.iter_chips).parameters
        self.assertIsNone(iterator["memory_budget_bytes"].default)
        self.assertIsNone(iterator["jpeg2000_pool"].default)
        self.assertIsNone(iterator["stream"].default)
        self.assertIsNone(iterator["indexes"].default)
        self.assertNotIn("layout", iterator)
        self.assertIs(iterator["indexes"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertNotIn("layout", iterator)
        self.assertEqual(
            tuple(inspect.signature(cugeo.raster.DatasetReader.read).parameters),
            (
                "self",
                "indexes",
                "window",
                "out",
                "out_shape",
                "out_dtype",
                "boundless",
                "fill_value",
                "masked",
                "resampling",
                "overview_policy",
                "image",
                "policy",
                "memory_budget_bytes",
                "backend",
                "allow_sub_batches",
                "max_workers",
                "cancellation",
                "stream",
                "context",
                "max_compressed_bytes",
                "device_scratch_bytes",
                "pinned_scratch_bytes",
                "decoder_partitions",
                "discard_levels",
                "jpeg2000_pool",
                "return_receipt",
            ),
        )
        self.assertEqual(
            tuple(
                field.name
                for field in dataclasses.fields(cugeo.raster.io.DatasetReadReceipt)
            ),
            (
                "route",
                "storage",
                "parser",
                "codec",
                "image_index",
                "source_window",
                "source_bands",
                "output_shape",
                "output_layout",
                "output_residency",
                "resampling",
                "fallback",
                "synchronized",
                "wait_count",
                "storage_read_bytes",
                "decoded_bytes",
                "output_bytes",
                "caller_output_bytes",
                "allocated_output_bytes",
                "hidden_copy_bytes",
                "host_to_device_bytes",
                "device_to_host_bytes",
                "device_to_device_bytes",
                "transient_host_bytes",
                "retained_host_bytes",
                "device_scratch_capacity_bytes",
                "pinned_scratch_capacity_bytes",
                "device_scratch_high_water_bytes",
                "pinned_scratch_high_water_bytes",
                "foreign_device_capacity_bytes",
                "foreign_device_high_water_bytes",
                "foreign_pinned_capacity_bytes",
                "foreign_pinned_high_water_bytes",
                "operation_allocation_count",
                "intermediate_device_capacity_bytes",
                "intermediate_device_allocation_count",
                "decoded_pixel_host_round_trip_bytes",
                "device_allocator_calls_may_block_host",
                "device_allocator_calls_may_synchronize_device",
                "host_controller_wait_ns",
                "total_time_ns",
                "memory_accounting",
                "decoder_partitions_requested",
                "decoder_partitions_effective",
                "overview_policy",
                "source_resolution_level",
                "source_resolution_shape",
                "resampling_executed",
                "requested_window", "effective_window", "coverage_window",
                "decode_window", "destination_to_source",
                "sampling_destination_to_source", "executed_sampling",
            ),
        )
        self.assertEqual(
            tuple(value.value for value in cugeo.raster.enums.Resampling),
            tuple(range(15)),
        )
        self.assertEqual(
            tuple(value.value for value in cugeo.raster.OverviewPolicy),
            ("auto", "base"),
        )

    def test_import_does_not_load_or_require_optional_runtimes(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "."
        script = (
            "import sys, cugeo.raster; "
            "assert 'rasterio' not in sys.modules; "
            "assert 'osgeo' not in sys.modules; "
            "assert 'cupy' not in sys.modules; "
            "assert cugeo.raster.open is cugeo.raster.io.open"
        )
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            cwd=os.getcwd(),
            env=environment,
        )




class ReadConversionTests(unittest.TestCase):
    """Merge tier: array-contract conversion using independent generated values."""

    def test_plan_dtype_conflicts_precede_destination_admission(self):
        from scripts.generate_read_conversion import DEST

        with np.load(DEST / "uint16.npz", allow_pickle=False) as oracle, \
             cugeo.raster.open(DEST / "uint16.tif") as reader:
            expected = oracle["source"]
            window = _WindowValue(0, 0, expected.shape[2], expected.shape[1])
            output = np.full(expected.shape, 93, dtype="uint16")
            for create in (reader.plan_reads, reader._source.plan_reads):
                with create((window,), out_dtype="uint16") as plan:
                    for execute in (reader.read_many, reader._source.read_many):
                        for out in (None, (output,)):
                            for dtype in ("float32", "float16", "int8", np.dtype("uint16").newbyteorder("S")):
                                with self.subTest(create=create.__qualname__, execute=execute.__qualname__,
                                                  supplied=out is not None, dtype=dtype):
                                    with self.assertRaises(ValueError):
                                        execute(plan, out=out, out_dtype=dtype)
                                    np.testing.assert_array_equal(output, 93)
                            with self.assertRaises(TypeError):
                                execute(plan, out=out, out_dtype="not-a-dtype")
                        for dtype in (None, "uint16", np.uint16):
                            with self.assertRaises(cugeo.raster.UnsupportedError):
                                reader.read_many(plan, out_dtype=dtype)
                            result = reader._source.read_many(plan, out_dtype=dtype)
                            np.testing.assert_array_equal(result.outputs[0], expected, strict=True)
            for execute in (reader.read_many, reader._source.read_many):
                result = execute((window,), out=(output,), out_dtype="float16")
                self.assertIs(result.outputs[0], output)
                np.testing.assert_array_equal(output, expected, strict=True)

    def test_allocating_native_collection_preserves_heterogeneous_source_types(self):
        from scripts.generate_read_conversion import TYPES
        try:
            from osgeo import gdal
        except ImportError:
            self.skipTest("GDAL 3.8.4 fixture writer unavailable")
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        codes = (gdal.GDT_Byte, gdal.GDT_UInt16, gdal.GDT_Int16,
                 gdal.GDT_Int32, gdal.GDT_Float32, gdal.GDT_Float64)
        expected = []
        with tempfile.TemporaryDirectory() as directory:
            path = str(pathlib.Path(directory) / "collection.tif")
            for index, (dtype, code) in enumerate(zip(TYPES, codes, strict=True)):
                pixels = np.array([0, 1, 127, 128, 254, 255], dtype=dtype).reshape(2, 3)
                if dtype.startswith("float"):
                    pixels -= 1.5
                expected.append(pixels)
                image = gdal.GetDriverByName("GTiff").Create(path, 3, 2, 1, code,
                    options=[] if index == 0 else ["APPEND_SUBDATASET=YES"])
                image.GetRasterBand(1).WriteArray(pixels)
                image = None
            requests = tuple(cugeo.raster.io.ReadRequest(_WindowValue(0, 0, 3, 2), image=index, request_id=index)
                             for index in range(len(TYPES)))
            with cugeo.raster.lowlevel.RasterSource(path) as source:
                batch = source.read_many(requests)
                for output, pixels in zip(batch.outputs, expected, strict=True):
                    np.testing.assert_array_equal(output, pixels[None], strict=True)
                converted = source.read_many(requests, out_dtype="float64")
                for output, pixels in zip(converted.outputs, expected, strict=True):
                    self.assertEqual(output.dtype, np.dtype("float64"))
                    np.testing.assert_array_equal(output, pixels[None])

    def test_native_batch_pairs_heterogeneous_outputs_and_immutable_plans(self):
        from scripts.generate_read_conversion import DEST, verify

        for case in verify():
            with self.subTest(pair=case["id"]), np.load(DEST / case["oracle"], allow_pickle=False) as oracle, \
                 cugeo.raster.open(DEST / case["source"]) as reader:
                expected = oracle["expected_" + case["destination_dtype"]]
                window = _WindowValue(0, 0, expected.shape[2], expected.shape[1])
                backing = np.full((*expected.shape[:2], expected.shape[2] * 2), 93, dtype=expected.dtype)
                first = backing[:, :, ::2]
                second = np.full(expected.shape, 93, dtype="float64")
                outputs = (first, second)
                result = reader.read_many((window, window), out=outputs, out_dtype="float16")
                self.assertTrue(all(a is b for a, b in zip(result.outputs, outputs)))
                np.testing.assert_array_equal(first, expected, strict=True)
                np.testing.assert_array_equal(second, oracle["expected_float64"], strict=True)
                np.testing.assert_array_equal(backing[:, :, 1::2], 93)
                self.assertEqual(result.receipt.output_bytes, first.nbytes + second.nbytes)
                with reader.plan_reads((window, window), out=outputs, out_dtype="float16") as plan:
                    self.assertIs(reader.read_many(plan, out=outputs).outputs[0], first)
                    first.fill(93)
                    second.fill(93)
                    with self.assertRaises(ValueError):
                        reader.read_many(plan, out=outputs, out_dtype="int8")
                    np.testing.assert_array_equal(first, 93)
                    np.testing.assert_array_equal(second, 93)
                with reader._source.plan_reads((window,), out_dtype=expected.dtype) as plan:
                    allocated = reader._source.read_many(plan, out_dtype=expected.dtype)
                    np.testing.assert_array_equal(allocated.outputs[0], expected, strict=True)
                    with self.assertRaises(ValueError):
                        reader._source.read_many(plan, out_dtype="float16")

    def test_every_native_pair_and_reference_provenance(self):
        from scripts.generate_read_conversion import DEST, verify
        from scripts.fixture_manifest import verify_manifest

        verify_manifest(DEST / "SOURCE_MANIFEST.json", repository_root=_LIBRARY_ROOT)
        compared = 0
        for case in verify():
            with self.subTest(pair=case["id"]), np.load(DEST / case["oracle"], allow_pickle=False) as oracle:
                expected = oracle["expected_" + case["destination_dtype"]]
                with cugeo.raster.open(DEST / case["source"]) as reader:
                    metadata = reader.meta
                    for spelling in (None, "float16", np.dtype("complex128")):
                        out = np.empty(expected.shape, dtype=expected.dtype)
                        result, receipt = reader.read(out=out, out_dtype=spelling, return_receipt=True)
                        self.assertIs(result, out)
                        np.testing.assert_array_equal(out, expected, strict=True)
                        np.testing.assert_array_equal(np.signbit(out[out == 0]), np.signbit(expected[expected == 0]))
                        if case["source_dtype"] == case["destination_dtype"]:
                            np.testing.assert_array_equal(out.view(np.uint8), expected.view(np.uint8))
                        self.assertEqual(receipt.output_bytes, expected.nbytes)
                        self.assertEqual(receipt.caller_output_bytes, expected.nbytes)
                        self.assertFalse(receipt.resampling_executed)
                        compared += expected.size
                    self.assertIs(reader.read(out=out), out)
                    np.testing.assert_array_equal(out, expected, strict=True)
                    self.assertEqual(reader.meta, metadata)
                    self.assertEqual(reader.scales, (2.0, 3.0, 4.0))
                    self.assertEqual(reader.offsets, (10.0, 20.0, 30.0))
        self.assertGreater(compared, 0)

    def test_effective_dtype_refusals_precede_output_mutation(self):
        from scripts.generate_read_conversion import DEST

        with cugeo.raster.open(DEST / "uint16.tif") as reader:
            out = np.full((reader.height, reader.width), 19, "uint8")
            for malformed in ("not-a-dtype", object()):
                with self.assertRaises(TypeError):
                    reader.read(1, out=out, out_dtype=malformed)
                self.assertTrue(np.all(out == 19))
            for dtype in ("bool", "object", "S3", "datetime64[D]", np.dtype([("a", "u1")])):
                invalid = np.zeros((reader.height, reader.width), dtype=dtype)
                before = invalid.tobytes()
                with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                    reader.read(1, out=invalid)
                self.assertEqual(invalid.tobytes(), before)
            for dtype in ("int8", "uint32", "int64", "uint64", "float16", "complex64", ">u2"):
                invalid = np.full(out.shape, 19, dtype=dtype)
                before = invalid.tobytes()
                with self.subTest(dtype=dtype), self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                    reader.read(1, out=invalid)
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(invalid.tobytes(), before)
            for spelling in ("u1", "uint8", np.uint8, np.dtype("uint8"), ">u2", "bool"):
                self.assertIs(reader.read(1, out=out, out_dtype=spelling), out)
            for keyword in ({"dtype": "uint8"}, {"out_shape": out.shape}):
                with self.assertRaises((TypeError, ValueError)):
                    reader.read(1, out=out, **keyword)

    def test_storage_conversion_after_source_typed_sampling_and_overview(self):
        from scripts.generate_read_conversion import DEST

        for case in (*(f"ramp_{dtype}" for dtype in ("uint8", "uint16", "int16", "int32", "float32", "float64")), "overview", "precision_float32"):
            with np.load(DEST / (case + ".npz"), allow_pickle=False) as oracle:
                for key in oracle.files:
                    if not key.startswith("expected_"):
                        continue
                    destination = key.removeprefix("expected_")
                    expected = oracle[key]
                    with cugeo.raster.open(DEST / (case + ".tif")) as reader:
                        out = np.empty(expected.shape, dtype=destination)
                        result, receipt = reader.read(out=out, image=1 if case == "overview" else 0,
                            resampling=cugeo.raster.enums.Resampling.nearest if case == "overview" else cugeo.raster.enums.Resampling.bilinear,
                            return_receipt=True)
                        self.assertIs(result, out)
                        np.testing.assert_array_equal(result, expected, strict=True)
                        np.testing.assert_array_equal(np.signbit(result[result == 0]), np.signbit(expected[expected == 0]))
                        self.assertEqual(receipt.image_index, 1 if case == "overview" else 0)
                        if case == "overview":
                            self.assertFalse(receipt.resampling_executed)

    def test_fills_and_validity_use_source_masks_independently(self):
        from scripts.generate_read_conversion import DEST
        from scripts.dtype_model import converted
        from osgeo import gdal

        gdal.UseExceptions()
        for source in ("uint8", "uint16", "int16", "int32", "float32", "float64"):
            path = DEST / ("fill_" + source + ".tif")
            with np.load(DEST / ("fill_" + source + ".npz"), allow_pickle=False) as oracle, cugeo.raster.open(path) as reader:
                original, valid = oracle["source"], oracle["masks"]
                for destination in ("uint8", "uint16", "int16", "int32", "float32", "float64"):
                    for fill in (None, -1, 300, 1.5, float("nan"), float("inf"), -float("inf"), 0.1):
                        for boundless in (False, True):
                            window = cugeo.raster.windows.Window(-1, 0, original.shape[-1] + 2, original.shape[-2]) if boundless else None
                            converted_source = np.array([converted(float(v), destination) for v in original.ravel()], dtype=destination).reshape(original.shape)
                            pad = converted(0.0 if fill is None else fill, destination)
                            if boundless:
                                expected = np.full((*original.shape[:-1], original.shape[-1] + 2), pad, dtype=destination)
                                expected[..., 1:-1] = converted_source
                                expected_masks = np.pad(valid, ((0, 0), (0, 0), (1, 1)))
                            else:
                                expected = converted_source.copy()
                                if fill is not None:
                                    expected[valid == 0] = pad
                                expected_masks = valid
                            out = np.full(expected.shape, 17, destination)
                            with self.subTest(source=source, destination=destination, fill=fill, boundless=boundless):
                                result, receipt = reader.read(out=out, window=window, boundless=boundless,
                                    fill_value=fill, return_receipt=True)
                                self.assertIs(result, out)
                                self.assertEqual(receipt.output_bytes, out.nbytes)
                                if fill is not None and not boundless:
                                    self.assertIsNone(receipt.operation_allocation_count)
                                    self.assertGreaterEqual(receipt.transient_host_bytes, valid.nbytes)
                                np.testing.assert_array_equal(out, expected, strict=True)
                                masks = np.empty(out.shape, "uint8")
                                self.assertIs(reader.read_masks(out=masks, window=window, boundless=boundless), masks)
                                np.testing.assert_array_equal(masks, expected_masks)
                out = np.full(original.shape, 17, "uint8")
                for fill, exception in ((True, TypeError), (np.bool_(False), TypeError), ("7", TypeError),
                                        (1j, TypeError), (np.array(7), TypeError), (10**1000, OverflowError)):
                    with self.assertRaises(exception):
                        reader.read(out=out, fill_value=fill)
                    self.assertTrue(np.all(out == 17))
                with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                    reader.read(out=out, fill_value=np.longdouble(1))
                self.assertEqual(caught.exception.code, 2)
                self.assertTrue(np.all(out == 17))

    def test_explicit_mask_fill_survives_conversion_collisions(self):
        import json
        from scripts.dtype_model import converted

        root = _LIBRARY_ROOT / "tests/data/dataset_masks"
        cases = json.loads((root / "oracles.json").read_text())
        compared = 0
        for name, case in cases.items():
            if not case.get("pixels_hex") or not any(flag & 2 for flag in case["mask_flags"]):
                continue
            path = root / (name + ".tif")
            with cugeo.raster.open(path) as reader:
                expected = np.stack([np.frombuffer(bytes.fromhex(plane), dtype=case["dtype"]).reshape(reader.height, reader.width) for plane in case["pixels_hex"]])
                masks = np.asarray(case["band_masks"], dtype="uint8")
                converted_pixels = np.array([converted(float(v), "uint8") for v in expected.ravel()], dtype="uint8").reshape(expected.shape)
                converted_pixels[masks == 0] = 255
                out = np.empty(expected.shape, "uint8")
                self.assertIs(reader.read(out=out, fill_value=300), out)
                np.testing.assert_array_equal(out, converted_pixels)
                selection = [reader.count, 1, reader.count]
                selected = np.empty((len(selection), reader.height, reader.width), "uint8")
                self.assertIs(reader.read(indexes=selection, out=selected, fill_value=300), selected)
                np.testing.assert_array_equal(selected, converted_pixels[np.array(selection)-1])
                mask_output = np.empty(expected.shape, "uint8")
                reader.read_masks(out=mask_output)
                np.testing.assert_array_equal(mask_output, masks)
                compared += out.size
        self.assertGreater(compared, 0)

    def test_unsupported_source_type_refuses_before_mutation_and_empty_allocation(self):
        from osgeo import gdal

        gdal.UseExceptions()
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "uint32.tif"
            source = gdal.GetDriverByName("GTiff").Create(str(path), 2, 2, 1, gdal.GDT_UInt32)
            source.GetRasterBand(1).WriteArray(np.ones((2,2), "uint32"))
            source = None
            with cugeo.raster.open(path) as reader:
                out = np.full((1,2,2),17,"uint8")
                for options in ({"out":out}, {"window":cugeo.raster.windows.Window(0,0,0,1), "out_dtype":"float64"}):
                    with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                        reader.read(**options)
                    self.assertEqual(caught.exception.code,2)
                    self.assertTrue(np.all(out==17))

    def test_classifier_rejects_unapproved_nan_and_finite_int16_results(self):
        from scripts.dtype_model import classify_integer

        for value, result, source, destination in ((float("nan"), -32768, "float64", "int16"),
                (float("nan"), 1, "float32", "int16"), (float("nan"), -1, "float32", "int32"),
                (1.0, -32768, "float32", "int16"), (2.0, 3, "float32", "int16")):
            with self.subTest(value=value, result=result, source=source, destination=destination), self.assertRaises(AssertionError):
                classify_integer(value, result, source, destination)
        self.assertEqual(classify_integer(float("nan"), -32768, "float32", "int16"), "vectorized_nan_clamp")
        self.assertIsNone(classify_integer(float("nan"), 0, "float32", "int16"))

    def test_workflow_integer_observations_require_source_typed_model_agreement(self):
        from scripts.generate_read_conversion import TYPES, expected_values

        for source in TYPES:
            sampled = np.array([0, 1], dtype=source)
            for destination in ("uint8", "uint16", "int16", "int32"):
                observed = np.array([0, 1], dtype=destination)
                with self.subTest(source=source, destination=destination):
                    np.testing.assert_array_equal(expected_values(sampled, observed, source,
                        destination, [], workflow="ramp"), observed, strict=True)
                    observed[-1] = 2
                    with self.assertRaises(AssertionError):
                        expected_values(sampled, observed, source, destination, [], workflow="ramp")


if __name__ == "__main__":
    unittest.main()
