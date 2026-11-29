# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand shared scalar/batch/affine ownership and frozen GDAL pixel tests."""

from cugeo.raster.windows import Window as _WindowValue

from affine import Affine
import contextlib
import ctypes as ct
import dataclasses
import os
import pathlib
import struct
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
from python_tests.image_storage import bip_fixture_empty, bip_fixture_full, bip_chw_empty, fixture_pixels

from cugeo.raster import _core
from cugeo.raster.cuda import Jpeg2000Pool, MemoryAdmission, MemoryResource
from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context

FIXTURE = pathlib.Path("tests/data/jpeg2000/raw_u8_c4_tiled.j2k")
OTHER = pathlib.Path("tests/data/jpeg2000_components/u8-c9.jp2")


def _tile_jp2(path, reference, geotiff=None):
    """Encode OpenJPEG tiles, optionally carrying nodata solely in GeoJP2 TIFF."""
    from osgeo import gdal

    raw = path.with_suffix(".j2k")
    encoded = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(str(raw), reference,
        options=["CODEC=J2K", "REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=2",
                 "BLOCKXSIZE=32", "BLOCKYSIZE=32"])
    encoded = None
    codestream = raw.read_bytes()
    container = path.read_bytes()
    boxes = []
    offset = 0
    while offset < len(container):
        length, kind = struct.unpack_from(">I4s", container, offset)
        if length < 8:
            raise ValueError("fixture requires finite ordinary JP2 box lengths")
        payload = container[offset + 8:offset + length]
        if kind == b"jp2c":
            payload = codestream
        elif kind == b"uuid" and geotiff is not None:
            if payload[:16] == bytes.fromhex("63755261737465729d7b47118a5e2101"):
                offset += length
                continue
            if payload[:16] == bytes.fromhex("b14bf8bd083d4b43a5ae8cd7d5a6ce03"):
                payload = payload[:16] + geotiff
        boxes.append(struct.pack(">I4s", len(payload) + 8, kind) + payload)
        offset += length
    path.write_bytes(b"".join(boxes))


def _add_owned_nodata(path, nodata, status=1):
    uuid = bytes.fromhex("63755261737465729d7b47118a5e2101")
    metadata = b"CURASTR1" + struct.pack("<IIIIdII", 1, 2, 1, status, nodata, 0, 0)
    metadata += struct.pack("<IIIIdId", 1, 0, 0, 0, 0.0, 0, 0.0)
    payload = uuid + metadata
    with path.open("ab") as output:
        output.write(struct.pack(">I4s", len(payload) + 8, b"uuid") + payload)


def _global_samples(pixels, shape, method):
    """Evaluate full-source pixel centers in binary64, independently of cuGeo."""
    height, width = pixels.shape
    x = (width / shape[1]) * (np.arange(shape[1], dtype=np.float64) + .5)
    y = (height / shape[0]) * (np.arange(shape[0], dtype=np.float64) + .5)
    if method == "nearest":
        return pixels[np.ix_(np.floor(y).astype(int), np.floor(x).astype(int))]
    x = np.clip(x - .5, 0, width - 1)
    y = np.clip(y - .5, 0, height - 1)
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    right, bottom = np.minimum(left + 1, width - 1), np.minimum(top + 1, height - 1)
    wx, wy = x - left, (y - top)[:, None]
    upper = pixels[np.ix_(top, left)] * (1 - wx) + pixels[np.ix_(top, right)] * wx
    lower = pixels[np.ix_(bottom, left)] * (1 - wx) + pixels[np.ix_(bottom, right)] * wx
    return upper * (1 - wy) + lower * wy


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1",
                     "requires admitted CUDA/nvjpeg2k runtime")
class SharedPreparedGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        cp.cuda.runtime.free(0)
        cls.context = _current_cuda_context()
        cls.pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), np.uint8).reshape(98, 130, 4)

    def pool(self, owners, *, lanes=2, admission=None):
        device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=self.context,
            device_ordinal=0, capacity_bytes=128 << 20, record_capacity=128))
        pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=self.context,
            device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
        return owners.enter_context(Jpeg2000Pool.create(context=self.context,
            device_resource=device, pinned_resource=pinned, decoder_lanes=lanes, admission=admission))

    def prepare(self, source, stream, pool=None, **options):
        return source.prepare_device(context=self.context, stream=stream,
            pool=pool, **{"max_compressed_bytes": 1 << 20, **options})

    def test_ordinary_affine_reads_preserve_dataset_nodata(self):
        # On-demand: explicit base resolution separates sampling from codec reduction.
        from osgeo import gdal
        import cugeo.raster as raster

        gdal.UseExceptions()
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        previous_pam = gdal.GetThreadLocalConfigOption("GDAL_PAM_ENABLED")
        gdal.SetThreadLocalConfigOption("GDAL_PAM_ENABLED", "NO")
        self.addCleanup(gdal.SetThreadLocalConfigOption, "GDAL_PAM_ENABLED", previous_pam)
        cp = self.cp
        cases = [("owned", nodata, sample) for nodata, sample in (
            (0, 0), (65535, 65535), (None, 0), (-9999, 0), (0.5, 0), (1.5, 1),
            (65535.1, 65535), (65535.9, 65535), (65536.0, 10),
        )]
        cases += [("geojp2", nodata, sample) for nodata, sample in (
            (0, 0), (65535, 65535), (None, 0),
        )]
        for metadata_source, nodata, sample in cases:
            for all_invalid in (False, True):
                with self.subTest(metadata=metadata_source, nodata=nodata, all_invalid=all_invalid), tempfile.TemporaryDirectory() as directory:
                    pixels = np.full((32, 64), 100, np.uint16)
                    pixels[:16, :32] = sample
                    if all_invalid:
                        pixels[:] = pixels[0, 0]
                    path = pathlib.Path(directory) / "nodata.jp2"
                    profile = raster.RasterWriteProfile(
                        driver="nvJPEG2000", width=64, height=32, count=1, dtype="uint16",
                        transform=raster.Affine(10, 0, 300000, 0, -10, 4700040),
                        crs=raster.CRS.from_epsg(32619), pixel_interpretation="area",
                        nodata=nodata, colorinterp=("gray",),
                    )
                    out_of_domain = nodata is not None and not 0 <= nodata <= 65535
                    reference = gdal.GetDriverByName("MEM").Create("", 64, 32, 1, gdal.GDT_UInt16)
                    reference.GetRasterBand(1).WriteArray(pixels)
                    if out_of_domain:
                        with self.assertRaises(ValueError):
                            raster.open(path, "w", profile=profile)
                        encoded = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(str(path), reference,
                            options=["REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=2",
                                     "BLOCKXSIZE=32", "BLOCKYSIZE=32"])
                        encoded = None
                        _add_owned_nodata(path, nodata)
                    else:
                        with raster.open(path, "w", profile=profile) as writer:
                            writer.write(pixels, indexes=1)
                    geotiff = None
                    if metadata_source == "geojp2":
                        metadata_path = path.with_suffix(".tif")
                        with raster.open(metadata_path, "w", profile=dataclasses.replace(
                            profile, driver="GTiff", compression="none",
                        )) as writer:
                            writer.write(pixels, indexes=1)
                        geotiff = metadata_path.read_bytes()
                    _tile_jp2(path, reference, geotiff)
                    reference = gdal.OpenEx(str(path), gdal.OF_RASTER, open_options=["GEOREF_SOURCES=INTERNAL"])
                    self.assertIsNotNone(reference)
                    reference_band = reference.GetRasterBand(1)
                    self.assertIsNone(reference_band.GetNoDataValue())
                    effective = None if metadata_source == "geojp2" or nodata is None or not 0 <= nodata < 65536 else nodata
                    if effective is not None:
                        reference_band.SetNoDataValue(effective)
                    with raster.open(path) as dataset, cp.cuda.Stream(non_blocking=True) as stream:
                        public_nodata = nodata if metadata_source == "owned" and not out_of_domain else None
                        self.assertEqual(dataset.nodata, public_nodata)
                        self.assertEqual(dataset.metadata.images[0].band_info[0].nodata,
                                         nodata if metadata_source == "owned" else None)
                        mask_nodata = None if effective is None else int(effective)
                        expected_mask = np.full(pixels.shape, 255, np.uint8)
                        if mask_nodata is not None:
                            expected_mask[pixels == mask_nodata] = 0
                        np.testing.assert_array_equal(dataset.read_masks(1).get(), expected_mask)
                        for window, shape, options in (
                            (None, (63, 127), dict(decoder_partitions=2)),
                            ((0, 1, 64, 30), (59, 127), {}),
                        ):
                            region = window or (0, 0, 64, 32)
                            expected = reference_band.ReadAsArray(
                                *region, buf_xsize=shape[1], buf_ysize=shape[0],
                                resample_alg=gdal.GRIORA_Bilinear,
                            )
                            if metadata_source == "geojp2" and nodata == 65535 and not all_invalid and window is None:
                                # pixel-contract.md: the global x center is exactly 32,
                                # wx=.5; equal vertical contributors keep this tie exact.
                                self.assertEqual((64 / 127) * 63.5, 32.0)
                                raw = _global_samples(pixels, shape, "bilinear")
                                np.testing.assert_array_equal(raw[:31, 63], 32817.5)
                                np.testing.assert_array_equal(np.rint(raw).astype(np.uint16), expected)
                            with self.subTest(window=window), stream:
                                backing = cp.full((shape[0], shape[1] + 5), 19, cp.uint16)
                                out = backing[:, :shape[1]]
                                result, receipt = dataset.read(
                                    out=out, indexes=1, window=None if window is None else _WindowValue(*window),
                                    resampling=raster.enums.Resampling.bilinear, overview_policy="base",
                                    stream=stream, return_receipt=True, **options,
                                )
                                self.assertIs(result, out)
                                np.testing.assert_array_equal(fixture_pixels(out.get()), expected)
                                np.testing.assert_array_equal(backing[:, shape[1]:].get(), 19)
                                self.assertTrue(receipt.resampling_executed)
                                self.assertFalse(receipt.fallback)
                                if window is None:
                                    self.assertGreater(receipt.decoder_partitions_effective, 1)
                        with stream:
                            raw = bip_fixture_empty(pixels.shape, cp.uint16)
                            dataset.read(1, out=raw, stream=stream, decoder_partitions=2)
                            np.testing.assert_array_equal(fixture_pixels(raw.get()), pixels)
                    reference_band = reference = None

        for status, value in ((2, 0.0), (0, 1.0), (1, float("inf"))):
            with self.subTest(status=status, value=value), tempfile.TemporaryDirectory() as directory:
                path = pathlib.Path(directory) / "invalid.jp2"
                source = gdal.GetDriverByName("MEM").Create("", 64, 32, 1, gdal.GDT_UInt16)
                encoded = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(str(path), source)
                encoded = None
                _add_owned_nodata(path, value, status)
                with self.assertRaises(raster.errors.RasterIOError) as rejected:
                    raster.open(path)
                self.assertEqual(rejected.exception.code, 4)

    def test_ordinary_partitioned_affine_uses_global_pixel_centers(self):
        # On-demand; pixel-contract.md keeps the global map across decoded ROIs.
        from osgeo import gdal
        import cugeo.raster as raster

        gdal.UseExceptions()
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        cp = self.cp
        for dtype, gdt in ((np.uint8, gdal.GDT_Byte), (np.uint16, gdal.GDT_UInt16)):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as directory:
                pixels = np.full((64, 128), 100, dtype)
                pixels[:32, :64] = np.iinfo(dtype).max
                path = pathlib.Path(directory) / "quadrants.jp2"
                source = gdal.GetDriverByName("MEM").Create("", 128, 64, 1, gdt)
                source.GetRasterBand(1).WriteArray(pixels)
                encoded = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(str(path), source,
                    options=["REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=2",
                             "BLOCKXSIZE=32", "BLOCKYSIZE=32"])
                encoded = source = None
                reference = gdal.OpenEx(str(path), allowed_drivers=["JP2OpenJPEG"])
                reopened = reference.ReadAsArray()
                np.testing.assert_array_equal(reopened, pixels)
                with raster.open(path) as dataset, cp.cuda.Stream(non_blocking=True) as stream, stream:
                    for method, shape, algorithm in (("nearest", (29, 57), gdal.GRIORA_NearestNeighbour),
                                                     ("bilinear", (127, 255), gdal.GRIORA_Bilinear)):
                        expected = np.rint(_global_samples(reopened, shape, method)).astype(dtype)
                        np.testing.assert_array_equal(reference.ReadAsArray(
                            buf_xsize=shape[1], buf_ysize=shape[0], resample_alg=algorithm), expected)
                        baseline = None
                        for partitions in (1, 2, 4, 8):
                            for supplied in (False, True):
                                with self.subTest(method=method, partitions=partitions, supplied=supplied):
                                    backing = cp.full((shape[0], shape[1] + 4), 19, dtype)
                                    out = backing[:, 2:-2]
                                    actual, receipt = dataset.read(1,
                                        **(dict(out=out) if supplied else dict(out_shape=shape)),
                                        resampling=getattr(raster.enums.Resampling, method),
                                        overview_policy="base", stream=stream,
                                        decoder_partitions=partitions, return_receipt=True)
                                    observed = actual.get()
                                    np.testing.assert_array_equal(observed, expected)
                                    if baseline is None:
                                        baseline = observed
                                    np.testing.assert_array_equal(observed, baseline)
                                    if supplied:
                                        self.assertIs(actual, out)
                                        np.testing.assert_array_equal(backing[:, (0, 1, -2, -1)].get(), 19)
                                    # python-api.md: receipts describe the full read grid.
                                    self.assertEqual(receipt.destination_to_source,
                                        (0, 128 / shape[1], 0, 0, 0, 64 / shape[0]))
                                    self.assertEqual(receipt.coverage_window, (0, 0, 128, 64))
                                    # jpeg2000-prepared-lifecycle.md: explicit counts run exactly.
                                    self.assertEqual(receipt.decoder_partitions_effective, partitions)
                                    self.assertTrue(receipt.resampling_executed)
                                    self.assertFalse(receipt.fallback)
                        np.testing.assert_array_equal(dataset.read_masks(1, out_shape=shape,
                            overview_policy="base", decoder_partitions=8).get(), 255)
                reference = None

    def test_default_partitioned_affine_uses_global_pixel_centers(self):
        # On-demand: a full-size source exercises automatic decoder partitioning.
        from osgeo import gdal
        import cugeo.raster as raster

        gdal.UseExceptions()
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        cp = self.cp
        # Multiples of four make the central 2x2 average integral; other exact
        # interpolants have denominators dividing 101 and cannot land on half ties.
        pixels = np.random.default_rng(42).integers(0, 16384, (2048, 2048), dtype=np.uint16) * 4
        shape = (16, 101)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "image.jp2"
            source = gdal.GetDriverByName("MEM").Create("", 2048, 2048, 1, gdal.GDT_UInt16)
            source.GetRasterBand(1).WriteArray(pixels)
            encoded = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(str(path), source,
                options=["REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=1",
                         "BLOCKXSIZE=1024", "BLOCKYSIZE=1024"])
            encoded = source = None
            reference = gdal.OpenEx(str(path), allowed_drivers=["JP2OpenJPEG"])
            reopened = reference.ReadAsArray()
            np.testing.assert_array_equal(reopened, pixels)
            with raster.open(path) as dataset, cp.cuda.Stream(non_blocking=True) as stream, stream:
                for method in ("nearest", "bilinear"):
                    expected = np.rint(_global_samples(reopened, shape, method)).astype(np.uint16)
                    if method == "nearest":
                        np.testing.assert_array_equal(reference.ReadAsArray(buf_xsize=shape[1],
                            buf_ysize=shape[0], resample_alg=gdal.GRIORA_NearestNeighbour), expected)
                    # GDAL RasterIO widens downsampling kernels; the fixed-footprint
                    # binary64 model grades bilinear from independently decoded pixels.
                    for supplied in (False, True):
                        with self.subTest(method=method, supplied=supplied):
                            backing = cp.full((shape[0], shape[1] + 2), 19, cp.uint16)
                            out = backing[:, 1:-1]
                            actual, receipt = dataset.read(1,
                                **(dict(out=out) if supplied else dict(out_shape=shape)),
                                resampling=getattr(raster.enums.Resampling, method),
                                overview_policy="base", stream=stream, return_receipt=True)
                            np.testing.assert_array_equal(actual.get(), expected)
                            self.assertGreater(receipt.decoder_partitions_effective, 1)
                            self.assertFalse(receipt.fallback)
                            if supplied:
                                self.assertIs(actual, out)
                                np.testing.assert_array_equal(backing[:, (0, -1)].get(), 19)
            reference = None

    def test_safe_band_affine_reads_use_product_nodata(self):
        # On-demand: SAFE declares nodata even when the image does not.
        from osgeo import gdal
        import cugeo.raster as raster
        from python_tests.test_sentinel2_safe import _write_safe

        gdal.UseExceptions()
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        cp = self.cp
        with tempfile.TemporaryDirectory() as directory:
            safe = _write_safe(pathlib.Path(directory) / "image.SAFE", "L1C", {"T_B02": None})
            path = safe / "GRANULE/G/IMG_DATA/T_B02.jp2"
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels = np.full((6, 12), 100, np.uint16)
            pixels[:3, :6] = 0
            with raster.open(path, "w", profile=raster.RasterWriteProfile(
                driver="nvJPEG2000", width=12, height=6, count=1, dtype="uint16",
                transform=raster.Affine(10, 0, 300000, 0, -10, 4700040),
                crs=raster.CRS.from_epsg(32619),
                pixel_interpretation="area", colorinterp=("gray",),
            )) as writer:
                writer.write(pixels, indexes=1)
            reference = gdal.GetDriverByName("MEM").Create("", 12, 6, 1, gdal.GDT_UInt16)
            reference.GetRasterBand(1).WriteArray(pixels)
            reference.GetRasterBand(1).SetNoDataValue(0)
            with raster.open(safe) as product, product.open_band("B02") as dataset:
                with cp.cuda.Stream(non_blocking=True) as stream, stream:
                    self.assertEqual(dataset.nodata, 0)
                    product.close()
                    for window, shape, options in (
                        (None, (11, 23), dict(decoder_partitions=1)),
                        ((1, 1, 10, 4), (7, 19), {}),
                    ):
                        expected = reference.GetRasterBand(1).ReadAsArray(
                            *(window or (0, 0, 12, 6)), buf_xsize=shape[1], buf_ysize=shape[0],
                            resample_alg=gdal.GRIORA_Bilinear,
                        )
                        out = bip_fixture_empty(shape, cp.uint16)
                        dataset.read(1, out=out, window=None if window is None else _WindowValue(*window), resampling=raster.enums.Resampling.bilinear,
                            overview_policy="base", stream=stream, **options)
                        np.testing.assert_array_equal(fixture_pixels(out.get()), expected)

    def test_c_batch_pointer_count_validation_is_process_safe(self):
        import subprocess
        import sys
        for entry in ("source-read", "source-submit", "pool-read", "pool-submit"):
            with self.subTest(entry=entry):
                result = subprocess.run([sys.executable, "-c",
                    "from python_tests.test_jpeg2000_prepared_pool_gpu import batch_windows_c_case; "
                    f"batch_windows_c_case({entry!r})"], capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_batch_sdk_submission_allows_free_scalar_and_second_bank(self):
        self.batch_progress_before_release(False)

    def test_batch_intermediate_wave_observation_allows_free_claims(self):
        self.batch_progress_before_release(True)

    def batch_progress_before_release(self, observing):
        from cugeo.raster.io.jpeg2000 import _CudaContext
        cp = self.cp
        boundary = ct.CDLL(os.environ["CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"])
        hook_type = ct.CFUNCTYPE(None)
        boundary.cugeo_test_decode_host_gate.argtypes = [ct.c_size_t, hook_type]
        boundary.cugeo_test_decode_host_gate.restype = None
        boundary.cugeo_test_wait_host_gate.argtypes = [hook_type]
        boundary.cugeo_test_wait_host_gate.restype = None
        with contextlib.ExitStack() as owners:
            pool = self.pool(owners, lanes=1)
            first_pool = owners.enter_context(pool.clone())
            other_pool = owners.enter_context(pool.clone())
            source = owners.enter_context(Jpeg2000Source(FIXTURE))
            other_source = owners.enter_context(Jpeg2000Source(FIXTURE))
            streams = [owners.enter_context(cp.cuda.Stream(non_blocking=True)) for _ in range(2)]
            scalar = owners.enter_context(self.prepare(other_source, streams[1], other_pool))
            windows = [(1, 1, 65, 3), (2, 46, 65, 3)]
            with streams[0]:
                first_out = bip_fixture_full((2, 3, 65, 4), 0xa5, cp.uint8)
            with streams[1]:
                other_out = bip_fixture_full((1, 3, 65, 4), 0xa5, cp.uint8)
                scalar_out = bip_fixture_full(self.pixels.shape, 0xa5, cp.uint8)
            entered, release, progressed = (threading.Event() for _ in range(3))
            errors = []
            @hook_type
            def gate():
                entered.set()
                release.wait()
            def first():
                try:
                    with _CudaContext(self.context), streams[0]:
                        with source.submit_many_device_into(first_out, tuple(_WindowValue(*fields) for fields in windows), pool=first_pool,
                                 context=self.context, stream=streams[0],
                                max_compressed_bytes=1 << 20) as pending:
                            pending.complete()
                except BaseException as error:
                    errors.append(error)
            def other():
                try:
                    with _CudaContext(self.context), streams[1]:
                        self.assertEqual(pool.info().leased_states, 1)
                        with scalar.read_device_into(scalar_out, stream=streams[1]) as execution:
                            execution.wait()
                        np.testing.assert_array_equal(fixture_pixels(scalar_out.get()), self.pixels)
                        with other_source.submit_many_device_into(other_out, tuple(_WindowValue(*fields) for fields in windows[:1]), pool=other_pool,
                                 context=self.context, stream=streams[1],
                                max_compressed_bytes=1 << 20) as pending:
                            pending.complete()
                        np.testing.assert_array_equal(fixture_pixels(other_out.get()), self.pixels[1:4, 1:66][None])
                        self.assertFalse(release.is_set(), "independent work required SDK gate release")
                    progressed.set()
                except BaseException as error:
                    errors.append(error)
            workers = []
            if observing:
                boundary.cugeo_test_wait_host_gate(gate)
            else:
                boundary.cugeo_test_decode_host_gate(ct.c_size_t(-1).value, gate)
            try:
                workers.append(threading.Thread(target=first)); workers[-1].start()
                self.assertTrue(entered.wait(30), f"batch did not enter SDK: {errors}")
                workers.append(threading.Thread(target=other)); workers[-1].start()
                self.assertTrue(progressed.wait(30), f"batch SDK blocked free shared claims: {errors}")
            finally:
                release.set()
                for worker in workers:
                    worker.join(40)
                boundary.cugeo_test_decode_host_gate(0, hook_type())
                boundary.cugeo_test_wait_host_gate(hook_type())
            self.assertFalse(any(worker.is_alive() for worker in workers))
            self.assertEqual(errors, [])
            np.testing.assert_array_equal(fixture_pixels(first_out.get()), np.stack([
                self.pixels[y:y+h, x:x+w] for x, y, w, h in windows]))
            self.assertEqual(pool.info().leased_states, 0)
            self.assertEqual(pool.info().pending_banks, 0)

    def test_scalar_pressure_returns_batch_busy_before_storage_at_same_native_cap(self):
        cp = self.cp
        for capacity, lanes, held in ((14 << 20, 1, 2), (128 << 20, 1, 2), (128 << 20, 2, 3)):
            with self.subTest(capacity=capacity, lanes=lanes, held=held), contextlib.ExitStack() as owners:
                device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=self.context,
                    device_ordinal=0, capacity_bytes=capacity, record_capacity=128))
                pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=self.context,
                    device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
                pool = owners.enter_context(Jpeg2000Pool.create(context=self.context,
                    device_resource=device, pinned_resource=pinned, decoder_lanes=lanes))
                source = owners.enter_context(Jpeg2000Source(FIXTURE))
                stream = owners.enter_context(cp.cuda.Stream(non_blocking=True))
                prepared = [owners.enter_context(self.prepare(source, stream, pool)) for _ in range(held)]
                outputs = [bip_fixture_empty(self.pixels.shape, cp.uint8) for _ in prepared]
                selected = owners.enter_context(self.prepare(source, stream, pool, indexes=(4, 1)))
                with stream:
                    selected_out = cp.full((2, *self.pixels.shape[:2]), 0xa5, cp.uint8)
                with stream:
                    destination = bip_fixture_full((2, 4, 4, 4), 0xa5, cp.uint8)
                holders = []
                pending = None
                windows = [(0, 0, 4, 4), (64, 48, 4, 4)]
                try:
                    for owner, output in zip(prepared, outputs):
                        holders.append(owner.read_device_into(output, stream=stream))
                    stream.synchronize()
                    before = pool.info()
                    self.assertEqual(before.leased_states, held)
                    if lanes == 1:
                        self.assertEqual(before.leased_states, before.state_capacity)
                        selected_pending = selected.read_device_into(selected_out, stream=stream)
                        if selected_pending is not None:
                            selected_pending.close()
                        self.assertIsNone(selected_pending)
                        self.assertEqual(pool.info(), before, "selected Busy changed native storage")
                        np.testing.assert_array_equal(selected_out.get(), 0xa5)
                    pending = source.submit_many_device_into(destination, tuple(_WindowValue(*fields) for fields in windows), pool=pool,
                        context=self.context, stream=stream,  max_compressed_bytes=1 << 20)
                    self.assertIsNone(pending, "shared state miss must be successful no-work Busy")
                    after = pool.info()
                    self.assertEqual(after, before, "Busy changed native storage, records or claims")
                    np.testing.assert_array_equal(destination.get(), np.full(destination.shape, 0xa5, np.uint8))
                finally:
                    if pending is not None:
                        pending.close()
                    for holder in holders:
                        holder.close()
                source.read_many_device_into(destination, tuple(_WindowValue(*fields) for fields in windows), pool=pool, context=self.context,
                    stream=stream,  max_compressed_bytes=1 << 20)
                np.testing.assert_array_equal(fixture_pixels(destination.get()), np.stack([
                    self.pixels[y:y+h, x:x+w] for x, y, w, h in windows]))
                self.assertEqual(pool.info().device_resource.hard_capacity_bytes, capacity)
                self.assertEqual(pool.info().leased_states, 0)

    def test_second_bank_partial_group_miss_preserves_mapping_and_claims(self):
        cp = self.cp
        with contextlib.ExitStack() as owners:
            pool = self.pool(owners, lanes=2)
            source = owners.enter_context(Jpeg2000Source(FIXTURE))
            stream = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            scalar = owners.enter_context(self.prepare(source, stream, pool))
            first_windows = [(0, 0, 4, 4), (65, 0, 4, 4)]
            second_windows = first_windows + [(0, 49, 4, 4)]
            with stream:
                first_out = bip_fixture_full((2, 4, 4, 4), 0xa5, cp.uint8)
                second_out = bip_fixture_full((3, 4, 4, 4), 0xa5, cp.uint8)
                scalar_out = bip_fixture_empty(self.pixels.shape, cp.uint8)
            options = dict(pool=pool, context=self.context, stream=stream,
                max_compressed_bytes=1 << 20)
            first = source.submit_many_device_into(first_out, tuple(_WindowValue(*fields) for fields in first_windows), **options)
            self.assertIsNotNone(first)
            held = None
            second = None
            try:
                held = scalar.read_device_into(scalar_out, stream=stream)
                stream.synchronize()
                before = pool.info()
                self.assertEqual((before.pending_banks, before.leased_states), (1, 3))
                second = source.submit_many_device_into(second_out, tuple(_WindowValue(*fields) for fields in second_windows), **options)
                self.assertIsNone(second)
                self.assertEqual(pool.info(), before)
                np.testing.assert_array_equal(second_out.get(), np.full(second_out.shape, 0xa5, np.uint8))
                held.close()
                held = None
                second = source.submit_many_device_into(second_out, tuple(_WindowValue(*fields) for fields in second_windows), **options)
                self.assertIsNotNone(second)
                self.assertEqual((pool.info().pending_banks, pool.info().leased_states), (2, 4))
                second.complete()
                first.complete()
                for output, windows in ((first_out, first_windows), (second_out, second_windows)):
                    np.testing.assert_array_equal(fixture_pixels(output.get()), np.stack([
                        self.pixels[y:y+h, x:x+w] for x, y, w, h in windows]))
                np.testing.assert_array_equal(fixture_pixels(scalar_out.get()), self.pixels)
            finally:
                if held is not None:
                    held.close()
                if second is not None:
                    second.close()
                first.close()
            self.assertEqual((pool.info().pending_banks, pool.info().leased_states), (0, 0))

    def test_source_submit_rejects_missing_required_availability_before_work(self):
        cp = self.cp
        with contextlib.ExitStack() as owners:
            source = owners.enter_context(Jpeg2000Source(FIXTURE))
            stream = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            with stream:
                output = bip_fixture_full((1, 4, 4, 4), 0xa5, cp.uint8)
            pool = owners.enter_context(Jpeg2000Pool.lookup_default())
            before = pool.info()
            library = _core._lib()
            symbol = "cugeo_raster_jpeg2000_source_submit_many_device_v1"
            native = getattr(library, symbol)
            seen = {}
            def missing(*args):
                args[7]._obj.value = 1
                rc = native(*args[:8], None, args[9])
                seen.update(code=rc, pending=args[7]._obj.value)
                return rc
            pending = None
            try:
                with mock.patch.object(library, symbol, missing):
                    try:
                        pending = source.submit_many_device_into(output, tuple(_WindowValue(*fields) for fields in [(0, 0, 4, 4)]),
                            context=self.context, stream=stream,  max_compressed_bytes=1 << 20)
                    except _core.CugeoRasterError as error:
                        self.assertEqual(error.code, 1)
            finally:
                if pending is not None:
                    pending.close()
            self.assertEqual(seen, dict(code=1, pending=None))
            after = pool.info()
            self.assertEqual((after.leased_states, after.pending_banks),
                (before.leased_states, before.pending_banks))
            for field in ("device_resource", "pinned_resource"):
                self.assertEqual(getattr(after, field).allocation_requests,
                    getattr(before, field).allocation_requests)
            np.testing.assert_array_equal(output.get(), np.full(output.shape, 0xa5, np.uint8))

    def test_source_matching_pair_obeys_configured_nonzero_arena_bound(self):
        import subprocess
        import sys
        result = subprocess.run([sys.executable, "-c",
            "from python_tests.test_jpeg2000_prepared_pool_gpu import arena_bound_case; arena_bound_case()"],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_ordinary_partitioned_full_reduced_affine_and_roi_share_pool(self):
        import cugeo.raster
        cp = self.cp
        with contextlib.ExitStack() as owners:
            pool = self.pool(owners, lanes=1)
            reduced = np.fromfile(FIXTURE.with_suffix(".resolution_discard1.oracle.bip"),
                np.uint8).reshape(49, 65, 4)
            for selected in (None, pool):
                with self.subTest(pool="default" if selected is None else "supplied"), cugeo.raster.open(FIXTURE) as dataset:
                    cases = [
                        (self.pixels, dict(decoder_partitions=4)),
                        (reduced, dict(decoder_partitions=4, discard_levels=1)),
                        (self.pixels[1::2, 1::2], dict(decoder_partitions=4, overview_policy="base")),
                        (self.pixels[19:46, 17:50], dict(window=_WindowValue(17, 19, 33, 27))),
                        (self.pixels[20:47:3, 18:51:3], dict(window=_WindowValue(17, 19, 33, 27), overview_policy="base")),
                    ]
                    for index, (expected, options) in enumerate(cases):
                        with self.subTest(case=index), cp.cuda.Stream(non_blocking=True) as stream:
                            for padding in (0, 7):
                                backing = cp.empty((expected.shape[0], expected.shape[1] + padding, 4), cp.uint8)
                                out = backing[:, :expected.shape[1]].transpose(2, 0, 1)
                                for _ in range(3):
                                    with stream:
                                        backing.fill(0xa5)
                                    result, receipt = dataset.read(out=out,  stream=stream,
                                        jpeg2000_pool=selected, return_receipt=True, **options)
                                    self.assertIs(result, out)
                                    np.testing.assert_array_equal(fixture_pixels(result.get()), expected)
                                    np.testing.assert_array_equal(backing[:, expected.shape[1]:].get(), 0xa5)
                                    self.assertFalse(receipt.fallback)
                                    self.assertTrue(receipt.synchronized)
                                    self.assertEqual(receipt.decoded_pixel_host_round_trip_bytes, 0)
                                    if index == 0:
                                        # docs/python-api.md: tile jobs may outnumber decoder workers.
                                        self.assertGreater(receipt.wait_count, receipt.decoder_partitions_effective)
            self.assertEqual(pool.info().leased_states, 0)
            self.assertEqual(pool.info().pending_banks, 0)

    def test_partitioned_cached_read_orders_after_pending_output_producer(self):
        import cugeo.raster
        from python_tests.cuda_stream_gate import StreamGate
        cp = self.cp
        finished = threading.Event()
        with cugeo.raster.open(FIXTURE) as dataset, cp.cuda.Stream(non_blocking=True) as stream:
            out = bip_fixture_empty(self.pixels.shape, cp.uint8)
            out.fill(0xa5)
            stream.synchronize()
            dataset.read(out=out,  stream=stream, decoder_partitions=4)
            with StreamGate(_core._lib(), ct.CDLL("libcuda.so.1"), stream,
                    context=self.context, timeout=5, open_when=finished.is_set):
                out.fill(0xa5)
                dataset.read(out=out,  stream=stream, decoder_partitions=4)
                finished.set()
            # docs/python-api.md: caller producer work precedes managed decode writes.
            np.testing.assert_array_equal(fixture_pixels(out.get()), self.pixels)

    def test_cached_dataset_outlives_public_pool_and_releases_resource_owners(self):
        import cugeo.raster
        cp = self.cp
        for retirement in ("close", "replace"):
            with self.subTest(retirement=retirement), contextlib.ExitStack() as owners:
                admission = owners.enter_context(MemoryAdmission(128 << 20, 8))
                device = owners.enter_context(MemoryResource.cuda_async_pool(
                    cuda_context=self.context, device_ordinal=0,
                    capacity_bytes=128 << 20, record_capacity=128))
                pinned = owners.enter_context(MemoryResource.cuda_async_pool(
                    cuda_context=self.context, device_ordinal=0,
                    capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
                dataset = owners.enter_context(cugeo.raster.open(FIXTURE))
                with cp.cuda.Stream(non_blocking=True) as stream:
                    out = bip_fixture_empty(self.pixels.shape, cp.uint8)
                    with Jpeg2000Pool.create(context=self.context, device_resource=device,
                            pinned_resource=pinned, admission=admission) as pool:
                        dataset.read(out=out,  stream=stream,
                            decoder_partitions=4, jpeg2000_pool=pool)
                    self.assertTrue(pool.closed)
                    self.assertFalse(dataset.closed)
                    np.testing.assert_array_equal(fixture_pixels(out.get()), self.pixels)
                    # docs/python-api.md: cached native owners retain resources and admission.
                    self.assertGreater(admission.info().current_bytes, 0)
                    for resource in (device, pinned):
                        with self.assertRaises(_core.CugeoRasterError) as failure:
                            resource.close()
                        self.assertEqual(failure.exception.code, 3)
                        self.assertFalse(resource.info().closed)
                    if retirement == "close":
                        dataset.close()
                    else:
                        dataset.read(out=out,  stream=stream,
                            decoder_partitions=4)
                    np.testing.assert_array_equal(fixture_pixels(out.get()), self.pixels)
                    self.assertEqual(admission.info().current_bytes, 0)
                    device.close()
                    pinned.close()

    def test_cached_ordinary_workers_reject_closed_and_shutdown_pools(self):
        import cugeo.raster
        cp = self.cp
        with contextlib.ExitStack() as owners:
            pool = self.pool(owners)
            alias = owners.enter_context(pool.clone())
            dataset = owners.enter_context(cugeo.raster.open(FIXTURE))
            out = bip_fixture_empty(self.pixels.shape, cp.uint8)
            dataset.read(out=out,  decoder_partitions=4, jpeg2000_pool=pool)
            np.testing.assert_array_equal(fixture_pixels(out.get()), self.pixels)
            pool.close()
            with self.assertRaises(ValueError):
                dataset.read(out=out,  decoder_partitions=4, jpeg2000_pool=pool)
            dataset.read(out=out,  decoder_partitions=4, jpeg2000_pool=alias)
            alias.shutdown()
            with self.assertRaises(_core.CugeoRasterError) as failure:
                dataset.read(out=out,  decoder_partitions=4, jpeg2000_pool=alias)
            self.assertEqual(failure.exception.code, 1)
            self.assertEqual(alias.info().leased_states, 0)

    def test_sdk_host_enqueue_allows_other_claim_trim_and_shutdown(self):
        from cugeo.raster.io.jpeg2000 import _CudaContext
        cp = self.cp
        hook_type = ct.CFUNCTYPE(None)
        boundary = ct.CDLL(os.environ["CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"])
        configure = boundary.cugeo_test_decode_host_gate
        configure.argtypes = [ct.c_size_t, hook_type]
        configure.restype = None
        with contextlib.ExitStack() as owners:
            pool = self.pool(owners, lanes=1)
            source = owners.enter_context(Jpeg2000Source(FIXTURE))
            streams = [owners.enter_context(cp.cuda.Stream(non_blocking=True)) for _ in range(2)]
            prepared = [owners.enter_context(self.prepare(source, stream, pool)) for stream in streams]
            outputs = [bip_fixture_empty(self.pixels.shape, dtype=cp.uint8) for _ in streams]
            entered, release, progressed = (threading.Event() for _ in range(3))
            failures = []
            @hook_type
            def gate():
                entered.set()
                release.wait()
            def first():
                try:
                    with _CudaContext(self.context), streams[0]:
                        with prepared[0].read_device_into(outputs[0]) as execution:
                            execution.wait()
                except BaseException as error:
                    failures.append(error)
            def other():
                try:
                    with _CudaContext(self.context), streams[1]:
                        self.assertEqual(pool.info().leased_states, 1)
                        with prepared[1].read_device_into(outputs[1]) as execution:
                            execution.wait()
                        np.testing.assert_array_equal(fixture_pixels(outputs[1].get()), self.pixels)
                        pool.trim()
                        self.assertEqual(pool.info().leased_states, 1)
                        pool.shutdown()
                        source.close()
                        with self.assertRaises(_core.CugeoRasterError) as caught:
                            prepared[1].read_device_into(outputs[1])
                        self.assertEqual(caught.exception.code, 1)
                    progressed.set()
                except BaseException as error:
                    failures.append(error)
            workers = []
            configure(streams[0].ptr, gate)
            try:
                workers.append(threading.Thread(target=first))
                workers[-1].start()
                self.assertTrue(entered.wait(20), f"first enqueue did not enter actual SDK host gate: {failures}")
                workers.append(threading.Thread(target=other))
                workers[-1].start()
                self.assertTrue(progressed.wait(20), f"SDK host enqueue blocked another shared owner: {failures}")
            finally:
                release.set()
                for worker in workers:
                    worker.join(30)
                configure(0, hook_type())
            self.assertFalse(any(worker.is_alive() for worker in workers))
            self.assertEqual(failures, [])
            np.testing.assert_array_equal(fixture_pixels(outputs[0].get()), self.pixels)
            self.assertEqual(pool.info().leased_states, 0)

    def test_scalar_and_affine_close_allow_other_pool_work_during_sdk_stream_drain(self):
        from cugeo.raster.io.jpeg2000 import _CudaContext
        cp = self.cp
        callback_type = ct.CFUNCTYPE(None, ct.c_void_p)
        runtime = ct.CDLL("libcudart.so")
        runtime.cudaLaunchHostFunc.argtypes = [ct.c_void_p, callback_type, ct.c_void_p]
        runtime.cudaLaunchHostFunc.restype = ct.c_int
        for affine in (False, True):
            with self.subTest(affine=affine), contextlib.ExitStack() as owners:
                pool = self.pool(owners)
                source = owners.enter_context(Jpeg2000Source(FIXTURE))
                streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
                if affine:
                    prepared = owners.enter_context(source.prepare_affine_device(pool=pool,
                        context=self.context, stream=streams[0], max_compressed_bytes=1 << 20,
                        destination_shape=(5, 7), destination_to_source=Affine.from_gdal(*(2, 1, 0, 4, 0, 1))))
                    with streams[0]:
                        scratch = bip_chw_empty(prepared.scratch_shape, dtype=cp.uint8)
                        out = bip_fixture_empty((5, 7, 4), dtype=cp.uint8)
                        status = bip_fixture_empty((5, 7), dtype=cp.uint8)
                        execution = owners.enter_context(prepared.enqueue(decode_scratch=scratch,
                            destination=out, status=status))
                    symbol = "cugeo_raster_jpeg2000_affine_execution_close_v1"
                else:
                    prepared = owners.enter_context(self.prepare(source, streams[0], pool))
                    with streams[0]:
                        out = bip_fixture_empty(self.pixels.shape, dtype=cp.uint8)
                        execution = owners.enter_context(prepared.read_device_into(out))
                    symbol = "cugeo_raster_jpeg2000_execution_close_v1"
                with streams[1]:
                    batch = bip_fixture_empty((1, 4, 4, 4), dtype=cp.uint8)
                    source.read_many_device_into(batch, tuple(_WindowValue(*fields) for fields in [(0, 0, 4, 4)]),
                        context=self.context, stream=streams[1], pool=pool,
                        max_compressed_bytes=1 << 20)
                release, gated, closing, progressed = (threading.Event() for _ in range(4))
                failures = []
                @callback_type
                def gate(_value):
                    gated.set()
                    release.wait()
                library = _core._lib()
                close = getattr(library, symbol)
                def observed(*args):
                    closing.set()
                    return close(*args)
                def drain():
                    try:
                        execution.close()
                    except BaseException as error:
                        failures.append(error)
                def other_work():
                    try:
                        with _CudaContext(self.context), streams[1]:
                            self.assertEqual(pool.info().leased_states, 1)
                            source.read_many_device_into(batch, tuple(_WindowValue(*fields) for fields in [(0, 0, 4, 4)]),
                                context=self.context, stream=streams[1], pool=pool,
                                max_compressed_bytes=1 << 20)
                            np.testing.assert_array_equal(fixture_pixels(batch.get()[0]), self.pixels[:4, :4])
                        progressed.set()
                    except BaseException as error:
                        failures.append(error)
                workers = []
                try:
                    self.assertEqual(runtime.cudaLaunchHostFunc(streams[0].ptr, gate, None), 0)
                    self.assertTrue(gated.wait(20), "actual caller stream did not reach the gate")
                    with mock.patch.object(library, symbol, observed):
                        workers.append(threading.Thread(target=drain))
                        workers[-1].start()
                        self.assertTrue(closing.wait(20), "close did not reach native stream drain")
                        workers.append(threading.Thread(target=other_work))
                        workers[-1].start()
                        self.assertTrue(progressed.wait(20), f"close blocked another shared-pool owner: {failures}")
                finally:
                    release.set()
                    for worker in workers:
                        worker.join(30)
                self.assertFalse(any(worker.is_alive() for worker in workers))
                self.assertEqual(failures, [])
                expected = self.pixels[4:9, 2:9] if affine else self.pixels
                np.testing.assert_array_equal(fixture_pixels(out.get()), expected)

    def test_default_source_batch_and_retained_preparations_rebind_on_caller_streams(self):
        cp = self.cp
        with contextlib.ExitStack() as owners:
            pool = owners.enter_context(Jpeg2000Pool.lookup_default())
            pool.trim()
            a = owners.enter_context(Jpeg2000Source(FIXTURE))
            b = owners.enter_context(Jpeg2000Source(OTHER))
            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
            pa = owners.enter_context(self.prepare(a, streams[0]))
            pb = owners.enter_context(self.prepare(b, streams[0]))
            self.assertEqual(pool.info().leased_states, 0, "preparation must hold no Slot")
            self.assertEqual(pool.info().warmed_states, 0, "preparation must allocate no Slot")
            expected_b = np.fromfile(OTHER.with_suffix(".oracle.bip"), np.uint8).reshape(23, 37, 9)
            for prepared, expected, stream in [(pa, self.pixels, streams[1]),
                                               (pb, expected_b, streams[0]),
                                               (pa, self.pixels, streams[1])]:
                with stream:
                    out = bip_fixture_empty(expected.shape, dtype=cp.uint8)
                    execution = owners.enter_context(prepared.read_device_into(out, stream=stream))
                self.assertEqual(pool.info().leased_states, 1)
                self.assertEqual(execution.explain()["stream"], stream.ptr)
                execution.wait()
                self.assertEqual(pool.info().leased_states, 1, "wait retains the claim until close")
                pool.trim()
                self.assertEqual(pool.info().leased_states, 1, "trim must preserve live scalar Slots")
                execution.close()
                np.testing.assert_array_equal(fixture_pixels(out.get()), expected)
            with streams[1]:
                out = bip_fixture_empty((1, 4, 4, 4), dtype=cp.uint8)
                # This source C submission must resolve the same default authority.
                pending = owners.enter_context(a.submit_many_device_into(out, tuple(_WindowValue(*fields) for fields in [(0, 0, 4, 4)]),
                     context=self.context, stream=streams[1], max_compressed_bytes=1 << 20))
            self.assertEqual(pool.info().pending_banks, 1)
            pending.complete()
            np.testing.assert_array_equal(fixture_pixels(out.get()[0]), self.pixels[:4, :4])
            with streams[0]:
                reduced = bip_fixture_empty((49, 65, 4), dtype=cp.uint8)
                execution = owners.enter_context(pa.read_device_into(reduced, discard_levels=1,
                                                                     stream=streams[0]))
            execution.close()
            expected = np.fromfile(FIXTURE.with_suffix(".resolution_discard1.oracle.bip"), np.uint8).reshape(49, 65, 4)
            np.testing.assert_array_equal(fixture_pixels(reduced.get()), expected)
            with self.assertRaises(_core.CugeoRasterError) as small:
                self.prepare(a, streams[0], max_compressed_bytes=1)
            self.assertEqual(small.exception.code, 2)

    def test_two_full_banks_scalar_busy_and_all_outside_own_inflight(self):
        cp = self.cp
        with contextlib.ExitStack() as owners:
            pool = self.pool(owners)
            source = owners.enter_context(Jpeg2000Source(FIXTURE))
            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
            prepared = owners.enter_context(self.prepare(source, streams[0], pool))
            outside = owners.enter_context(source.prepare_affine_device(pool=pool,
                context=self.context, stream=streams[0], max_compressed_bytes=1 << 20,
                destination_shape=(3, 4), destination_to_source=Affine.from_gdal(*(10000, 1, 0, 10000, 0, 1)), output_fill=7))
            self.assertEqual(pool.info().warmed_states, 0)
            with self.assertRaises(_core.CugeoRasterError) as context_conflict:
                source.prepare_device(context=self.context + 1, stream=streams[0],
                    max_compressed_bytes=1 << 20, pool=pool)
            self.assertEqual(context_conflict.exception.code, 1)
            windows = [(0, 0, 4, 4), (64, 48, 4, 4)]
            pending = []
            for stream in streams:
                with stream:
                    out = bip_fixture_empty((2, 4, 4, 4), dtype=cp.uint8)
                    pending.append(owners.enter_context(source.submit_many_device_into(out, tuple(_WindowValue(*fields) for fields in windows),
                         context=self.context, stream=stream, max_compressed_bytes=1 << 20,
                       pool=pool)))
            self.assertEqual((pool.info().state_capacity, pool.info().leased_states), (4, 4))
            with streams[1]:
                untouched = bip_fixture_full((98, 130, 4), 0xa5, dtype=cp.uint8)
                self.assertIsNone(prepared.read_device_into(untouched, stream=streams[1]))
                self.assertIsNone(source.read_device_into(untouched, context=self.context,
                    stream=streams[1], max_compressed_bytes=1 << 20, pool=pool))
                fill = bip_fixture_empty((3, 4, 4), dtype=cp.uint8)
                status = bip_fixture_empty((3, 4), dtype=cp.uint8)
                execution = owners.enter_context(outside.enqueue(decode_scratch=None, destination=fill,
                    status=status, stream=streams[1]))
                with self.assertRaises(_core.CugeoRasterError) as own:
                    outside.enqueue(decode_scratch=None, destination=fill, status=status, stream=streams[1])
                self.assertEqual(own.exception.code, 1)
            self.assertEqual(pool.info().leased_states, 4)
            execution.close()
            np.testing.assert_array_equal(fixture_pixels(fill.get()), np.full((3, 4, 4), 7, np.uint8))
            np.testing.assert_array_equal(untouched.get(), np.full(untouched.shape, 0xa5, np.uint8))
            pending[0].complete()
            with streams[1]:
                execution = owners.enter_context(prepared.read_device_into(untouched, stream=streams[1]))
                with self.assertRaises(_core.CugeoRasterError) as own:
                    prepared.read_device_into(untouched, stream=streams[1])
                self.assertEqual(own.exception.code, 1)
            self.assertEqual(pool.info().leased_states, 3)
            execution.close()
            np.testing.assert_array_equal(fixture_pixels(untouched.get()), self.pixels)
            for work in pending:
                out, receipt = work.complete()
                self.assertEqual(receipt.decoder_lanes, 2, "Slot contention must not shrink lane policy")
                np.testing.assert_array_equal(fixture_pixels(out.get()), np.stack([self.pixels[y:y+h, x:x+w] for x,y,w,h in windows]))
            self.assertEqual(pool.info().leased_states, 0)

    def test_affine_retains_native_admission_after_all_public_handles_close(self):
        cp = self.cp
        with contextlib.ExitStack() as owners:
            admission = owners.enter_context(MemoryAdmission(128 << 20, 4))
            pool = self.pool(owners, admission=admission)
            source = owners.enter_context(Jpeg2000Source(FIXTURE))
            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
            prepared = owners.enter_context(source.prepare_affine_device(pool=pool,
                context=self.context, stream=streams[0], max_compressed_bytes=1 << 20,
                destination_shape=(5, 7), destination_to_source=Affine.from_gdal(*(2, 1, 0, 4, 0, 1))))
            with streams[1]:
                scratch = bip_chw_empty(prepared.scratch_shape, dtype=cp.uint8)
                out = bip_fixture_empty((5, 7, 4), dtype=cp.uint8)
                status = bip_fixture_empty((5, 7), dtype=cp.uint8)
                validity = bip_fixture_empty((5,), dtype=cp.uint8)
                execution = owners.enter_context(prepared.enqueue(decode_scratch=scratch, destination=out,
                    status=status, destination_validity=validity, stream=streams[1]))
            self.assertEqual(pool.info().leased_states, 1)
            source.close()
            prepared.close()
            pool.close()
            self.assertEqual((admission.info().current_bytes, admission.info().acquired), (128 << 20, 1))
            execution.wait()
            self.assertEqual(admission.info().current_bytes, 128 << 20)
            np.testing.assert_array_equal(fixture_pixels(out.get()), self.pixels[4:9, 2:9])
            execution.close()
            self.assertEqual(admission.info().current_bytes, 0)
            self.assertEqual(admission.info().live_leases, 0)

    def test_scalar_admission_wait_releases_prepared_lifecycle_and_is_woken_by_close(self):
        cp = self.cp
        with contextlib.ExitStack() as owners:
            pool = self.pool(owners, lanes=1)
            source = owners.enter_context(Jpeg2000Source(FIXTURE))
            stream = cp.cuda.Stream(non_blocking=True)
            preparations = [owners.enter_context(self.prepare(source, stream, pool)) for _ in range(3)]
            held = []
            with stream:
                for prepared in preparations[:2]:
                    held.append(owners.enter_context(prepared.read_device_into(bip_fixture_empty((98, 130, 4), dtype=cp.uint8))))
                output = bip_fixture_empty((98, 130, 4), dtype=cp.uint8)
            entered, release, closed = threading.Event(), threading.Event(), threading.Event()
            library = _core._lib()
            wait = library.cugeo_raster_jpeg2000_batch_availability_wait_v1
            failures = []
            def observe(*args):
                entered.set()
                release.wait()
                return wait(*args)
            def blocked():
                try:
                    with cp.cuda.Device(0), stream:
                        cp.cuda.runtime.free(0)
                        preparations[2].read_device_into(output, stream=stream, wait_for_slot=True)
                except BaseException as error:
                    failures.append(error)
            def close_waiter():
                preparations[2].close()
                closed.set()
            with mock.patch.object(library, "cugeo_raster_jpeg2000_batch_availability_wait_v1", observe):
                worker = threading.Thread(target=blocked)
                worker.start()
                try:
                    self.assertTrue(entered.wait(10), f"submission never reached admission: {failures!r}")
                    closer = threading.Thread(target=close_waiter)
                    closer.start()
                    self.assertTrue(closed.wait(10), "admission wait retained prepared lifecycle lock")
                finally:
                    held[0].close()
                    release.set()
                    worker.join(20)
                    if 'closer' in locals():
                        closer.join(20)
            self.assertFalse(worker.is_alive(), "admission waiter retained an acquisition lock")
            self.assertEqual(len(failures), 1)
            self.assertIsInstance(failures[0], ValueError)
            held[1].close()
            self.assertEqual(pool.info().leased_states, 0)

    def test_partial_sampling_failure_drains_caller_stream_and_returns_shared_claim(self):
        cp = self.cp
        library_path = os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY")
        if not library_path:
            self.skipTest("requires the registered real CUDA failure boundary preload")
        control = ct.CDLL(library_path)
        control.cugeo_test_affine_record_failure.argtypes = [ct.c_size_t, ct.c_uint]
        control.cugeo_test_affine_record_failure.restype = None
        control.cugeo_test_release_gather_gate.argtypes = []
        control.cugeo_test_release_gather_gate.restype = None
        control.cugeo_test_retained_events.argtypes = []
        control.cugeo_test_retained_events.restype = ct.c_size_t
        with contextlib.ExitStack() as owners:
            pool = self.pool(owners)
            source = owners.enter_context(Jpeg2000Source(FIXTURE))
            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
            prepared = owners.enter_context(source.prepare_affine_device(pool=pool,
                context=self.context, stream=streams[0], max_compressed_bytes=1 << 20,
                destination_shape=(5, 7), destination_to_source=Affine.from_gdal(*(2, 1, 0, 4, 0, 1))))
            with streams[1]:
                scratch = bip_chw_empty(prepared.scratch_shape, dtype=cp.uint8)
                out = bip_fixture_empty((5, 7, 4), dtype=cp.uint8)
                status = bip_fixture_empty((5, 7), dtype=cp.uint8)
                arguments = dict(decode_scratch=scratch, destination=out, status=status, stream=streams[1])
                warm = owners.enter_context(prepared.enqueue(**arguments))
                warm.close()
                # Decode records its event first; sampling's event fails after a real launch.
                control.cugeo_test_affine_record_failure(streams[1].ptr, 2)
                controller = threading.Thread(target=control.cugeo_test_release_gather_gate)
                controller.start()
                try:
                    with self.assertRaises(_core.CugeoRasterError) as caught:
                        prepared.enqueue(**arguments)
                    self.assertEqual(caught.exception.code, 6)
                    self.assertEqual(pool.info().leased_states, 0)
                finally:
                    control.cugeo_test_affine_record_failure(0, 0)
                    controller.join(20)
                self.assertFalse(controller.is_alive(), "partial failure lost the independent drain controller")
                self.assertEqual(control.cugeo_test_retained_events(), 0)
                execution = owners.enter_context(prepared.enqueue(**arguments))
            execution.close()
            np.testing.assert_array_equal(fixture_pixels(out.get()), self.pixels[4:9, 2:9])

    def test_successful_wait_for_slot_returns_execution_and_preserves_pixels(self):
        cp = self.cp
        with contextlib.ExitStack() as owners:
            pool = self.pool(owners, lanes=1)
            source = owners.enter_context(Jpeg2000Source(FIXTURE))
            stream = cp.cuda.Stream(non_blocking=True)
            preparations = [owners.enter_context(self.prepare(source, stream, pool)) for _ in range(3)]
            with stream:
                outputs = [bip_fixture_empty((98, 130, 4), dtype=cp.uint8) for _ in range(3)]
                held = [owners.enter_context(prepared.read_device_into(out))
                        for prepared, out in zip(preparations[:2], outputs[:2])]
            entered, rescue = threading.Event(), threading.Event()
            library = _core._lib()
            wait = library.cugeo_raster_jpeg2000_batch_availability_wait_v1
            submitted, failures = [], []
            def observe(*args):
                entered.set()
                return wait(*args)
            def read():
                try:
                    with cp.cuda.Device(0), stream:
                        cp.cuda.runtime.free(0)
                        submitted.append(preparations[2].read_device_into(outputs[2], wait_for_slot=True))
                except BaseException as error:
                    failures.append(error)
            def release_held():
                rescue.wait(20)
                for work in held:
                    work.close()
            controller = threading.Thread(target=release_held)
            worker = threading.Thread(target=read)
            with mock.patch.object(library, "cugeo_raster_jpeg2000_batch_availability_wait_v1", observe):
                controller.start()
                worker.start()
                try:
                    self.assertTrue(entered.wait(10), f"submission never reached admission: {failures!r}")
                    held[0].close()
                    worker.join(10)
                    self.assertFalse(worker.is_alive(), "shared release did not wake scalar admission")
                    self.assertFalse(failures)
                    self.assertEqual(len(submitted), 1)
                    self.assertIsNotNone(submitted[0])
                    self.assertEqual(pool.info().leased_states, 2)
                finally:
                    rescue.set()
                    controller.join(20)
                    worker.join(20)
                    for work in submitted:
                        if work is not None:
                            work.close()
                    failures.clear()
            np.testing.assert_array_equal(fixture_pixels(outputs[2].get()), self.pixels)
            self.assertEqual(pool.info().leased_states, 0)

    def test_rejected_preparations_release_cloned_pool_while_traceback_is_held(self):
        cp = self.cp
        for affine in (False, True):
            with self.subTest(affine=affine), contextlib.ExitStack() as owners:
                admission = owners.enter_context(MemoryAdmission(128 << 20, 4))
                pool = self.pool(owners, admission=admission)
                source = owners.enter_context(Jpeg2000Source(FIXTURE))
                stream = cp.cuda.Stream(non_blocking=True)
                held = []
                try:
                    if affine:
                        source.prepare_affine_device(pool=pool, context=self.context, stream=stream,
                            max_compressed_bytes=1 << 20, device_scratch_bytes=1,
                            destination_shape=(5, 7), destination_to_source=Affine.from_gdal(*(2, 1, 0, 4, 0, 1)))
                    else:
                        self.prepare(source, stream, pool, device_scratch_bytes=1)
                except _core.CugeoRasterError as error:
                    self.assertEqual(error.code, 1)
                    held.append(error)
                else:
                    self.fail("conflicting immutable scratch policy was accepted")
                self.assertIsNotNone(held[0].__traceback__)
                source.close()
                pool.close()
                self.assertEqual(admission.info().current_bytes, 0)
                held.clear()


def initialization_case(action):
    import cupy as cp
    from cugeo.raster.io.jpeg2000 import _CudaContext
    cp.cuda.runtime.free(0)
    context = _current_cuda_context()
    native = 64 << 20
    budget = native + (64 << 10)
    route, separator, transition = action.partition(":")
    if separator:
        action = transition
    else:
        route = "prepare" if action == "prepare" else "batch" if action == "batch" else "lookup"
    with contextlib.ExitStack() as owners:
        device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
            device_ordinal=0, capacity_bytes=native, record_capacity=128))
        pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
            device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
        admission = owners.enter_context(MemoryAdmission(budget, 8))
        held = owners.enter_context(admission.try_admit(budget))
        replacement = owners.enter_context(MemoryAdmission(budget, 8))
        Jpeg2000Pool.configure_default(context=context, device_resource=device,
            pinned_resource=pinned, admission=admission)
        owners.callback(Jpeg2000Pool.shutdown_default)
        source = owners.enter_context(Jpeg2000Source(FIXTURE))
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            out = bip_fixture_full((98, 130, 4), 0xA5, dtype=cp.uint8)
            batch = bip_fixture_full((1, 4, 4, 4), 0xA5, dtype=cp.uint8)
        assert Jpeg2000Pool.lookup_default() is None
        with stream:
            assert source.read_device_into(out, context=context, stream=stream,
                max_compressed_bytes=1 << 20) is None
            assert source.submit_many_device_into(batch, tuple(_WindowValue(*fields) for fields in [(0, 0, 4, 4)]),
                context=context, stream=stream, max_compressed_bytes=1 << 20) is None
        assert admission.info().acquired == 1
        np.testing.assert_array_equal(out.get(), np.full(out.shape, 0xA5, dtype=np.uint8))
        np.testing.assert_array_equal(batch.get(), np.full(batch.shape, 0xA5, dtype=np.uint8))
        entered = threading.Event()
        outcome = {}
        library = _core._lib()
        symbol = "cugeo_raster_jpeg2000_default_pool_lookup_wait_v1"
        wait = getattr(library, symbol)

        def observed(*args):
            entered.set()
            result = wait(*args)
            if result == 0:
                actual = replacement if action == "replace" else admission
                outcome["native_acquired"] = actual.info().acquired
            return result

        def reader():
            try:
                with _CudaContext(context), stream:
                    if route == "ordinary-read":
                        import cugeo.raster
                        with cugeo.raster.open(FIXTURE) as dataset:
                            dataset.read_many(tuple(_WindowValue(*fields) for fields in [(0, 0, 4, 4)]), out=batch,  stream=stream)
                    elif route == "ordinary-iterator":
                        import cugeo.raster
                        with cugeo.raster.open(FIXTURE) as dataset:
                            iterator = dataset.iter_chips(8, batch_size=5, stream=stream)
                            try:
                                delivered = next(iterator)
                                expected = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), np.uint8).reshape(98, 130, 4)
                                np.testing.assert_array_equal(delivered.data.get(), np.stack([
                                    expected[y:y+h, x:x+w].transpose(2, 0, 1)
                                    for x, y, w, h in map(_WindowValue.flatten, delivered.windows)]))
                            finally:
                                iterator.close()
                    elif route == "prepare":
                        prepared = source.prepare_device(context=context, stream=stream,
                            max_compressed_bytes=1 << 20)
                        with Jpeg2000Pool.lookup_default() as pool:
                            outcome["leased"] = pool.info().leased_states
                        with prepared:
                            with prepared.read_device_into(out, stream=stream) as execution:
                                execution.wait()
                    elif route == "batch":
                        source.read_many_device_into(batch, tuple(_WindowValue(*fields) for fields in [(0, 0, 4, 4)]),
                            context=context, stream=stream, max_compressed_bytes=1 << 20)
                    else:
                        with Jpeg2000Pool._lookup_default_wait() as pool:
                            outcome["capacity"] = pool.info().admission_capacity_bytes
                outcome["success"] = True
            except BaseException as error:
                outcome["error"] = error

        thread = threading.Thread(target=reader)
        try:
            with mock.patch.object(library, symbol, observed):
                thread.start()
                if route != "batch":
                    assert entered.wait(30), "reader did not reach native default wait"
                if action == "replace":
                    Jpeg2000Pool.configure_default(context=context, device_resource=device,
                        pinned_resource=pinned, admission=replacement)
                elif action == "shutdown":
                    Jpeg2000Pool.shutdown_default()
                elif action == "publish":
                    held.close()
                    with Jpeg2000Pool.lookup_default():
                        pass
                else:
                    held.close()
                thread.join(30)
                assert not thread.is_alive(), "native initialization did not wake"
            if action == "shutdown":
                assert isinstance(outcome.get("error"), _core.CugeoRasterError), outcome
                assert outcome["error"].code == 1, outcome
            else:
                assert outcome.get("success"), outcome
                if route == "prepare":
                    assert outcome["leased"] == 0, outcome
                    expected = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), np.uint8).reshape(98, 130, 4)
                    np.testing.assert_array_equal(fixture_pixels(out.get()), expected)
                if route in ("batch", "ordinary-read"):
                    expected = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), np.uint8).reshape(98, 130, 4)
                    np.testing.assert_array_equal(fixture_pixels(batch.get()[0]), expected[:4, :4])
                actual = replacement if action == "replace" else admission
                assert actual.info().current_bytes == native
                assert actual.info().live_leases == 1
                assert outcome.get("native_acquired", actual.info().acquired) == (1 if action == "replace" else 2)
                acquired = actual.info().acquired
                with Jpeg2000Pool.lookup_default() as pool, pool.clone():
                    assert actual.info().acquired == acquired
        finally:
            held.close()
            Jpeg2000Pool.shutdown_default()
            if thread.is_alive():
                thread.join(30)
        assert admission.info().current_bytes == 0
        assert replacement.info().current_bytes == 0


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1",
                     "requires admitted CUDA/nvjpeg2k runtime")
class InitializationAdmissionGpuTests(unittest.TestCase):
    def test_async_controls_sync_prepare_and_native_wait_wakes(self):
        import subprocess
        import sys
        actions = ["prepare", "batch", "publish", "replace", "shutdown"]
        actions += [f"{route}:{transition}" for route in ("ordinary-read", "ordinary-iterator")
                    for transition in ("release", "publish", "replace", "shutdown")]
        for action in actions:
            with self.subTest(action=action):
                completed = subprocess.run([sys.executable, "-c",
                    "from python_tests.test_jpeg2000_prepared_pool_gpu import initialization_case; "
                    f"initialization_case({action!r})"], capture_output=True, text=True, timeout=90)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


def cold_ordinary_case(route):
    import cugeo.raster
    expected = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), np.uint8).reshape(98, 130, 4)
    initialized = False
    try:
        with cugeo.raster.open(FIXTURE) as dataset:
            if route == "iterator":
                iterator = dataset.iter_chips(8, batch_size=5)
                try:
                    batch = next(iterator)
                    initialized = True
                    np.testing.assert_array_equal(batch.data.get(), np.stack([
                        expected[y:y+h, x:x+w].transpose(2, 0, 1)
                        for x, y, w, h in map(_WindowValue.flatten, batch.windows)]))
                finally:
                    iterator.close()
            else:
                read = dataset.submit_many if route == "submit" else dataset.read_many
                result = read([_WindowValue(0, 0, 4, 4)])
                initialized = True
                if route == "submit":
                    with result:
                        result, _ = result.complete()
                np.testing.assert_array_equal(fixture_pixels(result.get()[0]), expected[:4, :4])
        from python_tests.test_jpeg2000_iterator_budget import runtime_guard
        runtime_guard()
    finally:
        if initialized:
            Jpeg2000Pool.shutdown_default()


def explicit_context_default_case():
    import cupy as cp
    import cugeo.raster
    from cugeo.raster.io.jpeg2000 import _CudaContext, _ManagedCudaStream
    ambient_stream = cp.cuda.Stream(non_blocking=True)
    ambient = _current_cuda_context()
    driver = ct.CDLL("libcuda.so.1")
    driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
    driver.cuCtxCreate_v2.restype = ct.c_int
    driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
    driver.cuCtxDestroy_v2.restype = ct.c_int
    driver.cuCtxSetCurrent.argtypes = [ct.c_void_p]
    driver.cuCtxSetCurrent.restype = ct.c_int
    operation = ct.c_void_p()
    assert driver.cuCtxCreate_v2(ct.byref(operation), 0, 0) == 0
    native = 64 << 20
    try:
        with contextlib.ExitStack() as owners:
            device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=operation.value,
                device_ordinal=0, capacity_bytes=native, record_capacity=128))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=operation.value,
                device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
            stream = _ManagedCudaStream(operation.value)
            owners.callback(stream.close)
            Jpeg2000Pool.configure_default(context=operation.value,
                device_resource=device, pinned_resource=pinned)
            try:
                assert driver.cuCtxSetCurrent(ambient) == 0
                with cugeo.raster.open(FIXTURE) as dataset:
                    result, receipt = dataset.read_many(tuple(_WindowValue(*fields) for fields in [(0, 0, 4, 4)]),
                        context=operation.value, stream=stream.ptr, return_receipt=True)
                assert _current_cuda_context() == ambient
                assert receipt.native_capacity_bytes == native
                with _CudaContext(operation.value):
                    expected = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), np.uint8).reshape(98, 130, 4)
                    np.testing.assert_array_equal(fixture_pixels(result.get()[0]), expected[:4, :4])
                    del result
                    cp.get_default_memory_pool().free_all_blocks()
            finally:
                assert driver.cuCtxSetCurrent(operation) == 0
                Jpeg2000Pool.shutdown_default()
    finally:
        assert driver.cuCtxDestroy_v2(operation) == 0
        assert driver.cuCtxSetCurrent(ambient) == 0
    assert ambient_stream.ptr


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU") == "1",
                     "requires admitted CUDA/nvjpeg2k runtime")
class OrdinaryContextGpuTests(unittest.TestCase):
    def test_cold_default_setup_and_explicit_operation_context(self):
        import subprocess
        import sys
        expressions = [f"cold_ordinary_case({route!r})" for route in ("read", "submit", "iterator")]
        expressions.append("explicit_context_default_case()")
        for expression in expressions:
            with self.subTest(case=expression):
                completed = subprocess.run([sys.executable, "-c",
                    "from python_tests.test_jpeg2000_prepared_pool_gpu import "
                    "cold_ordinary_case, explicit_context_default_case; " + expression],
                    capture_output=True, text=True, timeout=90)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


def arena_bound_case():
    import cupy as cp
    from cugeo.raster._jpeg2000_pool import _library

    test = unittest.TestCase()
    cp.cuda.runtime.free(0)
    context = _current_cuda_context()
    limit = 2640
    pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), np.uint8).reshape(98, 130, 4)
    windows = ((0, 0, 55, 3), (65, 49, 55, 3))
    expected = np.stack([pixels[y:y+h, x:x+w] for x, y, w, h in windows])
    c_windows = (_core._Window * len(windows))(
        *(_core._Window(ct.sizeof(_core._Window), 0, *window) for window in windows)
    )
    with contextlib.ExitStack() as owners:
        device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
            device_ordinal=0, capacity_bytes=64 << 20, record_capacity=128))
        pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
            device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
        Jpeg2000Pool.configure_default(context=context, device_resource=device,
            pinned_resource=pinned, decoder_lanes=2, arena_capacity_bytes=limit)
        owners.callback(Jpeg2000Pool.shutdown_default)
        pool = owners.enter_context(Jpeg2000Pool.lookup_default())
        source = owners.enter_context(Jpeg2000Source(FIXTURE))
        stream = owners.enter_context(cp.cuda.Stream(non_blocking=True))
        with stream:
            output = bip_fixture_full((2, 3, 55, 4), 0xa5, cp.uint8)

        descriptor = _core._Jpeg2000BatchOutputV1()
        descriptor.abi_size = ct.sizeof(descriptor)
        descriptor.dtype, descriptor.layout, descriptor.data = 1, 1, output.data.ptr
        descriptor.request_count, descriptor.bands, descriptor.height, descriptor.width = output.shape
        (descriptor.batch_stride_bytes, descriptor.band_stride_bytes,
         descriptor.row_stride_bytes, descriptor.pixel_stride_bytes) = output.strides
        descriptor.extent_bytes = output.nbytes
        options = _core._Jpeg2000BatchOptionsV1()
        options.abi_size = ct.sizeof(options)
        options.context, options.stream, options.max_compressed_bytes = context, stream.ptr, 1 << 20
        native_read = _library().cugeo_raster_jpeg2000_source_read_many_device_v1

        def read_with_bound(bound):
            options.arena_capacity_bytes = bound
            receipt = _core._Jpeg2000BatchReceiptV1()
            receipt.abi_size = ct.sizeof(receipt)
            error = _core._error()
            status = native_read(source._source, c_windows, len(windows), ct.byref(descriptor),
                                 ct.byref(options), device._handle, pinned._handle,
                                 ct.byref(receipt), ct.byref(error))
            _core._check(status, error)
            return receipt

        for bound in (0, limit, limit // 2):
            receipt = read_with_bound(bound)
            test.assertLessEqual(receipt.arena_bytes, bound or limit)
            np.testing.assert_array_equal(fixture_pixels(output.get()), expected)

        with stream:
            output.fill(0xa5)
        stream.synchronize()
        before = pool.info()
        with test.assertRaises(_core.CugeoRasterError) as rejected:
            read_with_bound(4 * limit)
        test.assertEqual(rejected.exception.code, 1)
        test.assertEqual(pool.info(), before)
        np.testing.assert_array_equal(output.get(), 0xa5)

        requests = tuple(_WindowValue(*window) for window in windows)
        python_options = dict(context=context, stream=stream, max_compressed_bytes=1 << 20)
        with test.assertRaisesRegex(TypeError, "arena_capacity_bytes"):
            source.read_many_device_into(output, requests, device_resource=device,
                pinned_resource=pinned, arena_capacity_bytes=limit // 2, **python_options)
        test.assertEqual(pool.info(), before)
        np.testing.assert_array_equal(output.get(), 0xa5)
        receipt = source.read_many_device_into(output, requests, **python_options)
        test.assertLessEqual(receipt.arena_bytes, limit)
        np.testing.assert_array_equal(fixture_pixels(output.get()), expected)


def batch_windows_c_case(entry):
    """Public C invalid-input contract; isolate any unsafe-precondition abort."""
    import resource
    import cupy as cp
    from cugeo.raster._jpeg2000_pool import _library
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    test = unittest.TestCase()
    cp.cuda.runtime.free(0)
    context = _current_cuda_context()
    library = _library()
    is_pool, is_submit = entry.startswith("pool"), entry.endswith("submit")
    symbol = ("cugeo_raster_jpeg2000_pool_" if is_pool else "cugeo_raster_jpeg2000_source_")
    native = getattr(library, symbol + ("submit" if is_submit else "read") + "_many_device_v1")
    with contextlib.ExitStack() as owners:
        device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
            device_ordinal=0, capacity_bytes=128 << 20, record_capacity=128))
        pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
            device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
        Jpeg2000Pool.configure_default(context=context, device_resource=device,
            pinned_resource=pinned, decoder_lanes=2)
        owners.callback(Jpeg2000Pool.shutdown_default)
        pool = owners.enter_context(Jpeg2000Pool.lookup_default())
        source = owners.enter_context(Jpeg2000Source(FIXTURE))
        stream = owners.enter_context(cp.cuda.Stream(non_blocking=True))
        with stream:
            pixels = bip_fixture_full((1, 4, 4, 4), 0xa5, cp.uint8)
        stream.synchronize()
        window = _core._Window(ct.sizeof(_core._Window), 0, 0, 0, 4, 4)
        output = _core._Jpeg2000BatchOutputV1()
        output.abi_size = ct.sizeof(output)
        output.dtype, output.layout, output.data = 1, 1, pixels.data.ptr
        output.request_count, output.width, output.height, output.bands = 1, 4, 4, 4
        output.batch_stride_bytes, output.row_stride_bytes = 64, 16
        output.pixel_stride_bytes, output.band_stride_bytes, output.extent_bytes = 4, 1, 64
        options = _core._Jpeg2000BatchOptionsV1()
        options.abi_size = ct.sizeof(options)
        options.context, options.stream, options.max_compressed_bytes = context, stream.ptr, 1 << 20
        original_options = bytes(options)
        before = pool.info()
        cases = [("null-one", None, 1, 1), ("null-empty", None, 0, 1),
                 ("nonnull-empty", ct.byref(window), 0, 1),
                 ("null-overflow-count", None, ct.c_size_t(-1).value, 1),
                 ("nonnull-overflow-count", ct.byref(window), ct.c_size_t(-1).value, 3)]
        cases += [(name, ct.byref(window), 1, 1)
                  for name in ("source-null", "output-null", "options-null", "control-alias")]
        if is_pool:
            cases += [("pool-null", ct.byref(window), 1, 1)]
        if is_submit:
            cases += [("pending-null", None, 1, 1), ("availability-null", None, 1, 1)]
        else:
            cases += [("receipt-null", ct.byref(window), 1, 1)]
        for name, windows, count, expected in [*cases, ("valid", ct.byref(window), 1, 0)]:
            pending, available = ct.c_void_p(1), ct.c_void_p(1)
            receipt = _core._Jpeg2000BatchReceiptV1()
            receipt.abi_size, receipt.schema_version = ct.sizeof(receipt), 123
            error = _core._error()
            args = ([pool._handle, source._source, windows, count] if is_pool
                    else [source._source, windows, count])
            args += [None if name == "output-null" else ct.byref(output),
                     None if name == "options-null" else ct.byref(options)]
            if name == "source-null":
                args[1 if is_pool else 0] = None
            if name == "pool-null":
                args[0] = None
            if not is_pool:
                args += [None, None]
            if is_submit:
                args += [None if name == "pending-null" else ct.byref(pending),
                         None if name == "availability-null" else ct.byref(available)]
                if name == "control-alias":
                    args[-2] = ct.cast(ct.byref(options), ct.POINTER(ct.c_void_p))
            else:
                args += [None if name == "receipt-null" else
                         ct.cast(ct.byref(options), ct.POINTER(type(receipt)))
                         if name == "control-alias" else ct.byref(receipt)]
            args += [ct.byref(error)]
            print(entry, name, flush=True)
            code = native(*args)
            try:
                test.assertEqual(code, expected, name)
                if name == "valid" and is_submit:
                    test.assertIsNone(available.value)
                    _core._check(library.cugeo_raster_jpeg2000_batch_complete_v1(
                        pending, ct.byref(receipt), ct.byref(error)), error)
                elif expected == 1 and name != "control-alias":
                    if is_submit:
                        if name != "pending-null": test.assertIsNone(pending.value, name)
                        if name != "availability-null": test.assertIsNone(available.value, name)
                    elif name != "receipt-null":
                        test.assertEqual(receipt.schema_version, 0, name)
                test.assertEqual(bytes(options), original_options, name)
            finally:
                if code == 0 and is_submit:
                    if pending.value not in (None, 1):
                        _core._check(library.cugeo_raster_jpeg2000_batch_close_v1(
                            ct.byref(pending), ct.byref(error)), error)
                    if available.value not in (None, 1):
                        _core._check(library.cugeo_raster_jpeg2000_batch_availability_close_v1(
                            ct.byref(available), ct.byref(error)), error)
            if name != "valid":
                test.assertEqual(pool.info(), before, name)
                np.testing.assert_array_equal(pixels.get(), np.full(pixels.shape, 0xa5, np.uint8))
            else:
                expected_pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), np.uint8).reshape(98, 130, 4)
                np.testing.assert_array_equal(fixture_pixels(pixels.get()[0]), expected_pixels[:4, :4])
                test.assertEqual((pool.info().pending_banks, pool.info().leased_states), (0, 0))
        print(entry, "all pointer/count controls and exact GDAL smoke passed", flush=True)
