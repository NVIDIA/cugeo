# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CUDA sampling against the canonical independent pixel corpus."""

from fractions import Fraction
from contextlib import closing, ExitStack
import ctypes as ct
import gc
import json
import math
import os
from pathlib import Path
import threading
import unittest
from unittest import mock
import weakref

from affine import Affine
import numpy as np

import cugeo.raster as raster
from cugeo.raster.lowlevel import AffineWarp
from python_tests.test_read_sampling import records


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_WINDOW_SAMPLING_GPU") == "1",
                     "requires admitted GPU and CUDA sampling build")
class WindowSamplingGpuTests(unittest.TestCase):
    def test_native_window_close_allows_independent_pool_progress(self):
        import cupy as cp
        from cugeo.raster import _core, _read_geometry
        from cugeo.raster.cuda import MemoryResource, Jpeg2000Pool
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context, _CudaContext
        from scripts.generate_jpeg2000_read_reference import build

        root = Path(os.environ.get("CUGEO_RASTER_WINDOW_REFERENCE_DIR", ".local-evidence/window-sampling-reference"))
        case = next(c for c in build(root) if c["id"] == "raw_u8_c4_tiled.j2k/fractional_nearest")
        expected = np.asarray(case["expected"], dtype=case["dtype"])
        bands, height, width = expected.shape
        cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        with ExitStack() as owners:
            device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=128 << 20, record_capacity=128))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
            pool = owners.enter_context(Jpeg2000Pool.create(context=context, device_resource=device,
                pinned_resource=pinned, decoder_lanes=2))
            source = owners.enter_context(Jpeg2000Source(case["source_file"]))
            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
            preparations, arguments = [], []
            for stream in streams:
                with stream:
                    request = _read_geometry.request(raster.windows.Window(*map(float, case["window"])),
                        source.info, case["output_hw"], boundless=False, fill_value=None)
                    prepared = owners.enter_context(source._prepare_window_device(geometry=request,
                        destination_shape=case["output_hw"], context=context, stream=stream,
                        max_compressed_bytes=1 << 20, resampling=raster.enums.Resampling.nearest,
                        source_nodata=None, discard_levels=0, pool=pool))
                    sb, sh, sw = prepared.scratch_shape
                    preparations.append(prepared)
                    arguments.append(dict(decode_scratch=cp.empty((sh, sw, sb), dtype=expected.dtype).transpose(2, 0, 1),
                        destination=cp.empty((height, width, bands), dtype=expected.dtype).transpose(2, 0, 1),
                        status=cp.empty(height*width, dtype=cp.uint8), stream=stream))
            with streams[0]:
                execution = owners.enter_context(preparations[0].enqueue(**arguments[0]))
            with streams[1], preparations[1].enqueue(**arguments[1]) as warm:
                np.testing.assert_array_equal(warm.wait().get(), expected)
            release, gated, closing, progressed = [threading.Event() for _ in range(4)]
            failures = []
            callback_type = ct.CFUNCTYPE(None, ct.c_void_p)
            runtime = ct.CDLL("libcudart.so")
            runtime.cudaLaunchHostFunc.argtypes = [ct.c_void_p, callback_type, ct.c_void_p]
            runtime.cudaLaunchHostFunc.restype = ct.c_int
            @callback_type
            def gate(_):
                gated.set()
                release.wait()
            symbol = "cugeo_raster_jpeg2000_affine_execution_close_v1"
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
                    with _CudaContext(context), streams[1], preparations[1].enqueue(**arguments[1]) as other:
                        np.testing.assert_array_equal(other.wait().get(), expected)
                    progressed.set()
                except BaseException as error:
                    failures.append(error)
            workers = []
            try:
                self.assertEqual(runtime.cudaLaunchHostFunc(streams[0].ptr, gate, None), 0)
                self.assertTrue(gated.wait(20), "caller stream did not reach its host gate")
                with mock.patch.object(library, symbol, observed):
                    workers.append(threading.Thread(target=drain))
                    workers[-1].start()
                    self.assertTrue(closing.wait(20), "close did not enter native stream drain")
                    workers.append(threading.Thread(target=other_work))
                    workers[-1].start()
                    self.assertTrue(progressed.wait(20), f"close blocked another pool owner: {failures}")
                    self.assertTrue(workers[0].is_alive())
            finally:
                release.set()
                for worker in workers:
                    worker.join(30)
            self.assertFalse(any(worker.is_alive() for worker in workers))
            self.assertEqual(failures, [])
            np.testing.assert_array_equal(arguments[0]["destination"].get(), expected)

    def test_native_window_failed_close_retains_lease_until_retry(self):
        import cupy as cp
        from cugeo.raster import _read_geometry
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster._ffi.errors import ErrorCode
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context
        from scripts.generate_jpeg2000_read_reference import build

        boundary = os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY")
        if not boundary:
            self.skipTest("requires registered real CUDA failure boundary")
        control = ct.CDLL(boundary)
        control.cugeo_test_event_destroy_failure.argtypes = [ct.c_uint]
        control.cugeo_test_event_destroy_failure.restype = None
        control.cugeo_test_event_query_failure.argtypes = [ct.c_uint]
        control.cugeo_test_event_query_failure.restype = None
        control.cugeo_test_stream_sync_failure.argtypes = [ct.c_uint]
        control.cugeo_test_stream_sync_failure.restype = None
        driver = ct.CDLL("libcuda.so.1")
        driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
        driver.cuCtxGetCurrent.restype = ct.c_int
        driver.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        driver.cuCtxSetCurrent.restype = ct.c_int
        root = Path(os.environ.get("CUGEO_RASTER_WINDOW_REFERENCE_DIR", ".local-evidence/window-sampling-reference"))
        case = next(c for c in build(root) if c["id"] == "raw_u8_c4_tiled.j2k/fractional_nearest")
        expected = np.asarray(case["expected"], dtype=case["dtype"])
        bands, height, width = expected.shape
        with cp.cuda.Stream(non_blocking=True) as stream, ExitStack() as owners:
            context = _current_cuda_context()
            device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=128 << 20, record_capacity=128))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
            pool = owners.enter_context(Jpeg2000Pool.create(context=context, device_resource=device,
                pinned_resource=pinned, decoder_lanes=1))
            source = owners.enter_context(Jpeg2000Source(case["source_file"]))
            request = _read_geometry.request(raster.windows.Window(*map(float, case["window"])),
                source.info, case["output_hw"], boundless=False, fill_value=None)
            prepared = owners.enter_context(source._prepare_window_device(geometry=request,
                destination_shape=case["output_hw"], context=_current_cuda_context(), stream=stream,
                max_compressed_bytes=1 << 20, resampling=raster.enums.Resampling.nearest,
                source_nodata=None, discard_levels=0, pool=pool))
            sb, sh, sw = prepared.scratch_shape
            arguments = [dict(decode_scratch=cp.empty((sh, sw, sb), dtype=expected.dtype).transpose(2, 0, 1),
                destination=cp.full((height, width, bands), 197, dtype=expected.dtype).transpose(2, 0, 1),
                status=cp.empty(height*width, dtype=cp.uint8), stream=stream) for _ in range(2)]
            execution = owners.enter_context(prepared.enqueue(**arguments[0]))
            execution.wait()
            control.cugeo_test_event_destroy_failure(1)
            try:
                with self.assertRaises(raster.CugeoRasterError) as caught:
                    execution.close()
                self.assertEqual(caught.exception.code, ErrorCode.CUDA_ERROR)
                self.assertFalse(execution.closed)
                with self.assertRaises(raster.CugeoRasterError) as busy:
                    prepared.enqueue(**arguments[1])
                self.assertEqual(busy.exception.code, ErrorCode.INVALID_ARGUMENT)
            finally:
                control.cugeo_test_event_destroy_failure(0)
            np.testing.assert_array_equal(arguments[1]["destination"].get(), 197)
            execution.close()
            self.assertTrue(execution.closed)
            np.testing.assert_array_equal(arguments[0]["destination"].get(), expected)
            with prepared.enqueue(**arguments[1]) as retried:
                np.testing.assert_array_equal(retried.wait().get(), expected)

            for observation in ("query", "wait", "close"):
                for cleanup_failure in (False, True):
                    with self.subTest(observation=observation, cleanup_failure=cleanup_failure):
                        execution = owners.enter_context(prepared.enqueue(**arguments[0]))
                        stream.synchronize()
                        control.cugeo_test_event_query_failure(2 if observation == "query" else 1)
                        try:
                            if observation != "close":
                                for observe in (getattr(execution, observation), execution.query, execution.wait):
                                    with self.assertRaises(raster.CugeoRasterError) as caught:
                                        observe()
                                    self.assertEqual(caught.exception.code, ErrorCode.CUDA_ERROR)
                                self.assertEqual(execution.explain()["device_completion"], "failed")
                            # docs/jpeg2000-prepared-lifecycle.md retains claims until safe close.
                            self.assertEqual(pool.info().leased_states, 1)
                            if cleanup_failure:
                                control.cugeo_test_stream_sync_failure(1)
                                self.assertEqual(driver.cuCtxSetCurrent(None), 0)
                                try:
                                    with self.assertRaises(raster.CugeoRasterError) as caught:
                                        execution.close()
                                    self.assertEqual(caught.exception.code, ErrorCode.CUDA_ERROR)
                                    current = ct.c_void_p()
                                    self.assertEqual(driver.cuCtxGetCurrent(ct.byref(current)), 0)
                                    self.assertIsNone(current.value)
                                finally:
                                    self.assertEqual(driver.cuCtxSetCurrent(context), 0)
                                    control.cugeo_test_stream_sync_failure(0)
                                self.assertFalse(execution.closed)
                                self.assertEqual(execution.explain()["device_completion"], "failed")
                                self.assertEqual(pool.info().leased_states, 1)
                                with self.assertRaises(raster.CugeoRasterError) as busy:
                                    prepared.enqueue(**arguments[1])
                                self.assertEqual(busy.exception.code, ErrorCode.INVALID_ARGUMENT)
                            self.assertEqual(driver.cuCtxSetCurrent(None), 0)
                            try:
                                execution.close()
                                current = ct.c_void_p()
                                self.assertEqual(driver.cuCtxGetCurrent(ct.byref(current)), 0)
                                self.assertIsNone(current.value)
                                execution.close()
                            finally:
                                self.assertEqual(driver.cuCtxSetCurrent(context), 0)
                            self.assertTrue(execution.closed)
                            self.assertEqual(pool.info().leased_states, 0)
                            with prepared.enqueue(**arguments[1]) as retried:
                                np.testing.assert_array_equal(retried.wait().get(), expected)
                            self.assertEqual(pool.info().leased_states, 0)
                        finally:
                            control.cugeo_test_event_query_failure(0)
                            control.cugeo_test_stream_sync_failure(0)

    def test_native_window_nodata_preservation_and_union_validity(self):
        import cupy as cp
        from cugeo.raster import _read_geometry
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context
        from scripts.generate_jpeg2000_read_reference import build

        root = Path(os.environ.get("CUGEO_RASTER_WINDOW_REFERENCE_DIR", ".local-evidence/window-sampling-reference"))
        ordinary = build(root)
        cases = json.loads((root / "reference.json").read_text())["validity_cases"]
        self.assertTrue(cases)
        cases.append(next(case for case in ordinary
            if case["id"] == "raw_u8_c4_tiled.j2k/boundless_partial"))
        for case in cases:
            expected = np.asarray(case["expected"], dtype=case["dtype"])
            bands, height, width = expected.shape
            with self.subTest(case=case.get("id", case["method"])), cp.cuda.Stream(non_blocking=True) as stream:
                with Jpeg2000Source(case["source_file"]) as source:
                    request = _read_geometry.request(raster.windows.Window(*map(float, case["window"])),
                        source.info, case["output"], boundless=case["boundless"], fill_value=case["fill"])
                    with source._prepare_window_device(geometry=request, destination_shape=case["output"],
                            context=_current_cuda_context(), stream=stream, max_compressed_bytes=1 << 20,
                            resampling=getattr(raster.enums.Resampling, case["method"]),
                            source_nodata=case.get("nodata"), discard_levels=0) as prepared:
                        sb, sh, sw = prepared.scratch_shape
                        scratch = cp.empty((sh, sw, sb), dtype=expected.dtype).transpose(2, 0, 1)
                        backing = cp.full((height, width+2, bands), 197, dtype=expected.dtype)
                        out = backing[:, 1:-1].transpose(2, 0, 1)
                        status = cp.full(height*width, 197, dtype=cp.uint8)
                        validity = cp.full((height*width+7)//8, 0xA5, dtype=cp.uint8)
                        with prepared.enqueue(decode_scratch=scratch, destination=out, status=status,
                                destination_validity=validity, stream=stream) as execution:
                            np.testing.assert_array_equal(execution.wait().get(), expected)
                        np.testing.assert_array_equal(status.get().reshape(height, width), case["status"])
                        bits = np.unpackbits(validity.get(), bitorder="little")
                        np.testing.assert_array_equal(bits[:height*width], (np.asarray(case["status"]) == 0).ravel())
                        initial = np.unpackbits(np.full(validity.size, 0xA5, dtype=np.uint8), bitorder="little")
                        np.testing.assert_array_equal(bits[height*width:], initial[height*width:])
                        np.testing.assert_array_equal(backing.get()[:, [0, -1]], 197)

    def test_native_window_ownership_context_and_early_close(self):
        import cupy as cp
        from cugeo.raster import _read_geometry
        from cugeo.raster._ffi.errors import ErrorCode
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context
        from scripts.generate_jpeg2000_read_reference import build

        root = Path(os.environ.get("CUGEO_RASTER_WINDOW_REFERENCE_DIR", ".local-evidence/window-sampling-reference"))
        cases = build(root)
        driver = ct.CDLL("libcuda.so.1")
        driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
        driver.cuCtxCreate_v2.restype = ct.c_int
        driver.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        driver.cuCtxSetCurrent.restype = ct.c_int
        driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
        driver.cuCtxDestroy_v2.restype = ct.c_int
        for case in cases:
            if case["id"] not in ("raw_u8_c4_tiled.j2k/fractional_nearest",
                                   "raw_u8_c4_tiled.j2k/boundless_wholly_outside_reduced"):
                continue
            expected = np.asarray(case["expected"], dtype=case["dtype"])
            bands, height, width = expected.shape
            with self.subTest(case=case["id"]), cp.cuda.Stream(non_blocking=True) as stream:
                context = _current_cuda_context()
                with Jpeg2000Source(case["source_file"]) as source:
                    request = _read_geometry.request(raster.windows.Window(*map(float, case["window"])),
                        source.info, case["output_hw"], boundless=case["boundless"], fill_value=case["fill"])
                    with source._prepare_window_device(geometry=request, destination_shape=case["output_hw"],
                            context=context, stream=stream, max_compressed_bytes=1 << 20,
                            resampling=raster.enums.Resampling.nearest, source_nodata=None,
                            discard_levels=case["selected_level"]) as prepared:
                        scratch = None
                        if prepared.scratch_shape:
                            sb, sh, sw = prepared.scratch_shape
                            scratch = cp.empty((sh, sw, sb), dtype=expected.dtype).transpose(2, 0, 1)
                        backing = cp.full((height, width+2, bands), 197, dtype=expected.dtype)
                        out = backing[:, 1:-1].transpose(2, 0, 1)
                        status = cp.full(height*width, 197, dtype=cp.uint8)
                        foreign = ct.c_void_p()
                        self.assertEqual(driver.cuCtxCreate_v2(ct.byref(foreign), 0, cp.cuda.runtime.getDevice()), 0)
                        try:
                            with self.assertRaises(raster.CugeoRasterError) as caught:
                                prepared.enqueue(decode_scratch=scratch, destination=out, status=status, stream=stream)
                            self.assertEqual(caught.exception.code, ErrorCode.INVALID_ARGUMENT)
                        finally:
                            self.assertEqual(driver.cuCtxDestroy_v2(foreign), 0)
                            self.assertEqual(driver.cuCtxSetCurrent(context), 0)
                        np.testing.assert_array_equal(backing.get(), 197)
                        with prepared.enqueue(decode_scratch=scratch, destination=out, status=status,
                                stream=stream) as execution:
                            with self.assertRaises(raster.CugeoRasterError) as busy:
                                prepared.enqueue(decode_scratch=scratch, destination=out, status=status, stream=stream)
                            self.assertEqual(busy.exception.code, ErrorCode.INVALID_ARGUMENT)
                            retained = weakref.ref(backing)
                            source.close()
                            prepared.close()
                            del backing, out, scratch, status
                            gc.collect()
                            self.assertIsNotNone(retained())
                            actual = execution.wait()
                            np.testing.assert_array_equal(actual.get(), expected)
                            del actual
                        gc.collect()
                        self.assertIsNone(retained())

    def test_excluded_geometry_refuses_before_device_writes(self):
        import cupy as cp

        path = "tests/data/jpeg2000/raw_u8_c4_tiled.j2k"
        cases = [
            dict(window=raster.windows.Window(1.25, 2.25, 8, 4), resampling=raster.enums.Resampling.bilinear),
            dict(window=raster.windows.Window(1.25, 2.25, 4, 8), resampling=raster.enums.Resampling.bilinear),
            dict(window=raster.windows.Window(-1, 1, 7, 4), resampling=raster.enums.Resampling.bilinear),
            dict(window=raster.windows.Window(-1, 1, 7, 4), boundless=True, resampling=raster.enums.Resampling.bilinear),
            dict(window=raster.windows.Window(.25, 1, 4, 4), boundless=True),
            dict(window=raster.windows.Window(0, 0, 0, 4)),
        ]
        with cp.cuda.Stream(non_blocking=True) as stream, raster.open(path) as source:
            backing = cp.full((4, 6, 4), 197, dtype=cp.uint8)
            out = backing[:, 1:-1].transpose(2, 0, 1)
            for options in cases:
                with self.subTest(options=options):
                    backing.fill(197)
                    with self.assertRaises(raster.UnsupportedError) as caught:
                        source.read(out=out, overview_policy="base", stream=stream, **options)
                    self.assertEqual(caught.exception.code, 2)
                    np.testing.assert_array_equal(backing.get(), 197)
            backing.fill(197)
            with self.assertRaises(ValueError):
                source.read(out=out, out_shape=out.shape, stream=stream)
            np.testing.assert_array_equal(backing.get(), 197)

    def test_in_bounds_explicit_fill_preserves_pixels_and_padding(self):
        import cupy as cp
        from osgeo import gdal
        import tempfile

        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        window = raster.windows.Window(0, 0, 4, 4)
        with tempfile.TemporaryDirectory() as directory:
            tiff = str(Path(directory) / "input.tif")
            image = gdal.GetDriverByName("GTiff").Create(tiff, 8, 8, 3, gdal.GDT_Byte)
            for band in range(3):
                image.GetRasterBand(band + 1).WriteArray(np.arange(64, dtype=np.uint8).reshape(8, 8) + band * 64)
            image = None
            for path in ("tests/data/jpeg2000/raw_u8_c4_tiled.j2k", tiff):
                expected = gdal.Open(path).ReadAsArray(0, 0, 4, 4)
                bands = expected.shape[0]
                with self.subTest(path=path), cp.cuda.Stream(non_blocking=True) as stream, raster.open(path) as source:
                    backing = cp.full((4, 6, bands), 197, dtype=expected.dtype)
                    out = backing[:, 1:-1].transpose(2, 0, 1)
                    actual, receipt = source.read(out=out, window=window, fill_value=17,
                                                  overview_policy="base", stream=stream, return_receipt=True)
                    self.assertIs(actual, out)
                    np.testing.assert_array_equal(out.get(stream=stream), expected)
                    np.testing.assert_array_equal(backing[:, (0, -1)].get(stream=stream), 197)
                    self.assertEqual(receipt.requested_window, window.flatten())
                    self.assertEqual(receipt.output_shape, out.shape)
                    self.assertEqual(receipt.output_bytes, expected.nbytes)
                    self.assertEqual(receipt.output_residency, "cuda-device")
                    self.assertTrue(receipt.synchronized)
                    self.assertFalse(receipt.fallback)

    def test_boundless_explicit_fill_preserves_pixels_and_padding(self):
        import cupy as cp
        from osgeo import gdal

        path = "tests/data/jpeg2000/raw_u8_c4_tiled.j2k"
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        oracle = gdal.Open(path)
        pixels = oracle.ReadAsArray()
        masks = np.stack([oracle.GetRasterBand(i).GetMaskBand().ReadAsArray()
                          for i in range(1, oracle.RasterCount + 1)])
        rows = (2 * np.arange(4) + 1) * oracle.RasterYSize // 8
        columns = (2 * np.arange(4) + 1) * oracle.RasterXSize // 8
        selected = pixels[:, rows[:, None], columns]
        expected_full = np.where(masks[:, rows[:, None], columns] != 0, selected, 17)
        expected_clipped = np.full((oracle.RasterCount, 4, 4), 1, dtype=np.uint8)
        expected_clipped[:, :, 1:] = pixels[:, :4, :3]
        window = raster.windows.Window(-1, 0, 4, 4)
        for options, expected in ((dict(boundless=True, fill_value=17), expected_full),
                                  (dict(window=window, boundless=True, fill_value=.5), expected_clipped)):
            with self.subTest(options=options), cp.cuda.Stream(non_blocking=True) as stream, raster.open(path) as source:
                backing = cp.full((4, 6, oracle.RasterCount), 197, dtype=np.uint8)
                out = backing[:, 1:-1].transpose(2, 0, 1)
                actual, receipt = source.read(out=out, overview_policy="base", stream=stream,
                                              return_receipt=True, **options)
                self.assertIs(actual, out)
                np.testing.assert_array_equal(out.get(stream=stream), expected)
                np.testing.assert_array_equal(backing[:, (0, -1)].get(stream=stream), 197)
                self.assertEqual(receipt.output_shape, out.shape)
                self.assertEqual(receipt.output_bytes, expected.nbytes)
                self.assertEqual(receipt.output_residency, "cuda-device")
                requested = window.flatten() if "window" in options else (0, 0, oracle.RasterXSize, oracle.RasterYSize)
                self.assertEqual(receipt.requested_window, requested)
                self.assertTrue(receipt.synchronized)
                self.assertFalse(receipt.fallback)

    def test_shared_pixels_status_validity_and_padding(self):
        import cupy as cp

        compared = values = 0
        excluded = []
        for case in records():
            if case["dtype"] not in ("uint8", "uint16", "float32") or not all(case["output_hw"]):
                continue
            nodata = None if case["nodata"] is None else float(case["nodata"])
            fill = float(case["fill"]) if case["fill"] is not None else (nodata if nodata is not None else 0)
            if math.isinf(fill):
                excluded.append(dict(case=case["id"], reason="arbitrary affine API excludes infinite fill"))
                continue
            if case["validity"] != "union":
                nodata = None
            expected = np.asarray(case["expected"], dtype=case["dtype"])
            source = np.asarray(case["source_values"], dtype=case["dtype"])
            bands, height, width = expected.shape
            coefficients = [float(Fraction(value)) for value in case["coordinate_map"]]
            with self.subTest(case=case["id"]), cp.cuda.Stream(non_blocking=True) as stream:
                device = cp.asarray(source)
                backing = cp.full((height, width + 2, bands), 197, dtype=source.dtype)
                destination = backing[:, 1:-1].transpose(2, 0, 1)
                status = cp.full(height * width, 197, dtype=cp.uint8)
                validity = cp.full((height * width + 7) // 8, 0xA5, dtype=cp.uint8)
                with closing(AffineWarp(source.shape, expected.shape, source.dtype,
                        Affine.from_gdal(*coefficients), resampling=getattr(raster.enums.Resampling, case["method"]),
                        source_nodata=nodata, output_fill=fill)) as plan:
                    with closing(plan.prepare_cuda()) as prepared:
                        with prepared.enqueue(device, destination, status, stream=stream,
                                destination_validity=validity) as execution:
                            self.assertIs(execution.wait()[0], destination)
                np.testing.assert_allclose(destination.get(), expected, rtol=0, atol=case["atol"], equal_nan=True)
                actual_status = status.get().reshape(height, width)
                np.testing.assert_array_equal(actual_status, case["status"])
                bits = np.unpackbits(validity.get(), bitorder="little")
                np.testing.assert_array_equal(bits[:height * width], (actual_status == 0).ravel())
                tail = np.unpackbits(np.array([0xA5], dtype=np.uint8), bitorder="little")
                if height * width % 8:
                    np.testing.assert_array_equal(bits[-(8 - height * width % 8):], tail[height * width % 8:])
                np.testing.assert_array_equal(backing[:, (0, -1)].get(), 197)
                compared += 1
                values += expected.size
        self.assertGreater(compared, 0)
        print(json.dumps(dict(shared_cases=compared, band_values=values, excluded=excluded)))

    def test_jpeg2000_ordinary_pixels_frames_identity_and_padding(self):
        import cupy as cp
        from scripts.generate_jpeg2000_read_reference import build, verify

        compared = values = 0
        root = Path(os.environ.get("CUGEO_RASTER_WINDOW_REFERENCE_DIR", ".local-evidence/window-sampling-reference"))
        root.mkdir(parents=True, exist_ok=True)
        cases = build(root)
        reference = root / "reference.json"
        original = reference.read_bytes()
        altered = json.loads(original)
        altered["cases"][0]["expected"][0][0][0] += 1
        reference.write_text(json.dumps(altered))
        try:
            with self.assertRaises(ValueError):
                verify(root)
        finally:
            reference.write_bytes(original)
        verify(root)
        for case in cases:
            expected = np.asarray(case["expected"], dtype=case["dtype"])
            bands, height, width = expected.shape
            modes = [(scalar, "auto") for scalar in ((False, True) if bands == 1 else (False,))]
            if case["id"] == "raw_u8_c4_tiled.j2k/boundless_partial":
                modes.append((False, 4))
            for scalar, partitions in modes:
                indexes = 1 if scalar else None
                wanted = expected[0] if scalar else expected
                with self.subTest(case=case["id"], scalar=scalar, partitions=partitions), cp.cuda.Stream(non_blocking=True) as stream:
                    backing = cp.full((height, width+2, bands), 197, dtype=expected.dtype)
                    view = backing[:, 1:-1].transpose(2, 0, 1)
                    out = view[0] if scalar else view
                    arguments = dict(indexes=indexes, window=raster.windows.Window(*map(float, case["window"])),
                        boundless=case["boundless"], fill_value=case["fill"],
                        resampling=getattr(raster.enums.Resampling, case["method"]), stream=stream,
                        discard_levels=case["discard_levels"], decoder_partitions=partitions, return_receipt=True)
                    with raster.open(case["source_file"]) as source:
                        returned, receipt = source.read(out=out, **arguments)
                        self.assertIs(returned, out)
                        shape = wanted.shape if case["output"] is not None else None
                        allocated, allocated_receipt = source.read(out_shape=shape, **arguments)
                        self.assertEqual(allocated.shape, wanted.shape)
                        if shape is None:
                            self.assertEqual(allocated.shape[-2:], tuple(case["rasterio_default_hw"]))
                        consumed = allocated.copy()
                    raw = np.asarray(case["raw"], dtype=np.float64)
                    if scalar:
                        raw = raw[0]
                    # Binary64 interpolation can straddle an integer half tie.
                    # Exact dyadic cases and stable rounding bins stay exact.
                    limits = np.iinfo(expected.dtype)
                    lower = np.clip(np.rint(raw-case["arithmetic_atol"]), limits.min, limits.max)
                    upper = np.clip(np.rint(raw+case["arithmetic_atol"]), limits.min, limits.max)
                    for actual in (out.get(), consumed.get()):
                        self.assertTrue(np.all((actual >= lower) & (actual <= upper)), case["id"])
                    np.testing.assert_array_equal(backing[:, (0, -1)].get(), 197)
                    self.assertEqual(receipt.requested_window, tuple(map(float, case["window"])))
                    self.assertEqual(receipt.effective_window, tuple(float(Fraction(v)) for v in case["effective"]))
                    self.assertEqual(receipt.source_resolution_level, case["selected_level"])
                    self.assertEqual(receipt.source_resolution_shape, tuple(case["selected_shape"]))
                    for observed in (receipt, allocated_receipt):
                        # The Python API receipt contract distinguishes sampling
                        # from direct copies; the sampler also executes no-decode fills.
                        self.assertTrue(observed.resampling_executed)
                        self.assertEqual(observed.executed_sampling, case["method"])
                        self.assertIsNotNone(observed.sampling_destination_to_source)
                        np.testing.assert_allclose(observed.sampling_destination_to_source,
                            [float(Fraction(v)) for v in case["selected_map"]], rtol=0, atol=1e-14)
                    self.assertTrue(receipt.synchronized)
                    self.assertFalse(receipt.fallback)
                    self.assertEqual(receipt.decoded_pixel_host_round_trip_bytes, 0)
                    self.assertEqual(allocated_receipt.source_resolution_level, receipt.source_resolution_level)
                    # Wholly outside footprints require no decode; an intersecting
                    # footprint can still map every output center outside the source.
                    x, y, w, h = map(Fraction, case["window"])
                    sh, sw = case["source_shape"]
                    for observed in (receipt, allocated_receipt):
                        if x >= sw or y >= sh or x+w <= 0 or y+h <= 0:
                            self.assertIsNone(observed.decode_window)
                            self.assertEqual(observed.decoded_bytes, 0)
                            self.assertIsNone(observed.foreign_device_capacity_bytes)
                            self.assertIsNone(observed.foreign_device_high_water_bytes)
                            self.assertIsNone(observed.foreign_pinned_capacity_bytes)
                            self.assertIsNone(observed.foreign_pinned_high_water_bytes)
                        else:
                            self.assertIsNotNone(observed.decode_window)
                            self.assertGreater(observed.decoded_bytes, 0)
                            if partitions == 4:
                                self.assertEqual(observed.decode_window, tuple(case["donor_roi"]))
                    compared += 1
                    values += wanted.size * 2
        self.assertGreater(compared, 0)
        print(json.dumps(dict(jpeg2000_case_modes=compared, band_values=values, reference=str(reference))))

        from osgeo import gdal

        for path, level in sorted({(case["source_file"], case["selected_level"]) for case in cases}):
            oracle = gdal.Open(path)
            expected = np.stack([(oracle.GetRasterBand(band).GetOverview(level-1) if level
                                  else oracle.GetRasterBand(band)).ReadAsArray()
                                 for band in range(1, oracle.RasterCount+1)])
            for scalar in ((False, True) if oracle.RasterCount == 1 else (False,)):
                with self.subTest(copy=path, level=level, scalar=scalar), cp.cuda.Stream(non_blocking=True) as stream:
                    wanted = expected[0] if scalar else expected
                    backing = cp.full((*wanted.shape[:-1], wanted.shape[-1]+2), 197, dtype=wanted.dtype)
                    out = backing[..., 1:-1]
                    with raster.open(path) as source:
                        arguments = dict(indexes=1 if scalar else None, discard_levels=level,
                            stream=stream, return_receipt=True)
                        returned, receipt = source.read(out=out, **arguments)
                        allocated, allocated_receipt = source.read(out_shape=wanted.shape, **arguments)
                    self.assertIs(returned, out)
                    np.testing.assert_array_equal(out.get(), wanted)
                    np.testing.assert_array_equal(allocated.get(), wanted)
                    np.testing.assert_array_equal(backing[..., (0, -1)].get(), 197)
                    for observed in (receipt, allocated_receipt):
                        self.assertFalse(observed.resampling_executed)
                        self.assertIsNone(observed.executed_sampling)
                        self.assertIsNone(observed.sampling_destination_to_source)
                        self.assertEqual(observed.source_resolution_level, level)
                        self.assertEqual(observed.source_resolution_shape, expected.shape[-2:])
