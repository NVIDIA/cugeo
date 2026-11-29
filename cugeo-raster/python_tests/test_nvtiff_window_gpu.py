# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand real nvTIFF integration with the shared independent pixel oracle."""

from contextlib import closing
from fractions import Fraction
import ctypes as ct
import gc
import json
import os
import sys
from pathlib import Path
import unittest
from unittest import mock
import weakref

import numpy as np

import cugeo.raster as raster


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_NVTIFF_WINDOW_GPU") == "1",
                     "requires admitted GPU and nvTIFF sampling build")
class NvTiffWindowGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.generate_nvtiff_read_reference import build
        cls.root = Path(os.environ.get("CUGEO_RASTER_NVTIFF_WINDOW_REFERENCE_DIR",
                                       ".local-evidence/nvtiff-window-reference"))
        cls.cases = build(cls.root)

    def test_ordinary_pixels_frames_identity_and_padding(self):
        import cupy as cp
        modes = values = 0
        for case in self.cases:
            expected = np.asarray(case["expected"], dtype=case["dtype"])
            bands, h, w = expected.shape
            for scalar in ((False, True) if bands == 1 else (False,)):
                wanted = expected[0] if scalar else expected
                with self.subTest(case=case["id"], scalar=scalar), cp.cuda.Stream(non_blocking=True) as stream:
                    backing = cp.full((h, w+2, bands), 197, dtype=case["dtype"])
                    view = backing[:, 1:-1].transpose(2, 0, 1)
                    out = view[0] if scalar else view
                    args = dict(indexes=1 if scalar else None,
                        window=raster.windows.Window(*map(float, case["window"])),
                        boundless=case["boundless"], fill_value=case["fill"],
                        resampling=getattr(raster.enums.Resampling, case["method"]), stream=stream,
                        return_receipt=True)
                    with raster.open(case["source_file"]) as source:
                        returned, receipt = source.read(out=out, **args)
                        self.assertIs(returned, out)
                        allocated, allocated_receipt = source.read(
                            out_shape=wanted.shape if case["output"] is not None else None, **args)
                        consumer = allocated.copy()
                    self.assertEqual(allocated.shape, wanted.shape)
                    if case["output"] is None:
                        self.assertEqual(allocated.shape[-2:], tuple(case["rasterio_default_hw"]))
                    raw = np.asarray(case["raw"], dtype=np.float64)
                    if scalar:
                        raw = raw[0]
                    lower = np.clip(np.rint(raw-case["arithmetic_atol"]), 0, np.iinfo(case["dtype"]).max)
                    upper = np.clip(np.rint(raw+case["arithmetic_atol"]), 0, np.iinfo(case["dtype"]).max)
                    for actual in (out.get(), consumer.get()):
                        self.assertTrue(np.all((actual >= lower) & (actual <= upper)), case["id"])
                    np.testing.assert_array_equal(backing[:, (0, -1)].get(), 197)
                    self.assertEqual(receipt.requested_window, tuple(map(float, case["window"])))
                    x, y, span_x, span_y = map(Fraction, case["effective"])
                    np.testing.assert_allclose(receipt.effective_window,
                        list(map(float, (x, y, span_x, span_y))), rtol=0, atol=1e-12)
                    if case["donor_roi"] is not None:
                        dx, dy, dw, dh = case["donor_roi"]
                        rx, ry, rw, rh = receipt.decode_window
                        self.assertTrue(rx <= dx and ry <= dy and
                                        dx+dw <= rx+rw and dy+dh <= ry+rh)
                    self.assertEqual(receipt.source_resolution_shape, tuple(case["source_hw"]))
                    self.assertFalse(receipt.fallback)
                    # Array/window receipts expose actual staging and decoder absence.
                    if case["id"].split("/")[-1] != "direct":
                        self.assertEqual(receipt.resampling_executed, receipt.decode_window is not None)
                        np.testing.assert_allclose(receipt.sampling_destination_to_source,
                            list(map(float, (x, span_x/w, 0, y, 0, span_y/h))), rtol=0, atol=1e-12)
                        self.assertEqual(receipt.executed_sampling,
                            "nearest" if min(case["source_hw"]) == 1 else case["method"])
                        self.assertEqual(receipt.device_to_host_bytes, 0 if receipt.decode_window is None else None)
                        self.assertEqual(receipt.decoded_pixel_host_round_trip_bytes, 0)
                        self.assertGreater(receipt.intermediate_device_allocation_count, 0)
                        if case["id"].endswith("/boundless_outside"):
                            self.assertIsNone(receipt.decode_window)
                            self.assertEqual(receipt.codec, "none")
                            self.assertEqual(receipt.decoded_bytes, 0)
                        else:
                            self.assertIsNotNone(receipt.decode_window)
                            rx, ry, rw, rh = receipt.decode_window
                            sh, sw = case["source_hw"]
                            self.assertTrue(0 <= rx < rx+rw <= sw and 0 <= ry < ry+rh <= sh)
                            self.assertEqual(receipt.decoded_bytes, rw*rh*bands*np.dtype(case["dtype"]).itemsize)
                    self.assertEqual(allocated_receipt.requested_window, receipt.requested_window)
                    modes += 1
                    values += wanted.size * 2
        self.assertGreater(modes, 0)
        print(json.dumps(dict(nvtiff_case_modes=modes, band_values=values)))

    def test_byte_full_windows_bands_and_prepared(self):
        import cupy as cp
        from osgeo import gdal
        from scripts.fetch_quickstart_sample import fetch
        from cugeo.raster.lowlevel import RasterSource

        sample = fetch(self.root / "quickstart")
        generated = Path(next(c for c in self.cases if c["id"] == "c3_byte/direct")["source_file"])
        for path in (sample, generated):
            oracle = gdal.OpenEx(str(path), allowed_drivers=["GTiff"])
            expected = oracle.ReadAsArray()
            transform = oracle.GetGeoTransform(can_return_null=True)
            epsg = oracle.GetSpatialRef().GetAuthorityCode(None) if oracle.GetSpatialRef() else None
            nodata = oracle.GetRasterBand(1).GetNoDataValue()
            oracle = None
            _, h, w = expected.shape
            windows = (None, raster.windows.Window(1, 3, 7, 5),
                       raster.windows.Window(w-3, h-2, 3, 2))
            with self.subTest(source=path.name), cp.cuda.Stream(non_blocking=True) as stream, stream:
                with raster.open(path) as source:
                    self.assertEqual(source.dtypes, ("uint8",)*3)
                    self.assertEqual(source.nodata, nodata)
                    if transform:
                        self.assertEqual(source.transform.to_gdal(), transform)
                    if epsg:
                        self.assertEqual(source.crs.to_epsg(), int(epsg))
                    if transform:
                        coordinates = cp.asarray([(transform[0] + (col+.5)*transform[1],
                                                   transform[3] + (row+.5)*transform[5])
                                                  for row, col in ((200, 200), (201, 202), (200, 200))])
                        sampled = source.sample(coordinates, indexes=[3, 1, 3], stream=stream)
                        np.testing.assert_array_equal(sampled.get(),
                            expected[[2, 0, 2]][:, [200, 201, 200], [200, 202, 200]].T)
                    for window in windows:
                        x, y, width, height = (0, 0, w, h) if window is None else window.flatten()
                        wanted = expected[:, y:y+height, x:x+width]
                        allocated = source.read(window=window, stream=stream)
                        self.assertEqual(allocated.dtype, cp.uint8)
                        self.assertEqual(allocated.shape, wanted.shape)
                        # The array contract fixes CHW axes; strides describe BIP storage.
                        self.assertEqual(allocated.strides, (1, width*3, 3))
                        np.testing.assert_array_equal(allocated.get(), wanted)
                        for indexes in (None, 2, [3, 1, 3]):
                            selected = wanted if indexes is None else wanted[1] if indexes == 2 else wanted[[2, 0, 2]]
                            count = 1 if indexes == 2 else selected.shape[0]
                            backing = cp.full((height, width+2, count), 197, dtype=cp.uint8)
                            out = backing[:, 1:-1].transpose(2, 0, 1)
                            if indexes == 2:
                                out = out[0]
                            returned = source.read(indexes=indexes, window=window, out=out, stream=stream)
                            self.assertIs(returned, out)
                            np.testing.assert_array_equal(out.get(), selected)
                            np.testing.assert_array_equal(backing[:, (0, -1)].get(), 197)
                source = RasterSource(path)
                prepared = source.prepare_nvtiff(stream=stream)
                for window in windows:
                    x, y, width, height = (0, 0, w, h) if window is None else window.flatten()
                    backing = cp.full((height, width+2, 3), 197, dtype=cp.uint8)
                    out = backing[:, 1:-1].transpose(2, 0, 1)
                    for _ in range(2):
                        with prepared.decode_into(out, window=window) as execution:
                            execution.wait()
                        np.testing.assert_array_equal(out.get(), expected[:, y:y+height, x:x+width])
                        np.testing.assert_array_equal(backing[:, (0, -1)].get(), 197)
                with self.assertRaises(ValueError):
                    prepared.decode_into(cp.empty((3, h, w), dtype=cp.uint16))
                with self.assertRaises(raster.UnsupportedError):
                    prepared.decode_into(cp.empty((3, h, w), dtype=cp.uint8))
                execution = prepared.decode_into(out, window=windows[-1])
                source.close()
                prepared.close()
                with execution:
                    execution.wait()
                    np.testing.assert_array_equal(out.get(), expected[:, -2:, -3:])

    def test_byte_multi_region_typed_extent_and_accounting(self):
        from contextlib import ExitStack
        import cupy as cp
        from osgeo import gdal
        from cugeo.raster.io import nvtiff
        from cugeo.raster.io.jpeg2000 import _current_cuda_context

        case = next(c for c in self.cases if c["id"] == "c3_byte/direct")
        oracle = gdal.OpenEx(case["source_file"], allowed_drivers=["GTiff"])
        expected = oracle.ReadAsArray()
        oracle = None
        with ExitStack() as owners:
            stream = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            owners.enter_context(stream)
            source = owners.enter_context(raster.open(case["source_file"]))
            windows = (raster.windows.Window(1, 3, 7, 5), raster.windows.Window(16, 15, 3, 2))
            backings = [cp.full((w.height, w.width+2, 3), 197, dtype=cp.uint8) for w in windows]
            outputs = [b[:, 1:-1].transpose(2, 0, 1) for b in backings]
            requests = [nvtiff.DeviceReadRequest(i, w, out) for i, (w, out) in enumerate(zip(windows, outputs))]
            plan = owners.enter_context(nvtiff.plan_device_reads(source, [r.specification() for r in requests]))
            # The public plan/receipt contract counts sample bytes, not row capacity.
            self.assertEqual(plan.info.logical_output_bytes, sum(out.size for out in outputs))
            self.assertEqual(plan.explain()["sample_type"], "uint8")
            resources = [owners.enter_context(raster.cuda.MemoryResource.cuda_async_pool(
                cuda_context=_current_cuda_context(), device_ordinal=0, capacity_bytes=64 << 20,
                record_capacity=1024, residency=residency)) for residency in ("cuda-device", "pinned-host")]
            admission = owners.enter_context(raster.cuda.MemoryAdmission(256 << 20, 8))
            prepared = owners.enter_context(plan.prepare(stream=stream, device_resource=resources[0],
                pinned_resource=resources[1], admission=admission))
            for _ in range(2):
                with prepared.enqueue(requests) as execution:
                    results, receipt = execution.wait()
                self.assertEqual([r.output_bytes for r in results], [out.size for out in outputs])
                for w, out, backing in zip(windows, outputs, backings):
                    x, y, width, height = w.flatten()
                    np.testing.assert_array_equal(out.get(), expected[:, y:y+height, x:x+width])
                    np.testing.assert_array_equal(backing[:, (0, -1)].get(), 197)

    def test_plain_array_consumer_default_stream_and_empty(self):
        import cupy as cp
        for name in ("c3_strips/bilinear_up", "c1_tiles/boundless_outside"):
            case = next(c for c in self.cases if c["id"] == name)
            expected = np.asarray(case["expected"], dtype=case["dtype"])
            for selected in (cp.cuda.Stream.null, cp.cuda.Stream(non_blocking=True)):
                with self.subTest(case=name, stream=selected.ptr), selected:
                    with raster.open(case["source_file"]) as source:
                        actual = source.read(window=raster.windows.Window(*map(float, case["window"])),
                            out_shape=expected.shape, boundless=case["boundless"],
                            fill_value=case["fill"], resampling=getattr(raster.enums.Resampling, case["method"]),
                            stream=selected)
                        consumed = actual.copy()
                    raw = np.asarray(case["raw"])
                    np.testing.assert_array_equal(consumed.get(), np.rint(raw).astype(np.uint16))
            with raster.open(case["source_file"]) as source:
                empty, receipt = source.read(window=raster.windows.Window(0, 0, 0, 3), return_receipt=True)
                self.assertEqual(empty.shape, (expected.shape[0], 3, 0))
                self.assertFalse(receipt.synchronized)

    def _native(self, case, stream):
        import cupy as cp
        from cugeo.raster import _read_geometry
        from cugeo.raster.io._tiff_sampling import _TiffWindowPrepared
        source = raster.open(case["source_file"])
        request = _read_geometry.request(raster.windows.Window(*map(float, case["window"])),
            source.metadata.images[0], case["output_hw"], boundless=case["boundless"], fill_value=case["fill"])
        prepared = _TiffWindowPrepared(source._source, request, getattr(raster.enums.Resampling, case["method"]), stream)
        s = prepared._receipt.scratch
        scratch = cp.empty((s.height, s.width, s.bands), dtype=case["dtype"]).transpose(2, 0, 1) if s.extent_bytes else None
        expected = np.asarray(case["expected"], dtype=case["dtype"])
        b, h, w = expected.shape
        backing = cp.full((h, w+2, b), 197, dtype=case["dtype"])
        out = backing[:, 1:-1].transpose(2, 0, 1)
        status = cp.full(h*w, 197, dtype=cp.uint8)
        validity = cp.full((h*w+7)//8, 0xA5, dtype=cp.uint8)
        return source, prepared, scratch, backing, out, status, validity

    def test_native_validity_context_lifetime_and_retry(self):
        import cupy as cp
        from cugeo.raster.io.jpeg2000 import _current_cuda_context
        boundary = ct.CDLL(os.environ["CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY"])
        boundary.cugeo_test_nvtiff_close_failure.argtypes = [ct.c_uint]
        driver = ct.CDLL("libcuda.so.1")
        for symbol, args in (("cuCtxCreate_v2", [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]),
                             ("cuCtxDestroy_v2", [ct.c_void_p]), ("cuCtxSetCurrent", [ct.c_void_p])):
            getattr(driver, symbol).argtypes = args
            getattr(driver, symbol).restype = ct.c_int
        for name in ("c3_byte_nodata/bilinear_up", "c3_nodata/bilinear_up", "c1_nodata/boundless_default", "c1_tiles/boundless_outside"):
            case = next(c for c in self.cases if c["id"] == name)
            with self.subTest(case=name), cp.cuda.Stream(non_blocking=True) as stream:
                source, prepared, scratch, backing, out, status, validity = self._native(case, stream)
                context = _current_cuda_context()
                foreign = ct.c_void_p()
                self.assertEqual(driver.cuCtxCreate_v2(ct.byref(foreign), 0, 0), 0)
                try:
                    with self.assertRaises(raster.CugeoRasterError) as caught:
                        prepared.enqueue(scratch, out, status, validity)
                    self.assertEqual(caught.exception.code, 1)
                finally:
                    self.assertEqual(driver.cuCtxDestroy_v2(foreign), 0)
                    self.assertEqual(driver.cuCtxSetCurrent(context), 0)
                np.testing.assert_array_equal(backing.get(), 197)
                execution = prepared.enqueue(scratch, out, status, validity)
                retained = weakref.ref(backing)
                boundary.cugeo_test_nvtiff_close_failure(1)
                try:
                    with self.assertRaises(raster.CugeoRasterError) as caught:
                        execution.close()
                    self.assertEqual(caught.exception.code, 6)
                    with self.assertRaises(raster.CugeoRasterError) as busy:
                        prepared.enqueue(scratch, out, status, validity)
                    self.assertEqual(busy.exception.code, 1)
                finally:
                    boundary.cugeo_test_nvtiff_close_failure(0)
                execution.wait()
                np.testing.assert_array_equal(status.get().reshape(case["output_hw"]), case["status"])
                bits = np.unpackbits(validity.get(), bitorder="little")
                pixels = status.size
                np.testing.assert_array_equal(bits[:pixels], (np.asarray(case["status"]) == 0).ravel())
                initial = np.unpackbits(np.full(validity.size, 0xA5, dtype=np.uint8), bitorder="little")
                np.testing.assert_array_equal(bits[pixels:], initial[pixels:])
                source.close()
                prepared.close()
                del out, scratch, status, validity, backing
                gc.collect()
                self.assertIsNotNone(retained())
                actual = retained().get()[:, 1:-1].transpose(2, 0, 1)
                np.testing.assert_allclose(actual, case["expected"], rtol=0, atol=0)
                execution.close()
                gc.collect()
                self.assertIsNone(retained())

        case = next(c for c in self.cases if c["id"] == "c3_byte/bilinear_unit")
        boundary.cugeo_test_nvtiff_query_failure.argtypes = [ct.c_uint]
        boundary.cugeo_test_nvtiff_wait_failure.argtypes = [ct.c_uint]
        for recover_observation in (True, False):
            with self.subTest(recover_observation=recover_observation), cp.cuda.Stream(non_blocking=True) as stream:
                source, prepared, scratch, backing, out, status, validity = self._native(case, stream)
                execution = prepared.enqueue(scratch, out, status, validity)
                try:
                    stream.synchronize()
                    boundary.cugeo_test_nvtiff_query_failure(1)
                    for observe in (execution.query, execution.wait, execution.query, execution.wait):
                        with self.assertRaises(raster.CugeoRasterError) as caught:
                            observe()
                        self.assertEqual(caught.exception.code, 6)
                    np.testing.assert_array_equal(out.get(), case["expected"])
                    np.testing.assert_array_equal(backing.get()[:, (0, -1)], 197)
                    np.testing.assert_array_equal(status.get().reshape(case["output_hw"]), case["status"])
                    with self.assertRaises(raster.CugeoRasterError) as busy:
                        prepared.enqueue(scratch, out, status, validity)
                    self.assertEqual(busy.exception.code, 1)
                    if recover_observation:
                        boundary.cugeo_test_nvtiff_query_failure(0)
                        self.assertTrue(execution.query())
                        self.assertEqual(execution.explain()["device_completion"], "failed")
                    if not recover_observation:
                        boundary.cugeo_test_nvtiff_wait_failure(1)
                        try:
                            with self.assertRaises(raster.CugeoRasterError) as drain:
                                execution.close()
                            self.assertEqual(drain.exception.code, 6)
                            with self.assertRaises(raster.CugeoRasterError) as busy:
                                prepared.enqueue(scratch, out, status, validity)
                            self.assertEqual(busy.exception.code, 1)
                            np.testing.assert_array_equal(out.get(), case["expected"])
                        finally:
                            boundary.cugeo_test_nvtiff_wait_failure(0)
                    try:
                        execution.close()
                    except raster.CugeoRasterError as error:
                        self.fail(f"safe decoder close was blocked by observation failure: code {error.code}")
                    boundary.cugeo_test_nvtiff_query_failure(0)
                    with closing(prepared.enqueue(scratch, out, status, validity)) as reused:
                        reused.wait()
                        np.testing.assert_array_equal(out.get(), case["expected"])
                    retained = weakref.ref(backing)
                    del out, scratch, status, validity, backing
                    gc.collect()
                    self.assertIsNone(retained())
                finally:
                    boundary.cugeo_test_nvtiff_wait_failure(0)
                    boundary.cugeo_test_nvtiff_query_failure(0)
                    execution.close()
                    prepared.close()
                    source.close()

    def test_partial_submission_drains_and_reuses(self):
        import cupy as cp
        boundary = ct.CDLL(os.environ["CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY"])
        boundary.cugeo_test_nvtiff_sampling_record_failure.argtypes = [ct.c_size_t]
        case = next(c for c in self.cases if c["id"] == "c3_byte/bilinear_unit")
        with cp.cuda.Stream(non_blocking=True) as stream:
            source, prepared, scratch, backing, out, status, validity = self._native(case, stream)
            try:
                boundary.cugeo_test_nvtiff_sampling_record_failure(stream.ptr)
                with self.assertRaises(raster.CugeoRasterError) as caught:
                    prepared.enqueue(scratch, out, status, validity)
                self.assertEqual(caught.exception.code, 6)
                with closing(prepared.enqueue(scratch, out, status, validity)) as execution:
                    execution.wait()
                np.testing.assert_array_equal(out.get(), case["expected"])
            finally:
                prepared.close()
                source.close()

        from cugeo.raster import _layout_cuda
        from cugeo.raster.io import _reader_cuda, _tiff_sampling
        primary = raster.CugeoRasterError("managed read wait")
        primary.code = 6
        cleanup = raster.CugeoRasterError("managed execution close")
        cleanup.code = 6
        executions, preparations, allocations = [], [], []
        real_prepare = _tiff_sampling._TiffWindowPrepared
        real_enqueue = real_prepare.enqueue
        real_allocate = _layout_cuda.CudaLayoutCopy.allocate_bip

        def prepare(*args, **kwargs):
            value = real_prepare(*args, **kwargs)
            preparations.append(value)
            return value

        def enqueue(prepared, *args, **kwargs):
            value = real_enqueue(prepared, *args, **kwargs)
            executions.append(value)
            return value

        def allocate(plan, *args, **kwargs):
            value = real_allocate(plan, *args, **kwargs)
            allocations.append(value)
            return value

        expected = np.asarray(case["expected"], dtype=case["dtype"])
        b, h, w = expected.shape
        with cp.cuda.Stream.null, raster.open(case["source_file"]) as source:
            backing = cp.full((h, w+2, b), 197, dtype=case["dtype"])
            out = backing[:, 1:-1].transpose(2, 0, 1)
            try:
                with (mock.patch.object(_tiff_sampling, "_TiffWindowPrepared", side_effect=prepare),
                      mock.patch.object(real_prepare, "enqueue", enqueue),
                      mock.patch.object(_layout_cuda.CudaLayoutCopy, "allocate_bip", allocate),
                      mock.patch.object(_tiff_sampling._TiffWindowExecution, "wait", side_effect=primary),
                      mock.patch.object(_tiff_sampling._TiffWindowExecution, "close", side_effect=cleanup)):
                    with self.assertRaises(raster.CugeoRasterError) as caught:
                        source.read(out=out, stream=0, return_receipt=True,
                            window=raster.windows.Window(*map(float, case["window"])),
                            resampling=raster.enums.Resampling.bilinear)
                self.assertIs(caught.exception, primary)
                self.assertEqual(caught.exception.code, 6)
                self.assertTrue(any(str(cleanup) in note for note in primary.__notes__))
                self.assertTrue(executions and preparations and allocations)
                self.assertTrue(executions[0]._handle and preparations[0]._handle)
                self.assertTrue(all(owner.__cuda_array_interface__["data"][0] for owner in allocations))
                executions[0].wait()
                np.testing.assert_array_equal(out.get(), expected)
                np.testing.assert_array_equal(backing.get()[:, (0, -1)], 197)
            finally:
                resources = _reader_cuda._ReadResources(
                    preparations[0] if preparations else None, allocations)
                _reader_cuda._close_read(executions[0] if executions else None,
                                          (resources,), sys.exception())
            self.assertFalse(executions[0]._handle or preparations[0]._handle)
            for owner in allocations:
                with self.assertRaises(raster.CugeoRasterError):
                    _ = owner.__cuda_array_interface__

    def test_source_and_preparation_close_before_execution_wait(self):
        import cupy as cp

        for name in ("c3_byte/bilinear_unit", "c3_strips/bilinear_unit", "c1_tiles/boundless_outside"):
            case = next(c for c in self.cases if c["id"] == name)
            with self.subTest(case=name), cp.cuda.Stream(non_blocking=True) as stream:
                source, prepared, scratch, backing, out, status, validity = self._native(case, stream)
                with closing(prepared.enqueue(scratch, out, status, validity)) as execution:
                    retained = weakref.ref(backing)
                    source.close()
                    prepared.close()
                    del source, prepared, scratch, backing, out, status, validity
                    gc.collect()
                    self.assertIsNotNone(retained())
                    execution.wait()
                    actual = retained().get()[:, 1:-1].transpose(2, 0, 1)
                    np.testing.assert_array_equal(actual, case["expected"])
                gc.collect()
                self.assertIsNone(retained())

    def test_excluded_geometries_and_profiles_preserve_output(self):
        import cupy as cp
        case = next(c for c in self.cases if c["id"] == "c3_strips/bilinear_unit")
        from osgeo import gdal
        for profile in ("c3_strips", "c3_nodata"):
            positive = next(c for c in self.cases if c["id"] == profile + "/bilinear_unit")
            oracle = gdal.OpenEx(positive["source_file"], allowed_drivers=["GTiff"])
            pixels = oracle.ReadAsArray(0, 0, 4, 4)
            masks = np.stack([oracle.GetRasterBand(band + 1).GetMaskBand().ReadAsArray(0, 0, 4, 4)
                              for band in range(oracle.RasterCount)])
            expected = np.where(masks == 0, 17, pixels)
            oracle = None
            with self.subTest(admitted_bounded_fill=profile), cp.cuda.Stream(non_blocking=True) as stream, \
                 raster.open(positive["source_file"]) as source:
                backing = cp.full((4, 6, 3), 197, dtype=case["dtype"])
                out = backing[:, 1:-1].transpose(2, 0, 1)
                mask_backing = cp.full((4, 6, 3), 91, dtype=cp.uint8)
                mask_out = mask_backing[:, 1:-1].transpose(2, 0, 1)
                returned, _ = source.read(out=out, stream=stream, window=raster.windows.Window(0, 0, 4, 4),
                                           fill_value=17, return_receipt=True)
                self.assertIs(returned, out)
                returned_masks, _ = source.read_masks(out=mask_out, stream=stream,
                    window=raster.windows.Window(0, 0, 4, 4), return_receipt=True)
                self.assertIs(returned_masks, mask_out)
                wanted = np.full(backing.shape, 197, dtype=case["dtype"])
                wanted[:, 1:-1] = expected.transpose(1, 2, 0)
                np.testing.assert_array_equal(backing.get(), wanted)
                wanted_masks = np.full(mask_backing.shape, 91, dtype=np.uint8)
                wanted_masks[:, 1:-1] = masks.transpose(1, 2, 0)
                np.testing.assert_array_equal(mask_backing.get(), wanted_masks)
        oracle = gdal.OpenEx(case["source_file"], allowed_drivers=["GTiff"])
        pixels = oracle.ReadAsArray(0, 0, 3, 4)
        oracle = None
        with cp.cuda.Stream(non_blocking=True) as stream, raster.open(case["source_file"]) as source:
            backing = cp.full((4, 6, 3), 197, dtype=case["dtype"])
            out = backing[:, 1:-1].transpose(2, 0, 1)
            returned = source.read(out=out, stream=stream,
                window=raster.windows.Window(-1, 0, 4, 4), boundless=True, fill_value=.5)
            self.assertIs(returned, out)
            wanted = np.full((4, 6, 3), 197, dtype=case["dtype"])
            wanted[:, 1] = 1
            wanted[:, 2:-1] = pixels.transpose(1, 2, 0)
            np.testing.assert_array_equal(backing.get(), wanted)
        cases = [dict(window=raster.windows.Window(1.25, 2.25, 8, 4), resampling=raster.enums.Resampling.bilinear),
                 dict(window=raster.windows.Window(0, 0, 8, 4), resampling=raster.enums.Resampling.bilinear),
                 dict(window=raster.windows.Window(0, 0, 4, 8), resampling=raster.enums.Resampling.bilinear),
                 dict(window=raster.windows.Window(1.25, 2.25, 4, 8), resampling=raster.enums.Resampling.bilinear),
                 dict(window=raster.windows.Window(-1, 0, 4, 4), boundless=True, resampling=raster.enums.Resampling.bilinear),
                 dict(window=raster.windows.Window(.25, 0, 4, 4), boundless=True),
                 dict(window=raster.windows.Window(0, 0, 0, 4))]
        with cp.cuda.Stream(non_blocking=True) as stream, raster.open(case["source_file"]) as source:
            backing = cp.full((4, 6, 3), 197, dtype=case["dtype"])
            out = backing[:, 1:-1].transpose(2, 0, 1)
            for args in cases:
                with self.subTest(args=args):
                    with self.assertRaises(raster.UnsupportedError) as caught:
                        source.read(out=out, stream=stream, **args)
                    self.assertEqual(caught.exception.code, 2)
                    np.testing.assert_array_equal(backing.get(), 197)
            with self.assertRaises(ValueError):
                source.read(out=out, out_shape=out.shape, stream=stream)
            np.testing.assert_array_equal(backing.get(), 197)
        for name in ("deflate_tile16_p1.tif", "lzw_tile16_p2.tif"):
            path = Path("tests/data/nvtiff_c1") / name
            oracle = gdal.OpenEx(str(path), allowed_drivers=["GTiff"])
            band = oracle.GetRasterBand(1)
            pixels = band.ReadAsArray(0, 0, 4, 4)
            masks = band.GetMaskBand().ReadAsArray(0, 0, 4, 4)
            outside_fill = band.GetNoDataValue()
            outside_fill = 0 if outside_fill is None else outside_fill
            source_hw = (oracle.RasterYSize, oracle.RasterXSize)
            oracle = band = None
            for outside in (False, True):
                expected = np.full_like(pixels, outside_fill) if outside else pixels
                expected_masks = np.zeros_like(masks) if outside else masks
                window = raster.windows.Window(source_hw[1] + 1 if outside else 0, 0, 4, 4)
                with self.subTest(admitted_nearest=name, outside=outside), \
                     cp.cuda.Stream(non_blocking=True) as stream, raster.open(path) as source:
                    backing = cp.full((4, 6), 197, dtype=case["dtype"])
                    out = backing[:, 1:-1]
                    mask_backing = cp.full((4, 6), 91, dtype=cp.uint8)
                    mask_out = mask_backing[:, 1:-1]
                    args = dict(indexes=1, stream=stream, window=window, boundless=outside,
                                return_receipt=True)
                    returned, receipt = source.read(out=out, **args)
                    self.assertIs(returned, out)
                    allocated, allocated_receipt = source.read(**args)
                    returned_masks, mask_receipt = source.read_masks(out=mask_out, **args)
                    self.assertIs(returned_masks, mask_out)
                    allocated_masks, _ = source.read_masks(**args)
                    np.testing.assert_array_equal(allocated.get(), expected)
                    np.testing.assert_array_equal(allocated_masks.get(), expected_masks)
                    wanted = np.full(backing.shape, 197, dtype=case["dtype"])
                    wanted[:, 1:-1] = expected
                    np.testing.assert_array_equal(backing.get(), wanted)
                    wanted_masks = np.full(mask_backing.shape, 91, dtype=np.uint8)
                    wanted_masks[:, 1:-1] = expected_masks
                    np.testing.assert_array_equal(mask_backing.get(), wanted_masks)
                    for facts in (receipt, allocated_receipt):
                        self.assertEqual(facts.source_resolution_shape, source_hw)
                        self.assertEqual(facts.decode_window, None if outside else (0, 0, 4, 4))
                        self.assertEqual(facts.resampling_executed, not outside)
                        self.assertFalse(facts.fallback)
                        if outside:
                            self.assertEqual(facts.storage, "none")
                            self.assertEqual(facts.codec, "none")
                            self.assertEqual(facts.storage_read_bytes, 0)
                            self.assertEqual(facts.decoded_bytes, 0)
                    if outside:
                        self.assertIsNone(mask_receipt.decode_window)
                        self.assertEqual(mask_receipt.storage, "none")
                        self.assertEqual(mask_receipt.codec, "none")
                        self.assertEqual(mask_receipt.storage_read_bytes, 0)
                        self.assertEqual(mask_receipt.decoded_bytes, 0)
        for name in ("deflate_bigtiff_tile64x32_p2.tif", "deflate_tile16_p2_miniswhite.tif"):
            with self.subTest(profile=name), cp.cuda.Stream(non_blocking=True) as stream:
                out = cp.full((4, 4), 197, dtype=case["dtype"])
                with raster.open(Path("tests/data/nvtiff_c1") / name) as source:
                    with self.assertRaises(raster.UnsupportedError) as caught:
                        source.read(indexes=1, out=out, stream=stream,
                            window=raster.windows.Window(source.width+1, 0, 4, 4), boundless=True)
                    self.assertEqual(caught.exception.code, 2)
                    np.testing.assert_array_equal(out.get(), 197)

    def test_reference_guard_fails_closed(self):
        from scripts.generate_nvtiff_read_reference import verify
        path = self.root / "reference.json"
        saved = path.read_bytes()
        try:
            path.write_bytes(saved + b" ")
            with self.assertRaises(ValueError):
                verify(self.root)
        finally:
            path.write_bytes(saved)
        self.assertGreater(len(verify(self.root)), 0)
        from scripts.fetch_quickstart_sample import fetch
        sample = fetch(self.root / "quickstart")
        saved = sample.read_bytes()
        try:
            sample.write_bytes(bytes([saved[0] ^ 1]) + saved[1:])
            with self.assertRaises(ValueError):
                fetch(self.root / "quickstart")
        finally:
            sample.write_bytes(saved)


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_NVTIFF_WINDOW_GPU") == "1",
                     "requires admitted GPU and nvTIFF sampling build")
class NvTiffOutputBudgetGpuTests(unittest.TestCase):
    def test_allocating_reads_use_workspace_budget(self):
        from functools import partial
        import tempfile

        import cupy as cp
        import rasterio
        from rasterio.transform import from_origin

        height, width = 8193, 8192
        limit = 64 << 20
        y = np.arange(height, dtype=np.uint16)[:, None]
        x = np.arange(width, dtype=np.uint16)
        pixels = ((3 * y + 7 * x) % 251).astype(np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.tif"
            with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=1,
                               dtype="uint8", blockysize=64, transform=from_origin(0, height, 1, 1)) as reference:
                reference.write(pixels, 1)
            with rasterio.open(path) as reference:
                expected_pixels = reference.read(1)
                expected_masks = reference.read_masks(1)
                expected_dataset_mask = reference.dataset_mask()

            with raster.open(path) as source:
                for operation, read, expected in (
                    ("pixels", partial(source.read, 1), expected_pixels),
                    ("band mask", partial(source.read_masks, 1), expected_masks),
                    ("dataset mask", source.dataset_mask, expected_dataset_mask),
                ):
                    with self.subTest(operation=operation):
                        actual, receipt = read(return_receipt=True)
                        np.testing.assert_array_equal(actual.get(), expected)
                        self.assertGreater(receipt.output_bytes, limit)
                        self.assertEqual(receipt.allocated_output_bytes, expected.nbytes)
                        self.assertEqual(receipt.caller_output_bytes, 0)
                        self.assertLess(receipt.retained_host_bytes
                                        + receipt.intermediate_device_capacity_bytes, limit)
                        with self.assertRaises(raster.errors.ResourceLimitError) as caught:
                            read(memory_budget_bytes=limit)
                        self.assertEqual(caught.exception.code, 8)
                        with self.assertRaises(raster.errors.ResourceLimitError) as caught:
                            read(out=actual)
                        self.assertEqual(caught.exception.code, 8)

                def refuse_allocation(size):
                    raise cp.cuda.memory.OutOfMemoryError(size, 0, 0)

                with cp.cuda.using_allocator(refuse_allocation):
                    with self.assertRaises(cp.cuda.memory.OutOfMemoryError):
                        source.read(1)
                np.testing.assert_array_equal(source.read(1).get(), expected_pixels)

            with rasterio.open(path, "r+") as reference:
                reference.nodata = 0
            with raster.open(path) as source:
                with self.assertRaises(raster.errors.ResourceLimitError) as caught:
                    source.read_masks(1)
                self.assertEqual(caught.exception.code, 8)
