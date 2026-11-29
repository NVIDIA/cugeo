# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand native-cap correctness against checked-in GDAL 3.8.4 bytes."""

import contextlib
import ctypes as ct
import os
import pathlib
import sys
import unittest

import numpy as np

import cugeo.raster
from cugeo.raster import _core
from cugeo.raster.io.jpeg2000 import _CudaContext
from python_tests.image_storage import bip_fixture_empty


RUN_GPU = os.environ.get("CUGEO_RASTER_RUN_JPEG2000_NATIVE_CAP_GPU") == "1"
FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "tests/data/jpeg2000/raw_u8_c4_tiled.j2k"
CAPACITY = 64 << 20


@unittest.skipUnless(RUN_GPU, "requires a visible GPU and nvjpeg2k build")
class Jpeg2000NativeCapGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy
        cls.cp = cupy
        cls.pixels = np.fromfile(FIXTURE.with_suffix(".oracle.bip"), dtype=np.uint8).reshape(98, 130, 4)

    @contextlib.contextmanager
    def pool(self, capacity=CAPACITY, *, lanes="auto", arena=None):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import _current_cuda_context
        self.cp.cuda.runtime.free(0)
        context = _current_cuda_context()
        with contextlib.ExitStack() as owners:
            device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=capacity, record_capacity=128))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
            pool = owners.enter_context(Jpeg2000Pool.create(context=context,
                device_resource=device, pinned_resource=pinned, decoder_lanes=lanes,
                arena_capacity_bytes=arena))
            yield pool

    def expected(self, windows):
        return np.stack([self.pixels[y:y+h, x:x+w].transpose(2, 0, 1) for x, y, w, h in windows])

    def check_receipt(self, receipt):
        # raster.h documents aggregate requested bytes and pool-lifetime peaks.
        self.assertEqual(receipt.native_capacity_bytes, CAPACITY)
        self.assertLessEqual(receipt.native_retained_bytes, receipt.native_peak_bytes)
        self.assertLessEqual(receipt.native_peak_bytes, CAPACITY)
        self.assertGreaterEqual(receipt.native_retained_bytes, receipt.arena_bytes + receipt.mapping_bytes)
        self.assertLessEqual(receipt.decoder_lanes, min(8, receipt.decode_count))
        self.assertFalse(receipt.fallback)
        print("native cap/retained/peak/mappings/codec allocations:",
              receipt.native_capacity_bytes, receipt.native_retained_bytes,
              receipt.native_peak_bytes, receipt.mapping_bytes, receipt.device_allocation_calls)

    def test_simultaneous_banks_warm_mappings_and_explicit_duplicates(self):
        small = ((0, 0, 4, 4),)
        larger = ((0, 0, 4, 4), (64, 48, 4, 4), (126, 94, 4, 4), (0, 0, 4, 4))
        with cugeo.raster.open(FIXTURE) as dataset, self.pool(CAPACITY) as pool:
            for _ in range(2):
                with dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in small), jpeg2000_pool=pool) as first:
                    with dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in larger), jpeg2000_pool=pool) as second:
                        for pending, windows in ((second, larger), (first, small)):
                            data, receipt = pending.complete()
                            np.testing.assert_array_equal(data.get(), self.expected(windows))
                            self.check_receipt(receipt)

    def test_capacity_refusals_are_code_three_and_leave_output_untouched(self):
        windows = ((0, 0, 4, 4),)
        out = self.cp.full((1, 4, 4, 4), 0xA5, dtype=self.cp.uint8)
        # One cap cannot hold static storage; the other leaves no codec scratch
        # after the smallest ROI arena and both mapping allocations.
        for capacity in (1, 2 * 4 * 4 * 4 + 2 * 16):
            with self.subTest(capacity=capacity), cugeo.raster.open(FIXTURE) as dataset, self.pool(capacity) as pool:
                with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                    dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), out=out, jpeg2000_pool=pool)
                self.assertEqual(caught.exception.code, 8)
                np.testing.assert_array_equal(out.get(), np.full(out.shape, 0xA5, dtype=np.uint8))

    def test_idle_pool_grows_lanes_for_later_useful_work(self):
        small = ((0, 0, 2, 2),)
        tiles = ((0, 0), (64, 0), (128, 0), (0, 48), (64, 48), (128, 48), (0, 96), (64, 96))
        larger = tuple((x, y, 2, 2) for x, y in tiles)
        for lanes in ("auto", 8):
            with self.subTest(lanes=lanes), cugeo.raster.open(FIXTURE) as dataset, self.pool(lanes=lanes) as pool:
                for windows in (small, larger, small, larger):
                    data, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), jpeg2000_pool=pool,
                                                      return_receipt=True)
                    np.testing.assert_array_equal(data.get(), self.expected(windows))
                    # raster.h bounds useful lanes by the immutable configured ceiling.
                    self.assertEqual(receipt.decoder_lanes, min(8, receipt.decode_count))
                    self.assertEqual(receipt.wave_count, 1)
            for arena, expected_lanes in ((2 * 64 * 48 * 4, 1), (None, len(tiles))):
                with self.pool(lanes=lanes, arena=arena) as pool, cugeo.raster.open(FIXTURE) as dataset:
                    data, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in larger),
                        jpeg2000_pool=pool, return_receipt=True)
                    np.testing.assert_array_equal(data.get(), self.expected(larger))
                    self.assertEqual(receipt.decoder_lanes, expected_lanes)

    def test_idle_geometry_union_reuses_decoder_and_arena(self):
        tile = ((0, 0, 4, 4),)
        roi = ((20, 45, 100, 3),)
        with cugeo.raster.open(FIXTURE) as dataset, self.pool(lanes=1) as pool:
            for index, windows in enumerate((tile, roi, tile, roi)):
                data, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows),
                                                 jpeg2000_pool=pool, return_receipt=True)
                np.testing.assert_array_equal(data.get(), self.expected(windows))
                if index != 0:
                    self.assertTrue(receipt.decoder_reused)
                    self.assertEqual(receipt.arena_bytes, 2 * 100 * 48 * 4)
                self.check_receipt(receipt)

    def test_capped_roi_success_preserves_duplicate_requests(self):
        windows = ((0, 0, 4, 4), (4, 4, 4, 4), (0, 0, 4, 4))
        with cugeo.raster.open(FIXTURE) as dataset, self.pool(CAPACITY, arena=128) as pool:
            data, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), jpeg2000_pool=pool,
                                             return_receipt=True)
            np.testing.assert_array_equal(data.get(), self.expected(windows))
            # raster.h permits independent GPU ROIs/fewer lanes under a cap;
            # only two 4x4x4-byte slots fit the caller's arena ceiling.
            self.assertEqual(receipt.route, "independent-roi")
            self.assertEqual(receipt.decoder_lanes, 1)
            self.assertEqual(receipt.arena_bytes, 128)
            self.check_receipt(receipt)

    def test_capped_tile_schedule_uses_fewer_lanes_and_reuses_them(self):
        windows = ((0, 0, 4, 4), (64, 48, 4, 4), (0, 0, 4, 4))
        arena_capacity = 2 * 64 * 48 * 4
        with cugeo.raster.open(FIXTURE) as dataset, self.pool(CAPACITY, arena=arena_capacity) as pool:
            for index in range(2):
                data, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), jpeg2000_pool=pool,
                                                 return_receipt=True)
                np.testing.assert_array_equal(data.get(), self.expected(windows))
                # raster.h's two-bank arena ceiling admits one native tile slot per bank.
                self.assertEqual(receipt.route, "tile-reuse")
                self.assertEqual(receipt.decoder_lanes, 1)
                self.assertGreater(receipt.wave_count, 1)
                if index != 0:
                    self.assertTrue(receipt.decoder_reused)
                self.check_receipt(receipt)

    def test_idle_decode_capacity_failure_retries_fresh_same_request(self):
        warm = ((0, 0, 4, 4),) * 130_000
        roi = ((20, 45, 100, 3),)
        warm_pixels = np.broadcast_to(self.expected(warm[:1]), (len(warm), 4, 4, 4))
        roi_pixels = self.expected(roi)

        def read(dataset, pool, windows, expected, capacity=None):
            data, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows),
                                             jpeg2000_pool=pool, return_receipt=True)
            np.testing.assert_array_equal(data.get(), expected)
            if capacity is not None:
                self.assertEqual(receipt.native_capacity_bytes, capacity)
                self.assertLessEqual(receipt.native_retained_bytes, receipt.native_peak_bytes)
                self.assertLessEqual(receipt.native_peak_bytes, capacity)
            self.assertFalse(receipt.fallback)
            print("warm/fresh native cap/retained/peak/arena/mappings/reused:",
                  receipt.native_capacity_bytes, receipt.native_retained_bytes,
                  receipt.native_peak_bytes, receipt.arena_bytes, receipt.mapping_bytes,
                  receipt.decoder_reused)
            return receipt

        # raster.h bounds requested native bytes; actual cold peaks configure N.
        # Pixel values and duplicate multiplicity come only from the GDAL bytes.
        with cugeo.raster.open(FIXTURE) as dataset, self.pool(lanes=1) as pool:
            warm_peak = read(dataset, pool, warm, warm_pixels).native_peak_bytes
        with cugeo.raster.open(FIXTURE) as dataset, self.pool(lanes=1) as pool:
            roi_peak = read(dataset, pool, roi, roi_pixels).native_peak_bytes
        capacity = max(warm_peak, roi_peak)
        self.assertGreater(capacity, 0)
        with cugeo.raster.open(FIXTURE) as dataset, self.pool(capacity, lanes=1) as pool:
            read(dataset, pool, roi, roi_pixels, capacity)
        with cugeo.raster.open(FIXTURE) as dataset, self.pool(capacity, lanes=1) as pool:
            with dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in warm),
                                     jpeg2000_pool=pool) as pending:
                untouched = self.cp.full(roi_pixels.shape, 0xa5, dtype=self.cp.uint8)
                self.assertIsNone(dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in roi), out=untouched,
                    jpeg2000_pool=pool))
                np.testing.assert_array_equal(untouched.get(), np.full(untouched.shape, 0xa5, np.uint8))
                data, receipt = pending.complete()
                np.testing.assert_array_equal(data.get(), warm_pixels)
                self.assertLessEqual(receipt.native_peak_bytes, capacity)
            read(dataset, pool, roi, roi_pixels, capacity)

    def test_idle_capacity_retry_keeps_configured_pair_and_pending_banks(self):
        from contextlib import contextmanager
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io.jpeg2000 import _current_cuda_context
        warm = ((0, 0, 4, 4),) * 130_000
        roi = ((20, 45, 100, 3),)
        warm_pixels = np.broadcast_to(self.expected(warm[:1]), (len(warm), 4, 4, 4))
        roi_pixels = self.expected(roi)
        self.cp.cuda.runtime.free(0)
        context = _current_cuda_context()

        @contextmanager
        def configured(capacity, windows, expected):
            device = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=capacity, record_capacity=128)
            pinned = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host")
            try:
                with Jpeg2000Pool.create(context=context, device_resource=device,
                        pinned_resource=pinned, decoder_lanes=1) as pool, cugeo.raster.open(FIXTURE) as dataset, self.cp.cuda.Stream(non_blocking=True) as stream:
                    out = bip_fixture_empty((expected.shape[0], expected.shape[2], expected.shape[3], expected.shape[1]), self.cp.uint8)
                    receipt = dataset._source.read_many_device_into(out, tuple(_core.Window(*fields) for fields in windows),
                        context=context, stream=stream, max_compressed_bytes=1 << 20,
                        pool=pool)
                    np.testing.assert_array_equal(out.get(), expected)
                    yield dataset, stream, device, pinned, receipt, pool
            finally:
                device.close()
                pinned.close()

        def read(dataset, stream, pool, windows, expected, capacity):
            data, receipt = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows),
                stream=stream, jpeg2000_pool=pool, return_receipt=True)
            np.testing.assert_array_equal(data.get(), expected)
            self.assertEqual(receipt.native_capacity_bytes, capacity)
            self.assertEqual(receipt.accounting_scope, "shared-resource-cumulative-through-observation")
            self.assertLessEqual(receipt.native_retained_bytes, receipt.native_peak_bytes)
            self.assertLessEqual(receipt.native_peak_bytes, capacity)
            self.assertFalse(receipt.fallback)
            return receipt

        # Actual configured-path peaks bound this SDK/workload; pixels and
        # duplicate multiplicity come from the independent GDAL fixture bytes.
        with configured(CAPACITY, warm, warm_pixels) as (_, _, _, _, receipt, _):
            warm_peak = receipt.native_peak_bytes
        with configured(CAPACITY, roi, roi_pixels) as (_, _, _, _, receipt, _):
            roi_peak = receipt.native_peak_bytes
        capacity = max(warm_peak, roi_peak)
        self.assertGreater(capacity, 0)
        with configured(capacity, roi, roi_pixels) as (dataset, stream, _, _, _, pool):
            read(dataset, stream, pool, roi, roi_pixels, capacity)
        with configured(capacity, warm, warm_pixels) as (dataset, stream, device, pinned, _, pool):
            with dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in warm), stream=stream, jpeg2000_pool=pool) as pending:
                out = self.cp.full(roi_pixels.shape, 0xa5, dtype=self.cp.uint8)
                self.assertIsNone(dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in roi), out=out, stream=stream, jpeg2000_pool=pool))
                np.testing.assert_array_equal(out.get(), np.full(out.shape, 0xa5, dtype=np.uint8))
                data, receipt = pending.complete()
                np.testing.assert_array_equal(data.get(), warm_pixels)
                self.assertLessEqual(receipt.native_peak_bytes, capacity)
            read(dataset, stream, pool, roi, roi_pixels, capacity)
            self.assertEqual(pool.info().device_resource.current_bytes, device.info().current_bytes)
            self.assertEqual(pool.info().pinned_resource.current_bytes, pinned.info().current_bytes)
            self.assertEqual(device.info().hard_capacity_bytes, capacity)

    def test_completed_native_handle_releases_bank_for_geometry_growth(self):
        windows = ((62, 46, 4, 4),)
        grown = ((60, 45, 20, 3),)
        out = self.cp.empty((1, 4, 4, 4), dtype=self.cp.uint8)
        with cugeo.raster.open(FIXTURE) as dataset, self.pool(lanes=1) as pool:
            first = dataset.submit_many(tuple(cugeo.raster.windows.Window(*fields) for fields in windows), out=out,
                                       jpeg2000_pool=pool)
            try:
                receipt = _core._Jpeg2000BatchReceiptV1()
                receipt.abi_size = ct.sizeof(receipt)
                error = _core._error()
                with _CudaContext(first._context):
                    _core._check(_core._lib().cugeo_raster_jpeg2000_batch_complete_v1(
                        first._pending, ct.byref(receipt), ct.byref(error)), error)
                for shape in (grown, windows, grown):
                    data, result = dataset.read_many(tuple(cugeo.raster.windows.Window(*fields) for fields in shape),
                                                   jpeg2000_pool=pool, return_receipt=True)
                    np.testing.assert_array_equal(data.get(), self.expected(shape))
                    self.check_receipt(result)
                np.testing.assert_array_equal(out.get(), self.expected(windows))
            finally:
                first.close()


if __name__ == "__main__":
    if not RUN_GPU:
        print("SKIP set CUGEO_RASTER_RUN_JPEG2000_NATIVE_CAP_GPU=1 with an nvjpeg2k build")
        sys.exit(77)
    unittest.main()
