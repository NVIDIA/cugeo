# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand JP2 producer streams and retained close-retry lifetimes."""
from cugeo.raster.windows import Window as RasterWindow

import ctypes as ct
import json
import os
import threading
import unittest
from unittest.mock import patch

import numpy as np

from cugeo.raster import CugeoRasterError, io
from python_tests.test_jpeg2000_masks_cuda import FACTS, reference, sample_reference
from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader
from python_tests.test_jpeg2000_public_masks_cuda import padded_output, padded_reference


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JP2_MASKS_CUDA") == "1", "on-demand JP2 CUDA suite")
class Jpeg2000PublicMaskStreamLifetimes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp
        import cupy as cp
        cp.empty(1)

    def test_public_partitioned_failed_close_retries_same_owners(self):
        self._partitioned_failed_close(windowed=False)

    def test_public_partitioned_window_failed_close_retries_same_owners(self):
        self._partitioned_failed_close(windowed=True)

    def _partitioned_failed_close(self, *, windowed):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io import _masks_cuda as bridge, _reader_cuda, _jpeg2000_masks_cuda
        from cugeo.raster.io import _jpeg2000_partition_cuda
        path = os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY")
        if not path:
            raise RuntimeError("failed-close qualification requires the real failure preload")
        control = ct.CDLL(path)
        control.cugeo_test_event_destroy_failure.argtypes = [ct.c_uint]
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        fact = FACTS["native_nodata_tiled"]
        original, validity = reference(fact, 0)
        with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                decoder_lanes=1) as pool:
            cases = (((1, RasterWindow(.25, 1.25, 63.5, 31.5), False, (7, 31)),
                      (0, RasterWindow(-4, -4, 40, 24), True, (24, 40))) if windowed else
                     ((0, None, False, original.shape[-2:]), (0, None, False, (37, 49))))
            for discard, window, boundless, shape in cases:
                original, validity = reference(fact, discard)
                frame = window or RasterWindow(0, 0, fact["shape"][2], fact["shape"][1])
                pixels = sample_reference(fact, original, frame, boundless, shape, discard)
                masks = sample_reference(fact, validity, frame, boundless, shape, discard)
                coverage = sample_reference(fact, np.ones((1, *original.shape[-2:]), dtype="uint8"),
                    frame, boundless, shape, discard)
                for kind in ("pixels", "masks", "dataset"):
                    for via_read in (False, True):
                        stream = cp.cuda.Stream(non_blocking=True) if via_read else 2
                        value = int(getattr(stream, "ptr", stream))
                        with self.subTest(window=window, discard=discard, kind=kind, next_read=via_read), \
                             cp.cuda.ExternalStream(value), open_reader(fact) as reader:
                            expected = (np.where((coverage if boundless else masks) == 0, 7, pixels)[[2, 0, 2]] if kind == "pixels" else
                                masks[[2, 0, 2]] if kind == "masks" else
                                np.any(masks, axis=0).astype("uint8") * 255)
                            backing, output = padded_output(cp, expected.shape, expected.dtype)
                            options = dict(stream=stream, decoder_partitions=4, jpeg2000_pool=pool,
                                window=window, boundless=boundless, discard_levels=discard,
                                memory_budget_bytes=64 << 20, overview_policy="auto", return_receipt=True)

                            def read():
                                if kind == "pixels":
                                    return reader.read(out=output, indexes=[3, 1, 3], fill_value=7, **options)
                                if kind == "masks":
                                    return reader.read_masks([3, 1, 3], out=output, **options)
                                return reader.dataset_mask(out=output, **options)

                            observe = _reader_cuda._wait_and_close

                            def fail_close(route):
                                if not route.route.endswith("mask-finish-partitioned"):
                                    return observe(route)
                                control.cugeo_test_event_destroy_failure(1)
                                try:
                                    if not via_read:
                                        return observe(route)
                                    from cugeo.raster.io.jpeg2000 import _CudaContext
                                    done, errors = threading.Event(), []

                                    def observe_in_context():
                                        try:
                                            with _CudaContext(context):
                                                observe(route)
                                        except BaseException as error:
                                            errors.append(error)
                                        finally:
                                            done.set()

                                    observer = threading.Thread(target=observe_in_context)
                                    with reader._require_open()._partition_lock:
                                        observer.start()
                                        done.wait()
                                    observer.join()
                                    if errors:
                                        raise errors[0]
                                    self.fail("real close failure did not propagate")
                                finally:
                                    control.cugeo_test_event_destroy_failure(0)

                            def progress(phase):
                                print(json.dumps({"jp2_close_retry": {"window": None if window is None else window.flatten(),
                                    "discard": discard, "shape": shape,
                                    "kind": kind, "next_read": via_read, "phase": phase}}), flush=True)

                            try:
                                progress("start")
                                with patch.object(_reader_cuda, "_wait_and_close", fail_close), \
                                     patch.object(_jpeg2000_masks_cuda, "_wait_and_close", fail_close):
                                    with self.assertRaises(CugeoRasterError) as caught:
                                        read()
                                self.assertEqual(caught.exception.code, 6)
                                progress("fault-returned")
                                self.assertGreater(pool.info().leased_states, 0)
                                control.cugeo_test_event_destroy_failure(1)
                                with self.assertRaises(CugeoRasterError) as repeated:
                                    reader.close()
                                self.assertEqual(repeated.exception.code, 6)
                                progress("repeat-returned")
                                self.assertGreater(pool.info().leased_states, 0)
                                control.cugeo_test_event_destroy_failure(0)
                                if via_read:
                                    actual, _ = read()
                                    self.assertIs(actual, output)
                                else:
                                    reader.close()
                                self.assertEqual(pool.info().leased_states, 0)
                                np.testing.assert_array_equal(cp.asnumpy(backing),
                                    padded_reference(backing.shape, expected))
                                progress("complete")
                            finally:
                                control.cugeo_test_event_destroy_failure(0)
                                reader.close()
            pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))

    def test_public_partitioned_producers_allocated_masks_and_other_stream_consumption(self):
        self._partitioned_producers(windowed=False)

    def test_public_partitioned_window_producers_and_other_stream_consumption(self):
        self._partitioned_producers(windowed=True)

    def _partitioned_producers(self, *, windowed):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io import _masks_cuda as bridge
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        fact = FACTS["native_nodata_u16"]
        producer, observer = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        streams = (None, 0, 1, 2, cp.cuda.Stream(non_blocking=True))
        with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                decoder_lanes=1) as pool:
            cases = (((1, RasterWindow(.25, 1.25, 63.5, 31.5), False, (7, 31)),
                      (0, RasterWindow(-4, -4, 40, 24), True, (24, 40))) if windowed else
                     ((0, None, False, None), (1, None, False, None),
                      (0, None, False, (37, 49))))
            for discard, window, boundless, shape in cases:
                pixels, masks = reference(fact, discard)
                coverage = np.ones((1, *pixels.shape[-2:]), dtype="uint8")
                if shape is not None:
                    frame = window or RasterWindow(0, 0, fact["shape"][2], fact["shape"][1])
                    pixels = sample_reference(fact, pixels, frame, boundless, shape, discard)
                    masks = sample_reference(fact, masks, frame, boundless, shape, discard)
                    coverage = sample_reference(fact, coverage, frame, boundless, shape, discard)
                for selected in streams:
                    def progress(phase):
                        if windowed:
                            print(json.dumps({"jp2_window_producer": dict(discard=discard,
                                window=window.flatten(), stream=None if selected is None else
                                    int(getattr(selected, "ptr", selected)), phase=phase)}), flush=True)

                    progress("start")
                    with self.subTest(discard=discard, window=window, stream=selected), \
                         producer, open_reader(fact) as reader:
                        expected = np.where((coverage if boundless else masks) == 0, 7, pixels)[[2, 0, 2]]
                        backing, output = padded_output(cp, expected.shape, expected.dtype, bip=True)
                        options = dict(stream=selected, decoder_partitions=4, discard_levels=discard,
                            window=window, boundless=boundless, jpeg2000_pool=pool,
                            overview_policy="auto", memory_budget_bytes=64 << 20)
                        actual = reader.read(out=output, indexes=[3, 1, 3], fill_value=7, **options)
                        self.assertIs(actual, output)
                        progress("pixels-submitted")
                        allocated_masks = reader.read_masks([3, 1, 3], out_shape=expected.shape, **options)
                        progress("masks-submitted")
                        allocated_scalar = reader.read_masks(1, out_shape=expected.shape[-2:], **options)
                        progress("scalar-submitted")
                        allocated_dataset = reader.dataset_mask(out_shape=expected.shape[-2:], **options)
                        progress("dataset-submitted")
                        completion = cp.cuda.Event()
                        completion.record(producer if selected is None else cp.cuda.ExternalStream(
                            getattr(selected, "ptr", selected)))
                        with observer:
                            observer.wait_event(completion)
                            values = [array.copy() for array in
                                      (actual, allocated_masks, allocated_scalar, allocated_dataset)]
                        observer.synchronize()
                        for value, wanted in zip(values, (expected, masks[[2, 0, 2]], masks[0],
                                np.any(masks, axis=0).astype("uint8") * 255)):
                            np.testing.assert_array_equal(cp.asnumpy(value), wanted)
                        np.testing.assert_array_equal(cp.asnumpy(backing),
                            padded_reference(backing.shape, expected, bip=True))
                        for retirement in reader._read_retirements:
                            retirement.join()
                        self.assertEqual(pool.info().leased_states, 0)
                        progress("complete")
            pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))
