# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand real CUDA warning admission, stream, backing and failure lifetimes."""

import ctypes as ct
import gc
import inspect
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
import weakref

import numpy as np

import cugeo.raster as cr
from cugeo.raster import errors
from python_tests.nodata_shadow_support import INDEXES, fixtures, selected


class _CudaWarnings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("requested CUDA warning suite has no device")
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.cases = fixtures(cls.temporary.name)


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_MASKS_CUDA") == "1",
                     "on-demand CUDA warning suite")
class NodataShadowCuda(_CudaWarnings):
    def test_empty_warning_precedes_return_and_preserves_cleanup_primary(self):
        from cugeo.raster.io import _masks_cuda as bridge
        from cugeo.raster.windows import Window
        cp = self.cp
        closed = []
        original = bridge._MaskPlan.close
        secondary = RuntimeError("injected empty mask plan close failure")
        def close(plan):
            original(plan)
            closed.append(not bool(plan._handle))
            raise secondary
        with cr.open(self.cases["shadow"]["path"]) as reader:
            for method in ("read_masks", "dataset_mask"):
                call = lambda: (reader.read_masks(1, window=Window(0, 0, 0, 0))
                                if method == "read_masks" else reader.dataset_mask(window=Window(0, 0, 0, 0)))
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    warnings.simplefilter("ignore", DeprecationWarning)
                    output = call()
                self.assertIsInstance(output, cp.ndarray)
                self.assertEqual(output.shape, (0, 0))
                self.assertEqual(output.dtype, np.dtype("uint8"))
                self.assertEqual([w.category for w in seen], [errors.NodataShadowWarning] * 4)
                with patch.object(bridge._MaskPlan, "close", close), warnings.catch_warnings():
                    warnings.simplefilter("error", errors.NodataShadowWarning)
                    with self.assertRaises(errors.NodataShadowWarning) as caught:
                        call()
                self.assertIs(caught.exception.cleanup_error, secondary)
            self.assertTrue(closed)
            self.assertTrue(all(closed))

    def test_complete_masks_counts_streams_and_source_close(self):
        cp = self.cp
        for name in ("shadow", "explicit", "alpha"):
            case = self.cases[name]
            for indexes in INDEXES:
                for explicit in (False, True):
                    with self.subTest(source=name, indexes=indexes, explicit=explicit), cr.open(case["path"]) as reader:
                        expected = selected(case["masks"], indexes)
                        producer, consumer = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
                        with producer:
                            slices = tuple(slice(None, None, 2) for _ in expected.shape)
                            backings = []
                            for _ in range(2):
                                backing = cp.full(tuple(2 * n for n in expected.shape), 79, "uint8")
                                output = backing[slices]
                                backings.append(backing)
                                with warnings.catch_warnings(record=True) as seen:
                                    warnings.simplefilter("always")
                                    warnings.simplefilter("ignore", DeprecationWarning)
                                    line = inspect.currentframe().f_lineno + 1
                                    returned = reader.read_masks(indexes, out=output, stream=producer if explicit else None)
                                self.assertIs(returned, output)
                                self.assertEqual([w.category for w in seen],
                                                 [errors.NodataShadowWarning] * (4 if name == "shadow" else 0))
                                self.assertTrue(all(Path(w.filename) == Path(__file__) and w.lineno == line for w in seen))
                            done = cp.cuda.Event()
                            done.record(producer)
                        with consumer:
                            consumer.wait_event(done)
                            observed = [backing.copy() for backing in backings]
                        reader.close()
                        consumer.synchronize()
                        want = np.full(backing.shape, 79, "uint8")
                        want[slices] = expected
                        for value in observed:
                            np.testing.assert_array_equal(cp.asnumpy(value), want)
            with cr.open(case["path"]) as reader, warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                warnings.simplefilter("ignore", DeprecationWarning)
                output, receipt = reader.dataset_mask(return_receipt=True)
            expected = case["masks"][0] if name == "explicit" else case["pixels"][3] if name == "alpha" else case["masks"][3]
            np.testing.assert_array_equal(cp.asnumpy(output), expected)
            self.assertEqual(receipt.output_residency, "cuda-device")
            self.assertEqual([w.category for w in seen], [errors.NodataShadowWarning] * (4 if name == "shadow" else 0))

    def test_error_filter_precedes_real_decode_and_preserves_full_canaries(self):
        cp = self.cp
        fault = ct.CDLL(os.environ["CUGEO_RASTER_MASK_NVTIFF_FAILURE_LIBRARY"])
        fault.cugeo_test_mask_nvtiff_failure.argtypes = [ct.c_uint]
        fault.cugeo_test_mask_nvtiff_decoded_before_failure.restype = ct.c_uint
        with cp.cuda.Stream(non_blocking=True) as stream, cr.open(self.cases["shadow"]["path"]) as reader:
            for indexes in INDEXES:
                expected = selected(self.cases["shadow"]["masks"], indexes)
                backing = cp.full(tuple(2 * n for n in expected.shape), 79, "uint8")
                output = backing[tuple(slice(None, None, 2) for _ in expected.shape)]
                before = (output.shape, output.strides, output.dtype, output.data.ptr)
                for method in ("read_masks", "dataset_mask") if isinstance(indexes, int) else ("read_masks",):
                    backing.fill(79)
                    call = lambda: (reader.dataset_mask(out=output, stream=stream) if method == "dataset_mask" else
                                    reader.read_masks(indexes, out=output, stream=stream))
                    fault.cugeo_test_mask_nvtiff_failure(1)
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", errors.NodataShadowWarning)
                            with self.assertRaises(errors.NodataShadowWarning):
                                call()
                        stream.synchronize()
                        self.assertEqual(fault.cugeo_test_mask_nvtiff_decoded_before_failure(), 0)
                        np.testing.assert_array_equal(cp.asnumpy(backing), 79)
                        self.assertEqual((output.shape, output.strides, output.dtype, output.data.ptr), before)
                        # The armed real SDK boundary proves the promoted warning
                        # preceded decode; ignoring it reaches the same boundary.
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", errors.NodataShadowWarning)
                            with self.assertRaises(errors.RasterIOError) as caught:
                                call()
                        self.assertEqual(caught.exception.code, 4)
                        self.assertGreater(fault.cugeo_test_mask_nvtiff_decoded_before_failure(), 0)
                        np.testing.assert_array_equal(cp.asnumpy(backing), 79)
                    finally:
                        fault.cugeo_test_mask_nvtiff_failure(0)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", errors.NodataShadowWarning)
                        call()
                    stream.synchronize()
                    np.testing.assert_array_equal(cp.asnumpy(output), self.cases["shadow"]["masks"][3]
                                                  if method == "dataset_mask" else expected)

    def test_native_admission_and_unmasked_reads_do_not_warn(self):
        from cugeo.raster.enums import Resampling
        cp = self.cp
        with cr.open(self.cases["shadow"]["path"]) as reader, warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("error", errors.NodataShadowWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            output = cp.full((19, 33), 79, "uint8")
            for options, code in ((dict(memory_budget_bytes=1), 8),
                                  (dict(context=1), 5),
                                  (dict(resampling=Resampling.bilinear), 2)):
                with self.subTest(options=options), self.assertRaises(errors.CugeoRasterError) as caught:
                    reader.read_masks(1, out=output, **options)
                self.assertEqual(caught.exception.code, code)
                np.testing.assert_array_equal(cp.asnumpy(output), 79)
            with self.assertRaises(errors.UnsupportedError) as caught:
                reader.read(1, out=output, masked=True)
            self.assertEqual(caught.exception.code, 2)
            pixels = reader.read()
            cp.cuda.get_current_stream().synchronize()
            np.testing.assert_array_equal(cp.asnumpy(pixels), self.cases["shadow"]["pixels"])
            self.assertEqual(seen, [])
        with cr.open(self.cases["internal"]["path"]) as reader, warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("error", errors.NodataShadowWarning)
            with self.assertRaises(errors.UnsupportedError) as caught:
                reader.dataset_mask(out=output)
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(seen, [])
            np.testing.assert_array_equal(cp.asnumpy(output), 79)

    def test_warning_cleanup_retains_plan_until_close_retry(self):
        from cugeo.raster.io import _masks_cuda as bridge
        cp = self.cp
        with cr.open(self.cases["shadow"]["path"]) as reader:
            plan_close = bridge._MaskPlan.close
            cleanup = RuntimeError("injected mask plan close failure")
            retained = []
            def close(plan):
                plan_close(plan)
                retained.append(weakref.ref(plan))
                raise cleanup
            output = cp.full((19, 33), 79, "uint8")
            with patch.object(bridge._MaskPlan, "close", close), warnings.catch_warnings():
                warnings.simplefilter("error", errors.NodataShadowWarning)
                with self.assertRaises(errors.NodataShadowWarning) as caught:
                    reader.read_masks(1, out=output)
            self.assertIs(caught.exception.cleanup_error, cleanup)
            np.testing.assert_array_equal(cp.asnumpy(output), 79)
            del caught
            cleanup.__traceback__ = None
            gc.collect()
            self.assertTrue(retained)
            self.assertTrue(any(ref() is not None for ref in retained))
            reader.close()
            gc.collect()
            self.assertTrue(all(ref() is None for ref in retained))

    def test_jpeg2000_native_masks_and_alpha_refusal_do_not_warn(self):
        from python_tests.test_jpeg2000_masks_cuda import CORPUS, FACTS, reference
        cp = self.cp
        for name in ("native_nodata", "raw_u8_c4"):
            fact = FACTS[name]
            pixels, masks = reference(fact, 0)
            stream = cp.cuda.Stream(non_blocking=True)
            with stream, cr.open(CORPUS / fact["path"]) as reader, warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("error", errors.NodataShadowWarning)
                warnings.simplefilter("ignore", DeprecationWarning)
                output = reader.read_masks([1, 1], stream=stream)
                image = reader.read(stream=stream)
                done = cp.cuda.Event()
                done.record(stream)
            done.synchronize()
            np.testing.assert_array_equal(cp.asnumpy(output), masks[[0, 0]])
            np.testing.assert_array_equal(cp.asnumpy(image), pixels)
            self.assertEqual(seen, [])
        fact = FACTS["alpha"]
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("error", errors.NodataShadowWarning)
            output = cp.full(fact["shape"][1:], 79, "uint8")
            with self.assertRaises(errors.UnsupportedError) as caught:
                cr.open(CORPUS / fact["path"])
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(seen, [])
            np.testing.assert_array_equal(cp.asnumpy(output), 79)


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_MASKS_CUDA") == "1",
                     "on-demand normal-runtime CUDA owner collection")
class NodataShadowCudaNormal(_CudaWarnings):
    """Strict Python owner collection after failed-drain recovery, without instrumentation."""

    def test_failed_drain_retains_then_releases_owned_backing(self):
        from cugeo.raster.io import _tiff_pixels_cuda
        cp = self.cp
        with cr.open(self.cases["shadow"]["path"]) as reader:
            faults = ct.CDLL(os.environ["CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY"])
            faults.cugeo_test_nvtiff_close_failure.argtypes = [ct.c_uint]
            original_wait = _tiff_pixels_cuda._wait_and_close
            def fail_close(route):
                faults.cugeo_test_nvtiff_close_failure(1)
                try:
                    return original_wait(route)
                finally:
                    faults.cugeo_test_nvtiff_close_failure(0)
            backing = cp.full((38, 66), 79, "uint8")
            output = backing[::2, ::2]
            reference = weakref.ref(backing)
            try:
                with patch.object(_tiff_pixels_cuda, "_wait_and_close", fail_close), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    warnings.simplefilter("ignore", DeprecationWarning)
                    with self.assertRaises(errors.CugeoRasterError) as caught:
                        reader.read_masks(1, out=output, return_receipt=True)
                self.assertEqual(caught.exception.code, 6)
                self.assertEqual([w.category for w in seen], [errors.NodataShadowWarning] * 4)
                del caught
                del output, backing
                gc.collect()
                self.assertIsNotNone(reference())
                faults.cugeo_test_nvtiff_close_failure(1)
                with self.assertRaises(errors.CugeoRasterError):
                    reader.close()
                self.assertFalse(reader.closed)
                faults.cugeo_test_nvtiff_close_failure(0)
                np.testing.assert_array_equal(cp.asnumpy(reference())[::2, ::2], self.cases["shadow"]["masks"][0])
                reader.close()
                gc.collect()
                self.assertIsNone(reference())
            finally:
                faults.cugeo_test_nvtiff_close_failure(0)


if __name__ == "__main__":
    unittest.main()
