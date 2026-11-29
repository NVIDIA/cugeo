# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand native ordinary/advanced stream-policy qualification."""
from cugeo.raster.windows import Window as RasterWindow
from cugeo.raster.enums import Resampling as RasterResampling

import os
import unittest
import ctypes as ct
from contextlib import ExitStack

import numpy as np
from affine import Affine

from cugeo.raster import CugeoRasterError, io, _read_geometry as geometry
from cugeo.raster.io import _masks_cuda as bridge
from python_tests.test_jpeg2000_masks_cuda import CORPUS, FACTS, reference, sample_reference


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JP2_MASKS_CUDA") == "1", "on-demand JP2 CUDA suite")
class Jpeg2000NativeStreams(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp
        import cupy as cp
        cp.empty(1)
        cls.context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)

    def arrays(self, prepared, shape, bands=3):
        scratch = None
        if prepared.scratch_shape:
            source_bands, height, width = prepared.scratch_shape
            scratch = cp.empty((height, width, source_bands), dtype=prepared.scratch_dtype).transpose(2, 0, 1)
        height, width = shape
        backing = cp.full((2 * height, 2 * width, 2 * bands), 93, dtype=prepared.scratch_dtype)
        destination = backing[::2, ::2, ::2].transpose(2, 0, 1)
        status = cp.full(height * width, 93, dtype="uint8")
        validity = cp.full((height * width + 7) // 8, 165, dtype="uint8")
        return backing, dict(decode_scratch=scratch, destination=destination,
                            status=status, destination_validity=validity)

    def test_native_ordinary_default_sentinels_and_explicit_stream_pixels_masks(self):
        for name in ("native_nodata", "native_nodata_u16"):
            fact = FACTS[name]
            _, height, width = fact["shape"]
            pixels, masks = reference(fact, 0)
            shape = (7, 11)
            for handle in (0, 1, 2, cp.cuda.Stream(non_blocking=True)):
                selected = int(getattr(handle, "ptr", handle))
                for window, boundless in ((RasterWindow(0, 0, width, height), False),
                                          (RasterWindow(-.25, 1.25, width - 2.5, height - 2.5), False),
                                          (RasterWindow(-40, -20, 7, 5), True)):
                    with self.subTest(source=name, stream=selected, window=window), cp.cuda.ExternalStream(selected):
                        source = io.jpeg2000.Jpeg2000Source(CORPUS / fact["path"])
                        request = geometry.request(window, source.info, shape, boundless=boundless,
                                                   fill_value=7 if boundless else None)
                        prepared = source._prepare_window_device(geometry=request, destination_shape=shape,
                            context=self.context, stream=handle, max_compressed_bytes=1 << 20,
                            resampling=RasterResampling.nearest, source_nodata=None, discard_levels=0)
                        producer = cp.cuda.Stream(non_blocking=True)
                        ready = cp.cuda.Event()
                        with producer:
                            backing, arrays = self.arrays(prepared, shape)
                            ready.record(producer)
                        cp.cuda.ExternalStream(selected).wait_event(ready)
                        try:
                            execution = prepared.enqueue(**arrays, stream=handle)
                        except BaseException:
                            prepared.close()
                            source.close()
                            raise
                        source.close()
                        prepared.close()
                        with execution:
                            execution.wait()
                            expected = sample_reference(fact, pixels, window, boundless, shape, 0,
                                                        padding=7 if boundless else 0)
                            np.testing.assert_array_equal(cp.asnumpy(arrays["destination"]), expected)
                            expected_backing = np.full(backing.shape, 93, dtype=fact["dtype"])
                            expected_backing[::2, ::2, ::2] = expected.transpose(1, 2, 0)
                            np.testing.assert_array_equal(cp.asnumpy(backing), expected_backing)
                            coverage = sample_reference(fact, np.ones_like(masks), window, boundless, shape, 0)[0]
                            bits = np.unpackbits(cp.asnumpy(arrays["destination_validity"]), bitorder="little")
                            np.testing.assert_array_equal(bits[:coverage.size].reshape(shape), coverage)
                        with io.open(CORPUS / fact["path"]) as reader:
                            actual = reader.read_masks(window=window, boundless=boundless,
                                out_shape=(3, *shape), stream=handle, overview_policy="base")
                        cp.cuda.ExternalStream(selected).synchronize()
                        np.testing.assert_array_equal(cp.asnumpy(actual),
                            sample_reference(fact, masks, window, boundless, shape, 0))

    def test_default_stream_partial_codec_failure_drains_and_releases_pool(self):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        boundary = os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY")
        if not boundary:
            raise RuntimeError("requested stream qualification requires the existing SDK failure boundary")
        control = ct.CDLL(boundary)
        control.cugeo_test_decode_failure_after.argtypes = [ct.c_uint]
        control.cugeo_test_decode_failure_after.restype = None
        control.cugeo_test_successful_decodes.restype = ct.c_uint
        fact = FACTS["raw_u8_c4"]
        pixels, _ = reference(fact, 1)
        shape = (7, 11)
        for handle in (0, 1, 2):
            with self.subTest(stream=handle), cp.cuda.ExternalStream(handle), ExitStack() as owners:
                device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=self.context,
                    device_ordinal=0, capacity_bytes=128 << 20, record_capacity=128))
                pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=self.context,
                    device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
                pool = owners.enter_context(Jpeg2000Pool.create(context=self.context,
                    device_resource=device, pinned_resource=pinned, decoder_lanes=1))
                source = owners.enter_context(io.jpeg2000.Jpeg2000Source(CORPUS / fact["path"]))
                window = RasterWindow(0, 0, source.info.width, source.info.height)
                request = geometry.request(window, source.info, shape, boundless=False, fill_value=None)
                prepared = owners.enter_context(source._prepare_window_device(geometry=request,
                    destination_shape=shape, context=self.context, stream=handle,
                    max_compressed_bytes=1 << 20, resampling=RasterResampling.nearest,
                    source_nodata=None, discard_levels=1, pool=pool))
                backing, arrays = self.arrays(prepared, shape, bands=4)
                with prepared.enqueue(**arrays, stream=handle) as warm:
                    warm.wait()
                backing.fill(93)
                arrays["status"].fill(93)
                arrays["destination_validity"].fill(165)
                control.cugeo_test_decode_failure_after(2)
                try:
                    with self.assertRaises(CugeoRasterError) as caught:
                        prepared.enqueue(**arrays, stream=handle)
                    self.assertEqual(caught.exception.code, 4)
                    self.assertGreater(control.cugeo_test_successful_decodes(), 0)
                finally:
                    control.cugeo_test_decode_failure_after(0)
                self.assertEqual(pool.info().leased_states, 0)
                np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                np.testing.assert_array_equal(cp.asnumpy(arrays["status"]), 93)
                np.testing.assert_array_equal(cp.asnumpy(arrays["destination_validity"]), 165)
                with prepared.enqueue(**arrays, stream=handle) as recovered:
                    recovered.wait()
                    np.testing.assert_array_equal(cp.asnumpy(arrays["destination"]),
                        sample_reference(fact, pixels, window, False, shape, 1))
                prepared.close()
                source.close()
                pool.trim()
                self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))

    def test_advanced_affine_default_and_caller_streams_match_oracle(self):
        fact = FACTS["native_nodata"]
        pixels, _ = reference(fact, 0)
        shape = (7, 11)
        stream = cp.cuda.Stream(non_blocking=True)
        for outside in (False, True):
            window = RasterWindow(-40, -20, 7, 5) if outside else RasterWindow(0, 0, 32, 16)
            transform = Affine(window.width / shape[1], 0, window.col_off,
                               0, window.height / shape[0], window.row_off)
            with self.subTest(outside=outside), stream, io.jpeg2000.Jpeg2000Source(CORPUS / fact["path"]) as source:
                with source.prepare_affine_device(destination_shape=shape, destination_to_source=transform,
                    context=self.context, stream=stream, max_compressed_bytes=1 << 20,
                    output_fill=7, source_nodata=None) as prepared:
                    backing, arrays = self.arrays(prepared, shape)
                    for sentinel in (0, 1, 2):
                        stream.synchronize()
                        with self.subTest(stream=sentinel), cp.cuda.ExternalStream(sentinel):
                            with prepared.enqueue(**arrays, stream=sentinel) as execution:
                                execution.wait()
                            expected = sample_reference(fact, pixels, window, outside, shape, 0, padding=7)
                            np.testing.assert_array_equal(cp.asnumpy(arrays["destination"]), expected)
                    with prepared.enqueue(**arrays, stream=stream) as execution:
                        execution.wait()
                        expected = sample_reference(fact, pixels, window, outside, shape, 0, padding=7)
                        np.testing.assert_array_equal(cp.asnumpy(arrays["destination"]), expected)


if __name__ == "__main__":
    unittest.main()
