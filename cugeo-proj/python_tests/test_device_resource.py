# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeviceResource: CUDA preparation and workspaces allocate from caller memory.

CPU ABI boundary checks always run. CUDA cases need CuPy and a device; skip
without them unless ``CUGEO_PROJ_REQUIRE_CUDA_TESTS=1``.
"""

import ctypes as ct
import gc
import os
import threading
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import numpy as np

import cugeo.proj
from cugeo.proj import device_resource as resource_module
from cugeo.proj._ffi.structures import _DeviceResourceOptions, _Error, _PreparationInfo


class TestDeviceResourceBoundary(unittest.TestCase):
    """CPU checks of proj.h's create/release ABI and callback ownership."""

    def test_construction_passes_admission_arguments_and_preserves_owners(self):
        create_type = ct.CFUNCTYPE(
            ct.c_uint32, ct.POINTER(_DeviceResourceOptions), ct.c_size_t,
            ct.c_size_t, ct.POINTER(_PreparationInfo), ct.POINTER(ct.c_void_p),
            ct.POINTER(_Error),
        )
        for status in (0, 1):
            for context in (None, 0x2468):
                with self.subTest(status=status, context=context):
                    observed, releases, owners = [], [], []

                    @create_type
                    def create(options, budget, retained, info, out, error):
                        value = options.contents
                        observed.append((value.abi_size, value.reserved,
                                         value.cuda_context, value.stream,
                                         budget, retained, bool(info), error.contents.abi_size))
                        if status == 0:
                            owners.append(_DeviceResourceOptions.from_buffer_copy(value))
                            out[0] = 0x5678
                        else:
                            out[0] = None
                        error.contents.code = status
                        return status

                    def release(handle):
                        releases.append(handle.value)
                        options = owners.pop()
                        options.release(options.owner)

                    class Stream:
                        ptr = 0x1234

                    stream = Stream()
                    watched = weakref.ref(stream)
                    allocate, deallocate = mock.Mock(), mock.Mock()
                    library = SimpleNamespace(cugeo_proj_device_resource_create=create,
                                              cugeo_proj_device_resource_release=release)
                    with mock.patch.object(resource_module, "_lib", return_value=library), \
                            mock.patch.object(resource_module, "_current_cuda_context", return_value=0x1357):
                        if status:
                            with self.assertRaises(cugeo.proj.InvalidArgumentError):
                                cugeo.proj.DeviceResource(allocate, deallocate, stream=stream, context=context)
                        else:
                            resource = cugeo.proj.DeviceResource(allocate, deallocate, stream=stream, context=context)
                        del stream
                        gc.collect()
                        if not status:
                            self.assertIsNotNone(watched())
                            resource.close()
                            resource.close()
                        gc.collect()
                        self.assertIsNone(watched())
                    self.assertEqual(observed, [(ct.sizeof(_DeviceResourceOptions), 0,
                                                0x1357 if context is None else context, 0x1234,
                                                0, 0, False, ct.sizeof(_Error))])
                    self.assertEqual(releases, [] if status else [0x5678])
                    allocate.assert_not_called()
                    deallocate.assert_not_called()


class Counting:
    """Stream-ordered CuPy allocations that record every call."""

    def __init__(self, cp):
        self.cp = cp
        self.lock = threading.Lock()
        self.live = {}
        self.allocations = 0
        self.deallocations = 0
        self.fail_with = None
        self.violations = []

    def allocate(self, nbytes, alignment, stream):
        if self.fail_with is not None:
            raise self.fail_with
        pointer = self.cp.cuda.runtime.mallocAsync(nbytes, stream)
        with self.lock:
            if alignment != 256 or pointer % alignment:
                self.violations.append("alignment")
            self.live[pointer] = (nbytes, alignment, stream)
            self.allocations += 1
        return pointer

    def deallocate(self, pointer, nbytes, alignment, stream):
        with self.lock:
            if self.live.pop(pointer, None) != (nbytes, alignment, stream):
                self.violations.append("deallocate does not match allocate")
            self.deallocations += 1
        self.cp.cuda.runtime.freeAsync(pointer, stream)


class TestDeviceResource(unittest.TestCase):
    def setUp(self):
        required = os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") == "1"
        try:
            import cupy as cp

            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
            if not cugeo.proj.built_with_cuda():
                raise RuntimeError("cugeo-proj was built without CUDA")
        except Exception as error:  # noqa: BLE001 - any missing piece skips
            if required:
                raise
            self.skipTest(f"CUDA is unavailable: {error}")
        self.cp = cp
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.counting = Counting(cp)
        self.resource = cugeo.proj.DeviceResource(
            self.counting.allocate, self.counting.deallocate, stream=self.stream
        )

    def tearDown(self):
        resource = getattr(self, "resource", None)
        if resource is not None:
            resource.close()

    def assert_balanced(self):
        self.assertEqual(self.counting.violations, [])
        self.assertEqual(self.counting.live, {})
        self.assertEqual(self.counting.allocations, self.counting.deallocations)

    def test_transformers_allocate_from_the_resource_and_match_the_builtin_allocator(self):
        cp = self.cp
        x = np.array([450000.0, 500000.0, 611280.650891, 100000.0])
        y = np.array([4500000.0, 0.0, 110547.1057, 0.0])
        with cugeo.proj.Transformer.from_crs(32631, 3857) as builtin:
            expected = builtin.transform_device(x, y, return_status=True)
        with cugeo.proj.Transformer.from_crs(
            32631, 3857, device_resource=self.resource
        ) as transformer:
            prepared = self.counting.allocations
            self.assertGreater(prepared, 0)
            actual = transformer.transform_device(x, y, return_status=True)
            self.assertGreater(self.counting.allocations, prepared)
        for left, right in zip(expected, actual):
            np.testing.assert_array_equal(cp.asnumpy(left), cp.asnumpy(right))
        self.assert_balanced()

    def test_frame_and_geocentric_transformers_take_the_resource(self):
        frame = cugeo.proj.FrameTransformer.from_crs(
            2932, 32639, device_resource=self.resource
        )
        self.assertGreater(self.counting.allocations, 0)
        frame.close()
        self.assert_balanced()
        before = self.counting.allocations
        geocentric = cugeo.proj.GeocentricTransformer.from_crs(
            32631, 4978, device_resource=self.resource
        )
        self.assertGreater(self.counting.allocations, before)
        geocentric.close()
        self.assert_balanced()

    def test_exhaustion_raises_out_of_memory_and_other_failures_raise_cuda_error(self):
        self.counting.fail_with = MemoryError("pool exhausted")
        with self.assertRaises(cugeo.proj.OutOfMemoryError) as raised:
            cugeo.proj.Transformer.from_crs(4326, 32631, device_resource=self.resource)
        self.assertIsInstance(raised.exception, MemoryError)
        self.assertIs(raised.exception.__cause__, self.counting.fail_with)

        self.counting.fail_with = RuntimeError("allocator fault")
        with self.assertRaises(cugeo.proj.CudaError) as raised:
            cugeo.proj.Transformer.from_crs(4326, 32631, device_resource=self.resource)
        self.assertNotIsInstance(raised.exception, MemoryError)
        self.assertIs(raised.exception.__cause__, self.counting.fail_with)

        self.counting.fail_with = None
        with cugeo.proj.Transformer.from_crs(4326, 32631, device_resource=self.resource):
            pass
        self.assert_balanced()

    def test_transformers_retain_the_resource_until_released(self):
        transformer = cugeo.proj.Transformer.from_crs(
            4326, 32631, device_resource=self.resource
        )
        live_before = len(resource_module._live)
        self.resource.close()
        self.assertEqual(len(resource_module._live), live_before)
        with self.assertRaises(ValueError):
            cugeo.proj.Transformer.from_crs(4326, 32631, device_resource=self.resource)
        transformer.close()
        gc.collect()
        self.assertEqual(len(resource_module._live), live_before - 1)
        self.assert_balanced()

    def test_malformed_resources_are_refused(self):
        with self.assertRaises(cugeo.proj.InvalidArgumentError):
            cugeo.proj.DeviceResource(
                self.counting.allocate, self.counting.deallocate, stream=0
            )
        with self.assertRaises(TypeError):
            cugeo.proj.Transformer.from_crs(4326, 32631, device_resource=object())
        self.assertEqual(self.counting.allocations, 0)

    def test_a_failed_construction_retains_no_callbacks(self):
        live_before = len(resource_module._live)
        allocator = Counting(self.cp)
        watched = weakref.ref(allocator)
        refusal = RuntimeError("CUDA unavailable: no current CUDA context")
        with mock.patch.object(
            resource_module, "_current_cuda_context", side_effect=refusal
        ):
            with self.assertRaises(RuntimeError):
                cugeo.proj.DeviceResource(
                    allocator.allocate, allocator.deallocate, stream=self.stream
                )
        with self.assertRaises(cugeo.proj.InvalidArgumentError):
            cugeo.proj.DeviceResource(allocator.allocate, allocator.deallocate, stream=0)
        self.assertEqual(len(resource_module._live), live_before)
        del allocator
        gc.collect()
        self.assertIsNone(watched())

    def test_the_resource_keeps_its_stream_until_released(self):
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        watched = weakref.ref(stream)
        resource = cugeo.proj.DeviceResource(
            self.counting.allocate, self.counting.deallocate, stream=stream
        )
        del stream
        gc.collect()
        self.assertIsNotNone(watched())
        transformer = cugeo.proj.Transformer.from_crs(
            32631, 3857, device_resource=resource
        )
        resource.close()
        gc.collect()
        self.assertIsNotNone(watched())
        x, y = transformer.transform_device(np.array([500000.0]), np.array([0.0]))
        self.assertTrue(np.isfinite(cp.asnumpy(x)).all())
        transformer.close()
        gc.collect()
        self.assertIsNone(watched())
        self.assert_balanced()

    def test_stream_ordered_pool_arrays_run_through_a_resource(self):
        cp = self.cp
        x = np.array([450000.0, 500000.0, 611280.650891, 100000.0])
        y = np.array([4500000.0, 0.0, 110547.1057, 0.0])
        with cugeo.proj.Transformer.from_crs(32631, 3857) as builtin:
            expected = builtin.transform_device(x, y, return_status=True)
        pool = cp.get_default_memory_pool()
        cp.cuda.set_allocator(cp.cuda.MemoryAsyncPool().malloc)
        try:
            with self.stream:
                device_x = cp.asarray(x)
                device_y = cp.asarray(y)
            with cugeo.proj.Transformer.from_crs(
                32631, 3857, device_resource=self.resource
            ) as transformer:
                actual = transformer.transform_device(
                    device_x, device_y, return_status=True, stream=self.stream
                )
            for left, right in zip(expected, actual):
                np.testing.assert_array_equal(cp.asnumpy(left), cp.asnumpy(right))
        finally:
            cp.cuda.set_allocator(pool.malloc)
        self.assert_balanced()

    def test_device_methods_allocate_their_arrays_under_the_call_stream(self):
        cp = self.cp
        call_stream = self.stream
        pool = cp.get_default_memory_pool()
        streams = []

        def recording(nbytes):
            streams.append(cp.cuda.get_current_stream().ptr)
            return pool.malloc(nbytes)

        def ramp(start, step, count=8):
            return cp.asarray([start + step * row for row in range(count)])

        calls = [
            (
                "Transformer",
                lambda: cugeo.proj.Transformer.from_crs(
                    32631, 3857, device_resource=self.resource
                ),
                (ramp(450000.0, 12500.0), ramp(4500000.0, 50000.0)),
                {"return_status": True},
            ),
            (
                "FrameTransformer",
                lambda: cugeo.proj.FrameTransformer.from_crs(
                    2932, 32639, device_resource=self.resource
                ),
                (ramp(200000.0, 1250.0), ramp(400000.0, 1250.0), ramp(10.0, -5.0)),
                {},
            ),
            (
                "GeocentricTransformer",
                lambda: cugeo.proj.GeocentricTransformer.from_crs(
                    32631, 4978, device_resource=self.resource
                ),
                (ramp(450000.0, 12500.0), ramp(4500000.0, 50000.0)),
                {},
            ),
            (
                "HelmertTransformer",
                lambda: cugeo.proj.HelmertTransformer.from_crs(4614, 4979),
                (ramp(51.2, -0.05), ramp(25.3, -0.05), ramp(10.0, -5.0)),
                {},
            ),
        ]
        cp.cuda.get_current_stream().synchronize()
        self.assertNotEqual(cp.cuda.get_current_stream().ptr, call_stream.ptr)
        for name, create, inputs, options in calls:
            with self.subTest(name):
                transformer = create()
                streams.clear()
                cp.cuda.set_allocator(recording)
                try:
                    result = transformer.transform_device(
                        *inputs, stream=call_stream, **options
                    )
                    if hasattr(result, "wait"):
                        result.wait()
                        result.close()
                finally:
                    cp.cuda.set_allocator(pool.malloc)
                    if hasattr(transformer, "close"):
                        transformer.close()
                self.assertTrue(streams, f"{name} allocated nothing through CuPy")
                self.assertEqual(set(streams), {call_stream.ptr})

    def test_the_resource_stream_must_not_be_capturing(self):
        cp = self.cp
        self.stream.begin_capture()
        try:
            with self.assertRaises(cugeo.proj.CaptureError):
                cugeo.proj.Transformer.from_crs(
                    4326, 32631, device_resource=self.resource
                )
        finally:
            self.stream.end_capture()
        self.assertEqual(self.counting.allocations, 0)
        self.assertIsInstance(cp.cuda.runtime.getDevice(), int)

    def test_a_handle_is_an_opaque_pointer(self):
        self.assertIsInstance(resource_module._handle(self.resource), ct.c_void_p)
        self.assertIsNone(resource_module._handle(None))


if __name__ == "__main__":
    unittest.main()
