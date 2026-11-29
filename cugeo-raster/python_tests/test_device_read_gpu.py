# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes as ct
import hashlib
import os
import pathlib
import threading
import unittest

import numpy as np

import cugeo.raster
from cugeo.raster._ffi.errors import ErrorCode
from cugeo.raster.io import _nvtiff_abi, _nvtiff_convert, nvtiff


RUN_GPU = os.environ.get("CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU") == "1"
FIXTURE = (
    pathlib.Path(__file__).parents[1] / "tests/data/sentinel2_bgr_10m_1001x1001.tif"
)
FROZEN_ORACLE_SHA256 = {
    (0, 0, 1001, 1001): "c329692061185243bba1bffd868c0bb0c21360b335517575f955310f53905e25",
    (17, 23, 513, 769): "0c6b02e087941299590ad4654925816e7c8f79382291b76d00f42635ad3c37fe",
    (745, 745, 256, 256): "76b8196c2cb31a599424e771e8f9251bdc078db80c8482e6337a847e28d134c2",
}


def _mixed_windows():
    shapes = (
        (1, 1),
        (7, 5),
        (31, 17),
        (64, 63),
        (127, 64),
        (128, 129),
        (191, 192),
        (256, 255),
        (319, 320),
        (384, 383),
        (511, 509),
        (512, 512),
        (73, 211),
        (257, 97),
        (13, 499),
        (499, 13),
    )
    windows = list(FROZEN_ORACLE_SHA256)
    for index in range(61):
        width, height = shapes[index % len(shapes)]
        if index == 2:
            windows.append(windows[4])
            continue
        x = (index * 97 + 11) % (1001 - width + 1)
        y = (index * 193 + 23) % (1001 - height + 1)
        windows.append((x, y, width, height))
    return tuple(windows)


class _Stream:
    def __init__(self, cuda):
        self._cuda = cuda
        handle = ct.c_void_p()
        if cuda.cudaStreamCreateWithFlags(ct.byref(handle), 1) != 0:
            raise RuntimeError("cudaStreamCreateWithFlags failed")
        self.ptr = handle.value

    def close(self):
        if self.ptr:
            if self._cuda.cudaStreamDestroy(ct.c_void_p(self.ptr)) != 0:
                raise RuntimeError("cudaStreamDestroy failed")
            self.ptr = 0


class _CallerChain:
    """Queue a pending destination producer and a pinned consumer on one stream."""

    def __init__(self, test, stream, output):
        self.test, self.cuda, self.stream, self.output = test, test.cuda, stream, output
        self.callback_type = ct.CFUNCTYPE(None, ct.c_void_p)
        for name, types in {
            "cudaLaunchHostFunc": [ct.c_void_p, self.callback_type, ct.c_void_p],
            "cudaMemsetAsync": [ct.c_void_p, ct.c_int, ct.c_size_t, ct.c_void_p],
            "cudaMemcpyAsync": [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_void_p],
            "cudaStreamSynchronize": [ct.c_void_p],
            "cudaHostAlloc": [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_uint],
            "cudaFreeHost": [ct.c_void_p],
        }.items():
            getattr(self.cuda, name).argtypes = types
            getattr(self.cuda, name).restype = ct.c_int
        self.host = ct.c_void_p()
        test.assertEqual(self.cuda.cudaHostAlloc(ct.byref(self.host), output.extent_bytes, 0), 0)
        self.release = threading.Event()
        self.entered = threading.Event()

        def gate(_):
            self.entered.set()
            self.release.wait()

        self.callback = self.callback_type(gate)
        test.addCleanup(self.close)

    def produce(self):
        self.test.assertEqual(self.cuda.cudaLaunchHostFunc(self.stream.ptr, self.callback, None), 0)
        self.test.assertTrue(self.entered.wait(10), "caller producer never started")
        self.test.assertEqual(self.cuda.cudaMemsetAsync(
            self.output.pointer, 0xA5, self.output.extent_bytes, self.stream.ptr
        ), 0)
        # The SDK may host-wait while staging. Release independently of enqueue
        # returning; no elapsed-time result is part of the assertion.
        self.timer = threading.Timer(0.3, self.release.set)
        self.timer.start()

    def consume(self):
        self.test.assertEqual(self.cuda.cudaMemcpyAsync(
            self.host, self.output.pointer, self.output.extent_bytes, 2, self.stream.ptr
        ), 0)
        self.test.assertEqual(self.cuda.cudaStreamSynchronize(self.stream.ptr), 0)
        return ct.string_at(self.host, self.output.extent_bytes)

    def close(self):
        self.release.set()
        if hasattr(self, "timer"):
            self.timer.join()
        if self.stream.ptr:
            self.test.assertEqual(self.cuda.cudaStreamSynchronize(self.stream.ptr), 0)
        if self.host:
            self.test.assertEqual(self.cuda.cudaFreeHost(self.host), 0)
            self.host = None


class _DeviceArray:
    def __init__(self, cuda, stream, window, pitch):
        self._cuda = cuda
        self.width = window[2]
        self.height = window[3]
        self.pitch = pitch
        self.extent_bytes = pitch * self.height
        pointer = ct.c_void_p()
        if cuda.cudaMalloc(ct.byref(pointer), self.extent_bytes) != 0:
            raise RuntimeError("cudaMalloc failed")
        self.pointer = pointer.value
        if cuda.cudaMemset(pointer, 0xA5, self.extent_bytes) != 0:
            raise RuntimeError("cudaMemset failed")
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": (3, self.height, self.width),
            "typestr": "<u2",
            "data": (self.pointer, False),
            "strides": (2, self.pitch, 6),
            "stream": stream.ptr,
        }

    def copy(self):
        storage = (ct.c_ubyte * self.extent_bytes)()
        if self._cuda.cudaMemcpy(
            storage, ct.c_void_p(self.pointer), self.extent_bytes, 2
        ):
            raise RuntimeError("cudaMemcpy device-to-host failed")
        view = np.ndarray(
            (self.height, self.width, 3),
            dtype=np.uint16,
            buffer=storage,
            strides=(self.pitch, 6, 2),
        )
        for row in range(self.height):
            padding = bytes(
                storage[row * self.pitch + self.width * 6 : (row + 1) * self.pitch]
            )
            if padding != b"\xa5" * len(padding):
                raise AssertionError("device-read modified destination row padding")
        return view.copy()

    def close(self):
        if self.pointer:
            if self._cuda.cudaFree(ct.c_void_p(self.pointer)) != 0:
                raise RuntimeError("cudaFree failed")
            self.pointer = 0


@unittest.skipUnless(
    RUN_GPU,
    "set CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU=1 with a visible GPU/nvTIFF build",
)
class DeviceReadGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cuda = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDART", "libcudart.so"))
        cls.driver = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDA_DRIVER", "libcuda.so.1"))
        cls.cuda.cudaSetDevice.argtypes = [ct.c_int]
        cls.cuda.cudaSetDevice.restype = ct.c_int
        cls.cuda.cudaStreamCreateWithFlags.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.c_uint,
        ]
        cls.cuda.cudaStreamCreateWithFlags.restype = ct.c_int
        cls.cuda.cudaStreamDestroy.argtypes = [ct.c_void_p]
        cls.cuda.cudaStreamDestroy.restype = ct.c_int
        cls.cuda.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
        cls.cuda.cudaMalloc.restype = ct.c_int
        cls.cuda.cudaMemset.argtypes = [ct.c_void_p, ct.c_int, ct.c_size_t]
        cls.cuda.cudaMemset.restype = ct.c_int
        cls.cuda.cudaMemsetAsync.argtypes = [ct.c_void_p, ct.c_int, ct.c_size_t, ct.c_void_p]
        cls.cuda.cudaMemsetAsync.restype = ct.c_int
        cls.cuda.cudaMemcpy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int]
        cls.cuda.cudaMemcpy.restype = ct.c_int
        cls.cuda.cudaFree.argtypes = [ct.c_void_p]
        cls.cuda.cudaFree.restype = ct.c_int
        cls.driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
        cls.driver.cuCtxGetCurrent.restype = ct.c_int
        cls.driver.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        cls.driver.cuCtxSetCurrent.restype = ct.c_int
        cls.driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
        cls.driver.cuCtxCreate_v2.restype = ct.c_int
        cls.driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
        cls.driver.cuCtxDestroy_v2.restype = ct.c_int
        cls.driver.cuStreamCreate.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint]
        cls.driver.cuStreamCreate.restype = ct.c_int
        cls.driver.cuStreamDestroy_v2.argtypes = [ct.c_void_p]
        cls.driver.cuStreamDestroy_v2.restype = ct.c_int

    def setUp(self):
        self.assertEqual(self.cuda.cudaSetDevice(0), 0)
        context = ct.c_void_p()
        self.assertEqual(self.driver.cuCtxGetCurrent(ct.byref(context)), 0)
        self.assertTrue(context.value)
        self.context = context.value

    def _own(self, owner):
        self.addCleanup(owner.close)
        return owner

    def tearDown(self):
        if getattr(self, "_shutdown_before_cleanup", False):
            nvtiff.shutdown_default_pool()

    def _stream(self):
        return self._own(_Stream(self.cuda))

    def _outputs(self, stream, windows):
        return [
            self._own(
                _DeviceArray(
                    self.cuda,
                    stream,
                    window,
                    window[2] * 6 + 2 * (index % 31 + 1),
                )
            )
            for index, window in enumerate(windows)
        ]

    def _specifications(self, windows, outputs):
        return tuple(
            nvtiff.DeviceReadRequestSpec(
                1000 + index,
                cugeo.raster.windows.Window(*window),
                nvtiff.DeviceReadDestinationSpec.from_array(output),
            )
            for index, (window, output) in enumerate(zip(windows, outputs))
        )

    def _requests(self, windows, outputs):
        return tuple(
            nvtiff.DeviceReadRequest(1000 + index, cugeo.raster.windows.Window(*window), output)
            for index, (window, output) in enumerate(zip(windows, outputs))
        )

    def _resource(self, stream, capacity, residency):
        return self._own(
            cugeo.raster.cuda.MemoryResource.cuda_async_pool(
                cuda_context=self.context,
                device_ordinal=0,
                capacity_bytes=capacity,
                record_capacity=1024,
                residency=residency,
            )
        )

    def _isolated_context(self):
        self._shutdown_before_cleanup = True
        original = self.context
        context = ct.c_void_p()
        self.assertEqual(self.driver.cuCtxCreate_v2(ct.byref(context), 0, 0), 0)
        self.context = context.value

        def restore():
            self.assertEqual(self.driver.cuCtxDestroy_v2(context), 0)
            self.assertEqual(self.driver.cuCtxSetCurrent(ct.c_void_p(original)), 0)
            self.context = original

        self.addCleanup(restore)
        self.addCleanup(nvtiff.shutdown_default_pool)

    def _resources(self, stream, device_capacity, pinned_capacity):
        return (
            self._resource(stream, device_capacity, "cuda-device"),
            self._resource(stream, pinned_capacity, "pinned-host"),
        )

    def _admission(self, plan, device_capacity, pinned_capacity, operations=1):
        per_operation = (
            plan.info.caller_output_capacity_bytes + device_capacity + pinned_capacity
        )
        return (
            self._own(cugeo.raster.cuda.MemoryAdmission(per_operation * operations, 8)),
            per_operation,
        )

    def _assert_pixels(self, dataset, windows, outputs):
        for window, output in zip(windows, outputs):
            window = cugeo.raster.windows.Window(*window)
            expected = dataset.read(window=window, out=np.empty((3, window.height, window.width), dtype=np.uint16)).transpose(1, 2, 0)
            actual = output.copy()
            np.testing.assert_array_equal(actual, expected)
            if window in FROZEN_ORACLE_SHA256:
                self.assertEqual(
                    hashlib.sha256(actual.tobytes(order="C")).hexdigest(),
                    FROZEN_ORACLE_SHA256[window],
                )

    def _wait_with_tail(self, execution):
        count = len(execution.results)
        values = (_nvtiff_abi._ResultV1 * (count + 2))()
        for value in values:
            value.abi_size = ct.sizeof(_nvtiff_abi._ResultV1)
        values[count].request_id = 0xFEEDFACE
        values[count].status = nvtiff.DeviceReadStatus.CANCELLED_BEFORE_SUBMIT
        values[count + 1].request_id = 0xDEADBEEF
        values[count + 1].status = nvtiff.DeviceReadStatus.UNSUPPORTED
        tail_address = ct.addressof(values) + count * ct.sizeof(_nvtiff_abi._ResultV1)
        tail_size = 2 * ct.sizeof(_nvtiff_abi._ResultV1)
        tail_before = ct.string_at(tail_address, tail_size)
        receipt = _nvtiff_convert._receipt_record()
        error = nvtiff._core._error()
        nvtiff._core._check(
            _nvtiff_abi._library().cugeo_raster_device_read_execution_wait_v1(
                execution._handle,
                values,
                len(values),
                ct.byref(receipt),
                ct.byref(error),
            ),
            error,
        )
        self.assertEqual(ct.string_at(tail_address, tail_size), tail_before)
        return execution.wait()

    def test_public_64_region_order_busy_tail_context_retry_and_pixels(self):
        windows = _mixed_windows()
        self.assertEqual(len(windows), 64)
        self.assertEqual(windows[5], windows[4])
        stream = self._stream()
        outputs = self._outputs(stream, windows)
        blocked_outputs = self._outputs(stream, windows)
        blocked_before = [output.copy() for output in blocked_outputs]
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(
                nvtiff.plan_device_reads(
                    dataset,
                    self._specifications(windows, outputs),
                    backend="nvtiff",
                )
            )
            capacity = 256 * 1024 * 1024
            device_resource, pinned_resource = self._resources(
                stream, capacity, capacity
            )
            admission, admission_bytes = self._admission(
                plan, capacity, capacity, operations=2
            )
            prepared = self._own(
                plan.prepare(
                    stream=stream,
                    device_resource=device_resource,
                    pinned_resource=pinned_resource,
                    admission=admission,
                )
            )
            execution = self._own(prepared.enqueue(self._requests(windows, outputs)))
            self.assertEqual(
                [result.status for result in execution.results],
                [nvtiff.DeviceReadStatus.SUBMITTED] * len(windows),
            )
            self.assertEqual(admission.info().current_bytes, admission_bytes)
            self.assertEqual(admission.info().live_leases, 1)

            with self.assertRaises(nvtiff.DeviceReadSubmissionError) as caught:
                prepared.enqueue(self._requests(windows, blocked_outputs))
            self.assertEqual(
                [result.status for result in caught.exception.results],
                [nvtiff.DeviceReadStatus.WOULD_BLOCK] * len(windows),
            )
            self.assertEqual(
                [result.raw_backend_status for result in caught.exception.results],
                [None] * len(windows),
            )
            self.assertEqual(
                [result.request_index for result in caught.exception.results],
                list(range(len(windows))),
            )
            for output, before in zip(blocked_outputs, blocked_before):
                np.testing.assert_array_equal(output.copy(), before)

            results, receipt = self._wait_with_tail(execution)
            self.assertEqual(
                [result.request_id for result in results],
                [1000 + index for index in range(len(windows))],
            )
            self.assertEqual(
                [result.request_index for result in results], list(range(len(windows)))
            )
            self.assertEqual([result.window for result in results], list(windows))
            self.assertEqual(
                [result.status for result in results],
                [nvtiff.DeviceReadStatus.COMPLETED] * len(windows),
            )
            self.assertTrue(execution.query())
            self.assertTrue(receipt.device_complete)
            self.assertEqual(receipt.support_probe_calls, 1)
            self.assertEqual(receipt.decode_calls, 1)
            self.assertEqual(receipt.subbatch_count, 1)
            self.assertEqual(receipt.conversion_bytes, 0)
            self.assertEqual(receipt.caller_output_allocation_calls, 0)
            self.assertEqual(receipt.admission_bytes, admission_bytes)
            self.assertIsNone(receipt.h2d_bytes)
            self.assertIsNone(receipt.d2h_bytes)
            self.assertIsNone(receipt.d2d_bytes)
            self.assertIsNone(receipt.storage_read_bytes)
            self.assertIsNone(receipt.foreign_device_bytes)
            self.assertIsNone(receipt.foreign_pinned_bytes)
            self.assertIsNone(receipt.allocator_bypass_count)
            self.assertIsNotNone(receipt.device_resource)
            self.assertIsNotNone(receipt.pinned_resource)
            self.assertEqual(admission.info().current_bytes, 0)
            self.assertEqual(admission.info().live_leases, 0)
            self.assertEqual(admission.info().requests, 1)
            self.assertEqual(admission.info().acquired, 1)
            self.assertEqual(admission.info().would_block, 0)
            self._assert_pixels(dataset, windows, outputs)

            frozen_device_resource = receipt.device_resource
            frozen_pinned_resource = receipt.pinned_resource
            frozen_explain = execution.explain()
            chronology = execution.chronology()
            self.assertEqual(chronology["schema_version"], 1)
            self.assertEqual(chronology["source"], "device-read-receipt-v1")
            self.assertEqual(
                [event["phase"] for event in chronology["events"]],
                [
                    "plan",
                    "codec-prepare",
                    "submit",
                    "decode",
                    "conversion-layout",
                    "completion",
                ],
            )
            self.assertTrue(all(not event.get("fallback", False) for event in chronology["events"]))
            self.assertEqual(chronology["receipt"], frozen_explain)
            self.assertEqual(
                [result["request_id"] for result in chronology["results"]],
                [result.request_id for result in results],
            )
            successor = self._own(
                prepared.enqueue(self._requests(windows, blocked_outputs))
            )
            successor_results, successor_receipt = successor.wait()
            self.assertEqual(
                [result.status for result in successor_results],
                [nvtiff.DeviceReadStatus.COMPLETED] * len(windows),
            )
            self.assertTrue(successor_receipt.device_complete)
            self._assert_pixels(dataset, windows, blocked_outputs)
            # Generic resource diagnostics are cumulative shared-ledger
            # snapshots, but an execution freezes its first successful
            # completion observation. Reusing the same resources must not
            # rewrite the old Rust/C receipt or its Python representation.
            repeated_results, repeated_receipt = execution.wait()
            self.assertEqual(repeated_results, results)
            self.assertEqual(repeated_receipt, receipt)
            self.assertEqual(repeated_receipt.device_resource, frozen_device_resource)
            self.assertEqual(repeated_receipt.pinned_resource, frozen_pinned_resource)
            self.assertEqual(execution.explain(), frozen_explain)
            self.assertEqual(admission.info().requests, 2)
            self.assertEqual(admission.info().acquired, 2)
            self.assertEqual(admission.info().live_leases, 0)

            self.assertEqual(self.driver.cuCtxSetCurrent(ct.c_void_p()), 0)
            try:
                with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "context"):
                    execution.close()
                self.assertTrue(execution._handle)
            finally:
                self.assertEqual(
                    self.driver.cuCtxSetCurrent(ct.c_void_p(self.context)), 0
                )
            execution.close()
            self.assertFalse(execution._handle)

    def test_batch_caller_producer_consumer_and_destroy_after_owner_close(self):
        # On-demand GPU tier, registered by tools/test-gpu.sh. The caller
        # stream carries both destination initialization and the consumer.
        windows = tuple(FROZEN_ORACLE_SHA256)
        stream = self._stream()
        outputs = self._outputs(stream, windows)
        chains = [_CallerChain(self, stream, output) for output in outputs]
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(nvtiff.plan_device_reads(
                dataset, self._specifications(windows, outputs), backend="nvtiff"
            ))
            capacity = 256 * 1024 * 1024
            device, pinned = self._resources(stream, capacity, capacity)
            admission, _ = self._admission(plan, capacity, capacity)
            prepared = self._own(plan.prepare(
                stream=stream, device_resource=device, pinned_resource=pinned,
                admission=admission,
            ))
            chains[0].produce()
            execution = self._own(prepared.enqueue(self._requests(windows, outputs)))
            prepared.close()
            plan.close()
            dataset.close()
            for resource in (device, pinned):
                with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                    resource.close()
                self.assertEqual(caught.exception.code, ErrorCode.BUFFER_ERROR)
            raw = [chain.consume() for chain in chains]
            execution.wait()
            stream.close()
            execution.close()
            device.close()
            pinned.close()
            self.assertEqual(admission.info().live_leases, 0)
            for window, output, storage in zip(windows, outputs, raw):
                pixels = np.ndarray((output.height, output.width, 3), dtype="<u2",
                                    buffer=storage, strides=(output.pitch, 6, 2))
                self.assertEqual(hashlib.sha256(pixels.tobytes()).hexdigest(),
                                 FROZEN_ORACLE_SHA256[window])
                for row in range(output.height):
                    padding = storage[row * output.pitch + output.width * 6:(row + 1) * output.pitch]
                    self.assertEqual(padding, b"\xa5" * len(padding))

    def test_pre_submit_admission_rejection_is_nonmutating(self):
        windows = _mixed_windows()
        stream = self._stream()
        outputs = self._outputs(stream, windows)
        before = [output.copy() for output in outputs]
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(
                nvtiff.plan_device_reads(
                    dataset,
                    self._specifications(windows, outputs),
                    backend="nvtiff",
                )
            )
            capacity = 256 * 1024 * 1024
            device_resource, pinned_resource = self._resources(
                stream, capacity, capacity
            )
            admission, admission_bytes = self._admission(plan, capacity, capacity)
            prepared = self._own(
                plan.prepare(
                    stream=stream,
                    device_resource=device_resource,
                    pinned_resource=pinned_resource,
                    admission=admission,
                )
            )
            lease = admission.try_admit(admission_bytes)
            self.assertIsNotNone(lease)
            self._own(lease)
            with self.assertRaises(nvtiff.DeviceReadSubmissionError) as caught:
                prepared.enqueue(self._requests(windows, outputs))
            self.assertEqual(
                [result.status for result in caught.exception.results],
                [nvtiff.DeviceReadStatus.WOULD_BLOCK] * len(windows),
            )
            for output, original in zip(outputs, before):
                np.testing.assert_array_equal(output.copy(), original)
            self.assertEqual(admission.info().acquired, 1)
            self.assertEqual(admission.info().would_block, 1)

    def test_two_prepared_objects_and_close_before_wait(self):
        windows = _mixed_windows()
        stream_a = self._stream()
        stream_b = self._stream()
        outputs_a = self._outputs(stream_a, windows)
        outputs_b = self._outputs(stream_b, windows)
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(
                nvtiff.plan_device_reads(
                    dataset,
                    self._specifications(windows, outputs_a),
                    backend="nvtiff",
                )
            )
            capacity = 256 * 1024 * 1024
            resources_a = self._resources(stream_a, capacity, capacity)
            resources_b = self._resources(stream_b, capacity, capacity)
            admission_a, _ = self._admission(plan, capacity, capacity)
            admission_b, _ = self._admission(plan, capacity, capacity)
            prepared_a = self._own(
                plan.prepare(
                    stream=stream_a,
                    device_resource=resources_a[0],
                    pinned_resource=resources_a[1],
                    admission=admission_a,
                )
            )
            prepared_b = self._own(
                plan.prepare(
                    stream=stream_b,
                    device_resource=resources_b[0],
                    pinned_resource=resources_b[1],
                    admission=admission_b,
                )
            )
            execution_a = self._own(
                prepared_a.enqueue(self._requests(windows, outputs_a))
            )
            execution_b = self._own(
                prepared_b.enqueue(self._requests(windows, outputs_b))
            )
            execution_a.close()
            self.assertFalse(execution_a._handle)
            self.assertEqual(admission_a.info().live_leases, 0)
            results_b, _ = execution_b.wait()
            self.assertEqual(
                [result.status for result in results_b],
                [nvtiff.DeviceReadStatus.COMPLETED] * len(windows),
            )
            self._assert_pixels(dataset, windows, outputs_a)
            self._assert_pixels(dataset, windows, outputs_b)

    def test_exact_resource_caps_and_one_byte_below_rejections(self):
        windows = _mixed_windows()
        stream = self._stream()
        baseline_outputs = self._outputs(stream, windows)
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(
                nvtiff.plan_device_reads(
                    dataset,
                    self._specifications(windows, baseline_outputs),
                    backend="nvtiff",
                )
            )
            generous = 256 * 1024 * 1024
            baseline_resources = self._resources(stream, generous, generous)
            baseline_admission, _ = self._admission(plan, generous, generous)
            baseline_prepared = self._own(
                plan.prepare(
                    stream=stream,
                    device_resource=baseline_resources[0],
                    pinned_resource=baseline_resources[1],
                    admission=baseline_admission,
                )
            )
            baseline_execution = self._own(
                baseline_prepared.enqueue(self._requests(windows, baseline_outputs))
            )
            baseline_execution.wait()
            baseline_execution.close()
            baseline_prepared.close()
            device_peak = baseline_resources[0].info().peak_bytes
            pinned_peak = baseline_resources[1].info().peak_bytes
            self.assertGreater(device_peak, 1)
            self.assertGreater(pinned_peak, 1)
            self.assertEqual(baseline_resources[0].info().current_bytes, 0)
            self.assertEqual(baseline_resources[1].info().current_bytes, 0)

            exact_outputs = self._outputs(stream, windows)
            exact_resources = self._resources(stream, device_peak, pinned_peak)
            exact_admission, _ = self._admission(plan, device_peak, pinned_peak)
            exact_prepared = self._own(
                plan.prepare(
                    stream=stream,
                    device_resource=exact_resources[0],
                    pinned_resource=exact_resources[1],
                    admission=exact_admission,
                )
            )
            exact_execution = self._own(
                exact_prepared.enqueue(self._requests(windows, exact_outputs))
            )
            exact_execution.wait()
            exact_execution.close()
            exact_prepared.close()
            self._assert_pixels(dataset, windows, exact_outputs)
            self.assertEqual(exact_resources[0].info().capacity_failures, 0)
            self.assertEqual(exact_resources[1].info().capacity_failures, 0)
            self.assertLessEqual(exact_resources[0].info().peak_bytes, device_peak)
            self.assertLessEqual(exact_resources[1].info().peak_bytes, pinned_peak)

            for limited_residency in ("cuda-device", "pinned-host"):
                rejected_outputs = self._outputs(stream, windows)
                before = [output.copy() for output in rejected_outputs]
                device_capacity = (
                    device_peak - 1
                    if limited_residency == "cuda-device"
                    else device_peak
                )
                pinned_capacity = (
                    pinned_peak - 1
                    if limited_residency == "pinned-host"
                    else pinned_peak
                )
                resources = self._resources(stream, device_capacity, pinned_capacity)
                admission, _ = self._admission(plan, device_capacity, pinned_capacity)
                try:
                    prepared = plan.prepare(
                        stream=stream,
                        device_resource=resources[0],
                        pinned_resource=resources[1],
                        admission=admission,
                    )
                except cugeo.raster.CugeoRasterError:
                    for output, original in zip(rejected_outputs, before):
                        np.testing.assert_array_equal(output.copy(), original)
                else:
                    self._own(prepared)
                    with self.assertRaises(nvtiff.DeviceReadSubmissionError) as caught:
                        prepared.enqueue(self._requests(windows, rejected_outputs))
                    self.assertEqual(
                        [result.status for result in caught.exception.results],
                        [nvtiff.DeviceReadStatus.CAPACITY_EXHAUSTED] * len(windows),
                    )
                    for result in caught.exception.results:
                        self.assertIsNotNone(result.raw_backend_status)
                    # nvTIFF has already entered its backend submission path;
                    # the entire destination set is deliberately left
                    # uninspected and treated as unusable.
                limited = resources[0 if limited_residency == "cuda-device" else 1]
                self.assertGreater(limited.info().capacity_failures, 0)

    def _foreign_pinned_resource(self):
        """Return a pinned resource bound to a second context on device 0.

        The caller's context is current again on return; cleanup closes the
        resource in its own context, then destroys its stream and context.
        """
        foreign_context = ct.c_void_p()
        self.assertEqual(self.driver.cuCtxCreate_v2(ct.byref(foreign_context), 0, 0), 0)
        foreign_stream = ct.c_void_p()
        self.assertEqual(self.driver.cuStreamCreate(ct.byref(foreign_stream), 1), 0)

        def destroy():
            self.assertEqual(self.driver.cuCtxSetCurrent(foreign_context), 0)
            try:
                resource.close()
                self.assertEqual(self.driver.cuStreamDestroy_v2(foreign_stream), 0)
            finally:
                self.assertEqual(self.driver.cuCtxDestroy_v2(foreign_context), 0)
                self.assertEqual(
                    self.driver.cuCtxSetCurrent(ct.c_void_p(self.context)), 0
                )

        try:
            resource = cugeo.raster.cuda.MemoryResource.cuda_async_pool(
                cuda_context=foreign_context.value,
                device_ordinal=0,
                capacity_bytes=1 << 20,
                record_capacity=16,
                residency="pinned-host",
            )
        finally:
            self.assertEqual(self.driver.cuCtxSetCurrent(ct.c_void_p(self.context)), 0)
        self.addCleanup(destroy)
        return resource

    def test_one_pool_mixes_scalar_prepared_batch_rebind_and_shutdown(self):
        # On-demand: one finite owner spans public APIs; pixels use frozen GDAL oracles.
        from python_tests.test_nvtiff_c1_gpu import DATA, ORACLE, _C1DeviceArray, _digest
        from cugeo.raster.lowlevel import RasterSource
        original = self.context
        context = ct.c_void_p()
        self.assertEqual(self.driver.cuCtxCreate_v2(ct.byref(context), 0, 0), 0)
        self.context = context.value

        def restore():
            self.assertEqual(self.driver.cuCtxDestroy_v2(context), 0)
            self.assertEqual(self.driver.cuCtxSetCurrent(ct.c_void_p(original)), 0)
            self.context = original

        self.addCleanup(restore)
        stream = self._stream()
        device, pinned = self._resources(stream, 256 << 20, 256 << 20)
        nvtiff.configure_default_pool(device_resource=device, pinned_resource=pinned, slots=1)
        shutdown = False
        self.addCleanup(lambda: None if shutdown else nvtiff.shutdown_default_pool())
        windows = ((0, 0, 1001, 1001),)
        outputs = self._outputs(stream, windows)
        blocked_outputs = self._outputs(stream, windows)
        # No foreign producer: the sole pool member and every writer use this caller stream.
        for output in outputs + blocked_outputs:
            output.__cuda_array_interface__.pop("stream")
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(nvtiff.plan_device_reads(dataset, self._specifications(windows, outputs), backend="nvtiff"))
            admission, _ = self._admission(plan, 256 << 20, 256 << 20, operations=2)
            prepared_batch = self._own(plan.prepare(stream=stream, device_resource=device, pinned_resource=pinned, admission=admission))
            prepared_pool = self._own(plan.prepare_pool(
                members=(nvtiff.DeviceReadPoolMember(stream, device, pinned),),
                admission=admission, selection_policy=nvtiff.DeviceReadPoolPolicy.EXPLICIT_ROUND_ROBIN,
                retained_capacity_limit_bytes=512 << 20,
            ))
            source = self._own(RasterSource(FIXTURE))
            prepared = self._own(source.prepare_nvtiff(stream=stream.ptr))
            pending = self._own(prepared.decode_into(outputs[0], window=cugeo.raster.windows.Window(*windows[0])))
            with self.assertRaises(nvtiff.DeviceReadSubmissionError) as busy:
                prepared_batch.enqueue(self._requests(windows, blocked_outputs))
            self.assertEqual(busy.exception.results[0].status, nvtiff.DeviceReadStatus.WOULD_BLOCK)
            with self.assertRaises(nvtiff.DeviceReadSubmissionError) as busy:
                prepared_pool.enqueue(self._requests(windows, blocked_outputs))
            self.assertEqual(busy.exception.results[0].status, nvtiff.DeviceReadStatus.WOULD_BLOCK)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as busy:
                dataset.read(out=blocked_outputs[0], stream=stream, return_receipt=True)
            self.assertEqual(busy.exception.code, ErrorCode.WOULD_BLOCK)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as busy:
                nvtiff.trim_default_pool()
            self.assertEqual(busy.exception.code, ErrorCode.INVALID_ARGUMENT)
            child = os.fork()
            if child == 0:
                try:
                    error, complete = nvtiff._core._error(), ct.c_int()
                    library = _nvtiff_abi._library()
                    status = library.cugeo_raster_nvtiff_pool_trim_v1(ct.byref(error))
                    decode_status = library.cugeo_raster_nvtiff_decode_query(pending._decode, ct.byref(complete), ct.byref(error))
                    os._exit(0 if status == decode_status == ErrorCode.INVALID_ARGUMENT else 1)
                except BaseException:
                    os._exit(2)
            self.assertEqual(os.waitpid(child, 0)[1], 0)
            prepared.close()
            self.assertIs(pending.wait(), outputs[0])
            self.assertTrue(np.all(blocked_outputs[0].copy() == 0xA5A5))
            self._assert_pixels(dataset, windows, outputs)
            pending.close()
            # A reusable decoder must rebind C3 -> tiled C1 -> C3, including padding.
            fixture = ORACLE["fixtures"]["deflate_tile256_p2.tif"]["windows"]["tile_crossing_roi"]
            x, y, width, height = fixture["window"]
            c1out = self._own(_C1DeviceArray(self.cuda, stream, width, height, width * 2 + 18))
            with cugeo.raster.open(DATA / "deflate_tile256_p2.tif") as c1:
                result = c1.read(indexes=1, window=cugeo.raster.windows.Window(x, y, width, height), out=c1out, stream=stream)
                self.assertIs(result, c1out)
                self.assertEqual(_digest(c1out.pixels()), fixture["sha256"])
            import tempfile
            with tempfile.TemporaryDirectory() as directory:
                missing = pathlib.Path(directory) / "input.tif"
                missing.write_bytes(FIXTURE.read_bytes())
                vanished_source = self._own(RasterSource(missing))
                vanished = self._own(vanished_source.prepare_nvtiff(stream=stream.ptr))
                missing.unlink()
                self.assertEqual(self.cuda.cudaMemsetAsync(outputs[0].pointer, 0xA5, outputs[0].extent_bytes, stream.ptr), 0)
                retained = self._own(vanished.decode_into(outputs[0], window=cugeo.raster.windows.Window(*windows[0])))
                self.assertIs(retained.wait(), outputs[0])
                self.assertEqual(hashlib.sha256(outputs[0].copy().tobytes()).hexdigest(), FROZEN_ORACLE_SHA256[windows[0]])
                retained.close()
                vanished.close()
            nvtiff.trim_default_pool()
            chain = _CallerChain(self, stream, outputs[0])
            chain.produce()
            execution = self._own(prepared_pool.enqueue(self._requests(windows, outputs)))
            consumed = chain.consume()
            packed = np.frombuffer(consumed, dtype=np.uint8).reshape(1001, outputs[0].pitch)[:, :1001 * 6].copy()
            self.assertEqual(hashlib.sha256(packed.tobytes()).hexdigest(), FROZEN_ORACLE_SHA256[windows[0]])
            prepared_batch.close()
            plan.close()
            source.close()
            nvtiff.shutdown_default_pool()
            shutdown = True
            execution.wait()
            self.assertEqual(prepared_pool.info().available_decoders, 0)
            prepared_pool.close()
            self._assert_pixels(dataset, windows, outputs)
            execution.close()
            with self.assertRaises(cugeo.raster.CugeoRasterError) as stopped:
                dataset.read(out=outputs[0], stream=stream, return_receipt=True)
            self.assertEqual(stopped.exception.code, ErrorCode.INVALID_ARGUMENT)
            self.assertEqual(device.info().current_bytes, 0)
            self.assertEqual(pinned.info().current_bytes, 0)

    def test_multi_member_default_shares_public_entry_points(self):
        # On-demand GPU: finite capacity spans public facades, with frozen GDAL pixels.
        from cugeo.raster.lowlevel import RasterSource
        self._isolated_context()
        streams = (self._stream(), self._stream())
        windows = (next(iter(FROZEN_ORACLE_SHA256)),)
        outputs = tuple(self._outputs(stream, windows) for stream in streams)
        blocked = self._outputs(streams[0], windows)
        for output in outputs[0] + outputs[1] + blocked:
            output.__cuda_array_interface__.pop("stream")
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(nvtiff.plan_device_reads(dataset, self._specifications(windows, outputs[0]), backend="nvtiff"))
            capacity = 256 << 20
            pairs = tuple(self._resources(stream, capacity, capacity) for stream in streams)
            admission, _ = self._admission(plan, capacity, capacity, operations=3)
            pool = self._own(plan.prepare_pool(
                members=tuple(nvtiff.DeviceReadPoolMember(stream, *pair) for stream, pair in zip(streams, pairs)),
                admission=admission, selection_policy=nvtiff.DeviceReadPoolPolicy.EXPLICIT_ROUND_ROBIN,
                retained_capacity_limit_bytes=4 * capacity,
            ))
            pool.configure_default()
            batch = self._own(plan.prepare(stream=streams[1], device_resource=pairs[1][0], pinned_resource=pairs[1][1], admission=admission))
            source = self._own(RasterSource(FIXTURE))
            scalar = self._own(source.prepare_nvtiff(stream=streams[0].ptr))
            first = self._own(scalar.decode_into(outputs[0][0], window=cugeo.raster.windows.Window(*windows[0])))
            second = self._own(batch.enqueue(self._requests(windows, outputs[1])))
            self.assertEqual(pool.info().live_executions, 2)
            self.assertEqual(admission.info().live_leases, 2)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as busy:
                dataset.read(out=blocked[0], stream=streams[0], return_receipt=True)
            self.assertEqual(busy.exception.code, ErrorCode.WOULD_BLOCK)
            with self.assertRaises(nvtiff.DeviceReadSubmissionError) as busy:
                pool.enqueue(self._requests(windows, blocked))
            self.assertEqual(busy.exception.results[0].status, nvtiff.DeviceReadStatus.WOULD_BLOCK)
            self.assertTrue(np.all(blocked[0].copy() == 0xA5A5))
            scalar.close()
            source.close()
            self.assertIs(first.wait(), outputs[0][0])
            chain = _CallerChain(self, streams[0], blocked[0])
            chain.produce()
            reused = self._own(pool.enqueue(self._requests(windows, blocked)))
            raw = chain.consume()
            packed = np.frombuffer(raw, dtype=np.uint8).reshape(1001, blocked[0].pitch)[:, :6006].copy()
            self.assertEqual(hashlib.sha256(packed.tobytes()).hexdigest(), FROZEN_ORACLE_SHA256[windows[0]])
            batch.close()
            pool.close()
            nvtiff.shutdown_default_pool()
            with self.assertRaises(cugeo.raster.CugeoRasterError) as closed:
                plan.prepare(stream=streams[1], device_resource=pairs[1][0], pinned_resource=pairs[1][1], admission=admission)
            self.assertEqual(closed.exception.code, ErrorCode.INVALID_ARGUMENT)
            second.wait()
            reused.wait()
            first.close()
            second.close()
            reused.close()
            for output in outputs + (blocked,):
                self._assert_pixels(dataset, windows, output)
            self.assertEqual(admission.info().live_leases, 0)
            self.assertEqual(sum(resource.info().current_bytes for pair in pairs for resource in pair), 0)

    def test_resource_binding_order_admission_conflict_and_close(self):
        # On-demand GPU: same one-slot policy in either construction order.
        self._isolated_context()
        for pool_first in (False, True):
            with self.subTest(pool_first=pool_first), cugeo.raster.open(FIXTURE) as dataset:
                stream = self._stream()
                windows = (next(iter(FROZEN_ORACLE_SHA256)),)
                outputs = self._outputs(stream, windows)
                outputs[0].__cuda_array_interface__.pop("stream")
                plan = self._own(nvtiff.plan_device_reads(dataset, self._specifications(windows, outputs), backend="nvtiff"))
                capacity = 256 << 20
                device, pinned = self._resources(stream, capacity, capacity)
                a, _ = self._admission(plan, capacity, capacity)
                b, _ = self._admission(plan, capacity, capacity)

                def prepare(admission):
                    return self._own(plan.prepare(stream=stream, device_resource=device, pinned_resource=pinned, admission=admission))

                def prepare_pool():
                    return self._own(plan.prepare_pool(
                        members=(nvtiff.DeviceReadPoolMember(stream, device, pinned),),
                        admission=a, selection_policy=nvtiff.DeviceReadPoolPolicy.EXPLICIT_ROUND_ROBIN,
                        retained_capacity_limit_bytes=2 * capacity,
                    ))

                if pool_first:
                    pool = prepare_pool()
                    warm = self._own(pool.enqueue(self._requests(windows, outputs)))
                    warm.wait()
                    warm.close()
                    prepared = prepare(a)
                else:
                    prepared = prepare(a)
                    warm = self._own(prepared.enqueue(self._requests(windows, outputs)))
                    warm.wait()
                    warm.close()
                    pool = prepare_pool()
                    pool.configure_default()
                with self.assertRaises(cugeo.raster.CugeoRasterError) as conflict:
                    prepare(b)
                self.assertEqual(conflict.exception.code, ErrorCode.INVALID_ARGUMENT)
                pending = self._own(prepared.enqueue(self._requests(windows, outputs)))
                prepared.close()
                pool.close()
                with self.assertRaises(cugeo.raster.CugeoRasterError):
                    pool.configure_default()
                with self.assertRaises(cugeo.raster.CugeoRasterError) as conflict:
                    prepare(b)
                self.assertEqual(conflict.exception.code, ErrorCode.INVALID_ARGUMENT)
                pending.wait()
                self._assert_pixels(dataset, windows, outputs)
                rebound = prepare(b)
                self._own(rebound.enqueue(self._requests(windows, outputs))).wait()
                self._assert_pixels(dataset, windows, outputs)
                rebound.close()

    def test_attach_admission_while_unadmitted_scalar_pending_is_retryable(self):
        from cugeo.raster.lowlevel import RasterSource
        from cugeo.raster import _layout_cuda
        from cugeo.raster._ffi.structures import _Window
        self._isolated_context()
        stream = self._stream()
        windows = (next(iter(FROZEN_ORACLE_SHA256)),)
        outputs = self._outputs(stream, windows)
        device, pinned = self._resources(stream, 256 << 20, 256 << 20)
        nvtiff.configure_default_pool(device_resource=device, pinned_resource=pinned, slots=1)
        source = self._own(RasterSource(FIXTURE))
        scalar = self._own(source.prepare_nvtiff(stream=stream.ptr))
        pending = self._own(scalar.decode_into(outputs[0], window=cugeo.raster.windows.Window(*windows[0])))
        # Drive C directly: Python preflight would otherwise mask Rust ordering.
        descriptor = _layout_cuda._raster(outputs[0], "output", writable=True).descriptor
        invalid_window = _Window(ct.sizeof(_Window), 0, 1001, 0, 1001, 1001)
        decode, error = ct.c_void_p(), nvtiff._core._error()
        library = _nvtiff_abi._library()
        status = library.cugeo_raster_decode_nvtiff_prepared_window(
            scalar._prepared, ct.byref(invalid_window), ct.byref(descriptor), stream.ptr, ct.byref(decode), ct.byref(error))
        self.assertEqual(status, ErrorCode.INVALID_ARGUMENT)
        self.assertFalse(decode.value)
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(nvtiff.plan_device_reads(dataset, self._specifications(windows, outputs), backend="nvtiff"))
            admission, _ = self._admission(plan, 256 << 20, 256 << 20)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as busy:
                plan.prepare(stream=stream, device_resource=device, pinned_resource=pinned, admission=admission)
            self.assertEqual(busy.exception.code, ErrorCode.WOULD_BLOCK)
            pending.wait()
            prepared = self._own(plan.prepare(stream=stream, device_resource=device, pinned_resource=pinned, admission=admission))
            self._own(prepared.enqueue(self._requests(windows, outputs))).wait()
            self._assert_pixels(dataset, windows, outputs)

    def test_default_large_working_set_matches_gdal(self):
        # On-demand GPU representative: SDK staging exceeds a small fixed pool.
        import tempfile
        from osgeo import gdal
        from cugeo.raster.lowlevel import RasterSource
        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        gdal.UseExceptions()
        self._isolated_context()
        stream = self._stream()
        width = height = 6000
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "large.tif"
            writer = gdal.GetDriverByName("GTiff").Create(str(path), width, height, 3, gdal.GDT_UInt16, options=["COMPRESS=NONE", "INTERLEAVE=PIXEL", "PHOTOMETRIC=RGB"])
            for band in range(1, 4):
                for y in range(0, height, 100):
                    values = (np.arange(width, dtype=np.uint32)[None, :] * 17 + np.arange(y, y + 100, dtype=np.uint32)[:, None] * 31 + band * 7919).astype(np.uint16)
                    writer.GetRasterBand(band).WriteArray(values, 0, y)
            writer = None
            oracle = gdal.Open(str(path))
            output = self._own(_DeviceArray(self.cuda, stream, (0, 0, width, height), width * 6 + 18))
            source = self._own(RasterSource(path))
            prepared = self._own(source.prepare_nvtiff(stream=stream.ptr))
            for repeated in (False, True):
                execution = self._own(prepared.decode_into(output)) if repeated else self._own(source.read_device_into_nvtiff(output, stream=stream.ptr))
                self.assertIs(execution.wait(), output)
                actual = output.copy()
                for band in range(3):
                    np.testing.assert_array_equal(actual[:, :, band], oracle.GetRasterBand(band + 1).ReadAsArray())
                execution.close()
            nvtiff.trim_default_pool()

    def test_scalar_allocator_refusal_is_typed_buffer(self):
        from cugeo.raster.lowlevel import RasterSource
        self._isolated_context()
        stream = self._stream()
        device, pinned = self._resources(stream, 4096, 4096)
        nvtiff.configure_default_pool(device_resource=device, pinned_resource=pinned, slots=1)
        output = self._outputs(stream, ((0, 0, 1001, 1001),))[0]
        source = self._own(RasterSource(FIXTURE))
        prepared = self._own(source.prepare_nvtiff(stream=stream.ptr))
        for reuse in (False, True):
            before = device.info().capacity_failures + pinned.info().capacity_failures
            with self.assertRaises(cugeo.raster.CugeoRasterError) as failure:
                if reuse:
                    prepared.decode_into(output)
                else:
                    source.read_device_into_nvtiff(output, stream=stream.ptr)
            self.assertEqual(failure.exception.code, ErrorCode.RESOURCE_LIMIT)
            self.assertGreater(device.info().capacity_failures + pinned.info().capacity_failures, before)
        nvtiff.shutdown_default_pool()
        self.assertEqual(device.info().current_bytes + pinned.info().current_bytes, 0)

    def test_shared_resources_serve_two_prepared_streams(self):
        self._isolated_context()
        windows = (next(iter(FROZEN_ORACLE_SHA256)),)
        streams = (self._stream(), self._stream())
        outputs = tuple(self._outputs(stream, windows) for stream in streams)
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(nvtiff.plan_device_reads(
                dataset, self._specifications(windows, outputs[0]), backend="nvtiff"
            ))
            capacity = 256 * 1024 * 1024
            device, pinned = self._resources(streams[0], capacity, capacity)
            nvtiff.configure_default_pool(device_resource=device, pinned_resource=pinned, slots=2)
            admission, _ = self._admission(plan, capacity, capacity, operations=2)
            prepared = []
            for stream in streams:
                prepared.append(self._own(plan.prepare(
                    stream=stream, device_resource=device, pinned_resource=pinned,
                    admission=admission,
                )))
            executions = [self._own(owner.enqueue(self._requests(windows, out)))
                          for owner, out in zip(prepared, outputs)]
            for execution, out in zip(executions, outputs):
                results, _ = execution.wait()
                self.assertTrue(all(result.status == nvtiff.DeviceReadStatus.COMPLETED for result in results))
                self._assert_pixels(dataset, windows, out)

    def test_decoder_pool_rejects_shared_resource_owners_before_preparation(self):
        windows = ((0, 0, 64, 64),)
        a, b = self._stream(), self._stream()
        outputs = self._outputs(a, windows)
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(nvtiff.plan_device_reads(
                dataset, self._specifications(windows, outputs), backend="nvtiff"
            ))
            capacity = 1 << 20
            device, pinned = self._resources(a, capacity, capacity)
            admission, _ = self._admission(plan, capacity, capacity, operations=2)
            with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                plan.prepare_pool(
                    members=(
                        nvtiff.DeviceReadPoolMember(a, device, pinned),
                        nvtiff.DeviceReadPoolMember(b, device, pinned),
                    ),
                    admission=admission,
                    selection_policy=nvtiff.DeviceReadPoolPolicy.EXPLICIT_ROUND_ROBIN,
                    retained_capacity_limit_bytes=4 * capacity,
                )
            self.assertEqual(caught.exception.code, ErrorCode.INVALID_ARGUMENT)
            self.assertEqual(device.info().current_bytes, 0)
            self.assertEqual(pinned.info().current_bytes, 0)
            self.assertEqual(admission.info().current_bytes, 0)

    def test_resources_from_another_context_are_invalid_arguments_for_both_prepares(self):
        windows = ((0, 0, 64, 64),)
        stream = self._stream()
        outputs = self._outputs(stream, windows)
        with cugeo.raster.open(FIXTURE) as dataset:
            plan = self._own(
                nvtiff.plan_device_reads(
                    dataset, self._specifications(windows, outputs), backend="nvtiff"
                )
            )
            capacity = 1 << 20
            device_resource = self._resource(stream, capacity, "cuda-device")
            foreign = self._foreign_pinned_resource()
            admission, _ = self._admission(plan, capacity, capacity)
            with self.subTest("prepare"):
                with self.assertRaisesRegex(
                    cugeo.raster.CugeoRasterError, "another CUDA context"
                ) as caught:
                    plan.prepare(
                        stream=stream,
                        device_resource=device_resource,
                        pinned_resource=foreign,
                        admission=admission,
                    )
                self.assertEqual(caught.exception.code, ErrorCode.INVALID_ARGUMENT)
            with self.subTest("prepare_pool"):
                with self.assertRaisesRegex(
                    cugeo.raster.CugeoRasterError, "another CUDA context"
                ) as caught:
                    plan.prepare_pool(
                        members=(
                            nvtiff.DeviceReadPoolMember(stream, device_resource, foreign),
                        ),
                        admission=admission,
                        selection_policy=nvtiff.DeviceReadPoolPolicy.EXPLICIT_ROUND_ROBIN,
                        retained_capacity_limit_bytes=1 << 30,
                    )
                self.assertEqual(caught.exception.code, ErrorCode.INVALID_ARGUMENT)


if __name__ == "__main__":
    unittest.main()
