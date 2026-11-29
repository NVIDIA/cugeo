# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct
from contextlib import ExitStack, closing
import os
import unittest

import numpy as np

import cugeo.raster


CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2
CUDA_STREAM_NON_BLOCKING = 1


class Runtime:
    def __init__(self) -> None:
        root = os.environ.get("CUDA_HOME", "/usr/local/cuda")
        self.runtime = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDART", os.path.join(root, "lib64", "libcudart.so")))
        self.driver = ct.CDLL("libcuda.so.1")
        self.runtime.cudaSetDevice.argtypes = [ct.c_int]
        self.runtime.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
        self.runtime.cudaFree.argtypes = [ct.c_void_p]
        self.runtime.cudaHostAlloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_uint]
        self.runtime.cudaFreeHost.argtypes = [ct.c_void_p]
        self.runtime.cudaMemcpy.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_int,
        ]
        self.runtime.cudaStreamCreateWithFlags.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.c_uint,
        ]
        self.runtime.cudaStreamDestroy.argtypes = [ct.c_void_p]
        self.runtime.cudaStreamSynchronize.argtypes = [ct.c_void_p]
        self.runtime.cudaMemcpyAsync.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t,
                                                ct.c_int, ct.c_void_p]
        self.driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
        self.driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
        self.driver.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        self.driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
        self._check(self.runtime.cudaSetDevice(0), "cudaSetDevice")
        context = ct.c_void_p()
        self._check(self.driver.cuCtxGetCurrent(ct.byref(context)), "cuCtxGetCurrent")
        self.context = int(context.value or 0)
        if not self.context:
            raise RuntimeError("CUDA context is null")

    @staticmethod
    def _check(code: int, operation: str) -> None:
        if code != 0:
            raise RuntimeError(f"{operation} failed with CUDA code {code}")

    def stream(self) -> ct.c_void_p:
        stream = ct.c_void_p()
        self._check(
            self.runtime.cudaStreamCreateWithFlags(
                ct.byref(stream), CUDA_STREAM_NON_BLOCKING
            ),
            "cudaStreamCreateWithFlags",
        )
        return stream


class DeviceArray:
    def __init__(
        self,
        runtime: Runtime,
        shape: tuple[int, ...],
        strides: tuple[int, ...],
        extent: int,
        *,
        producer_stream: int | None = None,
        host_flags: int | None = None,
    ) -> None:
        self.runtime = runtime
        self.pointer = ct.c_void_p()
        self.host_flags = host_flags
        if host_flags is None:
            runtime._check(
                runtime.runtime.cudaMalloc(ct.byref(self.pointer), extent), "cudaMalloc"
            )
        else:
            runtime._check(runtime.runtime.cudaHostAlloc(ct.byref(self.pointer), extent,
                                                       host_flags), "cudaHostAlloc")
        self.extent = extent
        self.interface = {
            "version": 3,
            "shape": shape,
            "typestr": "|u1",
            "data": (int(self.pointer.value or 0), False),
            "strides": strides,
            "stream": producer_stream,
        }

    @property
    def __cuda_array_interface__(self) -> dict[str, object]:
        return self.interface

    def upload(self, data: bytes, stream: ct.c_void_p | None = None) -> None:
        if self.host_flags is not None:
            ct.memmove(self.pointer, data, len(data))
            return
        source = (ct.c_ubyte * len(data)).from_buffer_copy(data)
        if stream is not None:
            self.runtime._check(self.runtime.runtime.cudaMemcpyAsync(
                self.pointer, source, len(data), CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "cudaMemcpyAsync H2D")
            self.runtime._check(self.runtime.runtime.cudaStreamSynchronize(stream),
                                "cudaStreamSynchronize")
            return
        self.runtime._check(
            self.runtime.runtime.cudaMemcpy(
                self.pointer, source, len(data), CUDA_MEMCPY_HOST_TO_DEVICE
            ),
            "cudaMemcpy H2D",
        )

    def download(self, stream: ct.c_void_p | None = None) -> bytes:
        if self.host_flags is not None:
            return ct.string_at(self.pointer, self.extent)
        output = (ct.c_ubyte * self.extent)()
        if stream is not None:
            self.runtime._check(self.runtime.runtime.cudaMemcpyAsync(
                output, self.pointer, self.extent, CUDA_MEMCPY_DEVICE_TO_HOST, stream),
                "cudaMemcpyAsync D2H")
            self.runtime._check(self.runtime.runtime.cudaStreamSynchronize(stream),
                                "cudaStreamSynchronize")
            return bytes(output)
        self.runtime._check(
            self.runtime.runtime.cudaMemcpy(
                output, self.pointer, self.extent, CUDA_MEMCPY_DEVICE_TO_HOST
            ),
            "cudaMemcpy D2H",
        )
        return bytes(output)

    def close(self) -> None:
        if self.pointer:
            release = (self.runtime.runtime.cudaFree if self.host_flags is None
                       else self.runtime.runtime.cudaFreeHost)
            self.runtime._check(release(self.pointer), release.__name__)
            self.pointer = ct.c_void_p()

    def __del__(self) -> None:
        self.close()


@unittest.skipUnless(
    os.environ.get("CUGEO_RASTER_RUN_CUDA_LAYOUT_PYTHON") == "1",
    "requires a CUDA device and CUDA-enabled native library",
)
class CudaLayoutPythonRuntimeTests(unittest.TestCase):
    def test_selected_maps_preserve_bits_and_reuse_one_upload(self):
        import math
        import tempfile
        from pathlib import Path

        import cupy as cp
        from osgeo import gdal
        from cugeo.raster.cuda import CudaLayoutCopy

        self.assertEqual(gdal.VersionInfo("RELEASE_NAME"), "3.8.4")
        with tempfile.TemporaryDirectory() as temporary:
            for name, gdal_type in (
                ("uint8", gdal.GDT_Byte), ("uint16", gdal.GDT_UInt16),
                ("float32", gdal.GDT_Float32),
            ):
                dtype = np.dtype(name)
                path = str(Path(temporary) / f"{name}.tif")
                raster = gdal.GetDriverByName("GTiff").Create(path, 7, 5, 3, gdal_type)
                if name == "float32":
                    bits = np.arange(105, dtype=np.uint32) + 0x3F800000
                    bits[:4] = [0, 0x80000000, 0x7FC00031, 0x7FC01234]
                    original = bits.view(np.float32).reshape(3, 5, 7)
                else:
                    original = (np.arange(105).reshape(3, 5, 7) * 7).astype(dtype)
                self.assertEqual(raster.WriteArray(original), 0)
                raster = None
                raster = gdal.Open(path)
                pixels = raster.ReadAsArray()
                unsigned = np.dtype(f"u{dtype.itemsize}")
                np.testing.assert_array_equal(pixels.view(unsigned), original.view(unsigned))
                indexes = (3, 1, 3, 2, 1)
                expected = pixels[np.array(indexes) - 1].view(unsigned)

                with self.subTest(dtype=name), cp.cuda.Stream(non_blocking=True) as first:
                    source = cp.asarray(np.ascontiguousarray(pixels.transpose(1, 2, 0))).transpose(2, 0, 1)
                    with CudaLayoutCopy(pixels.shape, dtype, indexes=indexes) as plan:
                        backing = cp.full((len(indexes), 5, 11), 9, dtype=dtype)
                        out = backing[:, :, :7]
                        with plan.enqueue(source, out=out, stream=first) as pending:
                            receipt = pending.wait().receipt
                        self.assertEqual(receipt.output_bytes, expected.nbytes)
                        self.assertEqual(receipt.allocation_count, 1)
                        self.assertEqual(receipt.allocated_bytes, 4 * len(indexes))
                        self.assertEqual(receipt.memory_resource, "cuda-runtime")
                        self.assertEqual(receipt.host_to_device_transfer_bytes, 4 * len(indexes))
                        self.assertEqual(receipt.device_to_device_copy_bytes, math.prod(out.shape) * dtype.itemsize)
                        np.testing.assert_array_equal(out.get().view(unsigned), expected)
                        np.testing.assert_array_equal(backing[:, :, 7:].get(), 9)
                        out[0, 0, 0] = 255
                        self.assertEqual(out[2, 0, 0].get().view(unsigned), expected[2, 0, 0])
                        first.synchronize()
                        with cp.cuda.Stream(non_blocking=True) as second:
                            again = cp.empty((5, 7, len(indexes)), dtype=dtype).transpose(2, 0, 1)
                            with plan.enqueue(source, out=again, stream=second) as pending:
                                reused = pending.wait().receipt
                            self.assertEqual(reused.allocation_count, 0)
                            self.assertEqual(reused.memory_resource, "none")
                            self.assertEqual(reused.host_to_device_transfer_bytes, 0)
                            np.testing.assert_array_equal(again.get().view(unsigned), expected)
                            self.assertEqual(out[0, 0, 0].get(), 255)

    def test_legacy_default_owned_allocation_can_feed_another_copy(self):
        runtime = Runtime()
        expected = bytes(range(24))
        with ExitStack() as owners:
            source = owners.enter_context(closing(DeviceArray(
                runtime, (1, 4, 6), (24, 6, 1), 24)))
            output = owners.enter_context(closing(DeviceArray(
                runtime, (1, 4, 6), (24, 6, 1), 24)))
            source.upload(expected)
            first = owners.enter_context(cugeo.raster.cuda.CudaLayoutCopy(
                (1, 4, 6), np.uint8, context=runtime.context))
            second = owners.enter_context(cugeo.raster.cuda.CudaLayoutCopy(
                (1, 4, 6), np.uint8, context=runtime.context))
            intermediate = owners.enter_context(first.allocate_bip(
                row_pitch_alignment_bytes=1, capacity_bytes=24))
            owners.enter_context(first.enqueue(source, out=intermediate, stream=0))
            self.assertEqual(intermediate.__cuda_array_interface__["stream"], 1)
            execution = owners.enter_context(second.enqueue(
                intermediate, out=output, stream=0))
            execution.wait()
            self.assertEqual(output.download(), expected)

    def test_execution_defaults_without_cupy_and_cross_thread_close(self):
        import sys
        import threading
        from unittest import mock
        from python_tests.test_stream_arguments import Protocol

        runtime = Runtime()
        expected = bytes(range(24))
        for token in (0, 1, 2):
            for argument in (token, ct.c_void_p(token), Protocol((0, token))):
                with self.subTest(stream=token, argument=type(argument)), ExitStack() as owners:
                    source = owners.enter_context(closing(DeviceArray(runtime, (1, 4, 6), (24, 6, 1), 24)))
                    output = owners.enter_context(closing(DeviceArray(runtime, (1, 4, 6), (24, 6, 1), 24)))
                    source.upload(expected, ct.c_void_p(token))
                    prepared = owners.enter_context(cugeo.raster.cuda.CudaLayoutCopy((1, 4, 6), np.uint8,
                                                                                    context=runtime.context))
                    with mock.patch.dict(sys.modules, {'cupy': None}):
                        execution = prepared.enqueue(source, out=output, stream=argument)
                    failures = []
                    def close():
                        try:
                            execution.close()
                        except BaseException as error:
                            failures.append(error)
                    thread = threading.Thread(target=close)
                    thread.start()
                    thread.join()
                    self.assertEqual(failures, [])
                    self.assertEqual(output.download(ct.c_void_p(token)), expected)

    def test_bil_and_spatial_steps_copy_samples_and_preserve_padding(self) -> None:
        """cuda-layout-copy.md: general strides select cuda-generic-strided."""
        runtime = Runtime()
        stream = runtime.stream()
        self.addCleanup(lambda: runtime._check(runtime.runtime.cudaStreamDestroy(stream),
                                               "cudaStreamDestroy"))
        shape = (3, 4, 10)
        canonical = (100 * np.arange(3)[:, None, None]
                     + 10 * np.arange(4)[None, :, None]
                     + np.arange(10)[None, None, :]).astype(np.uint8)
        bip = (1, 30, 3)
        for other in ((10, 30, 1), (400, 90, 4)):
            for source_strides, destination_strides in ((other, bip), (bip, other)):
                with self.subTest(source=source_strides, destination=destination_strides), ExitStack() as owners:
                    arrays, expected = [], []
                    for strides, poison in ((source_strides, 0xA5),
                                            (destination_strides, 0x5A)):
                        extent = sum((n - 1) * s for n, s in zip(shape, strides)) + 1
                        storage = np.full(extent, poison, dtype=np.uint8)
                        np.ndarray(shape, dtype=np.uint8, buffer=storage,
                                   strides=strides)[...] = canonical
                        expected.append(storage.tobytes())
                        array = owners.enter_context(closing(DeviceArray(runtime, shape, strides, extent)))
                        array.upload(expected[-1] if len(arrays) == 0 else bytes([poison]) * extent,
                                     stream)
                        arrays.append(array)
                    prepared = owners.enter_context(cugeo.raster.cuda.CudaLayoutCopy(
                        shape, np.uint8, context=runtime.context))
                    execution = owners.enter_context(prepared.enqueue(
                        arrays[0], out=arrays[1], stream=stream.value))
                    result = execution.wait()
                    self.assertEqual(arrays[1].download(stream), expected[1])
                    self.assertEqual(arrays[0].download(stream), expected[0])
                    self.assertIs(result.array, arrays[1])
                    receipt = result.receipt
                    self.assertEqual(receipt.path, "cuda-generic-strided")
                    self.assertEqual((receipt.copy_bytes, receipt.layout_conversion_bytes,
                                      receipt.device_to_device_copy_bytes), (120, 120, 120))
                    self.assertEqual((receipt.host_to_device_transfer_bytes,
                                      receipt.device_to_host_transfer_bytes,
                                      receipt.allocation_count), (0, 0, 0))

    def test_pinned_host_source_and_destination_refused_before_submission(self) -> None:
        runtime = Runtime()
        stream = runtime.stream()
        self.addCleanup(lambda: runtime._check(runtime.runtime.cudaStreamDestroy(stream),
                                               "cudaStreamDestroy"))
        with ExitStack() as owners:
            prepared = owners.enter_context(cugeo.raster.cuda.CudaLayoutCopy(
                (3, 4, 10), np.uint8, context=runtime.context))
            device = owners.enter_context(closing(DeviceArray(runtime, (3, 4, 10), (1, 30, 3), 120)))
            device.upload(bytes(range(120)), stream)
            for flags in (0, 2):
                pinned = owners.enter_context(closing(DeviceArray(
                    runtime, (3, 4, 10), (1, 30, 3), 120, host_flags=flags)))
                pinned.upload(bytes([0xA5]) * 120)
                for source, destination in ((pinned, device), (device, pinned)):
                    with self.subTest(flags=flags, source_is_host=source is pinned):
                        before = destination.download(stream)
                        execution = None
                        try:
                            with self.assertRaises(cugeo.raster.CugeoRasterError) as failure:
                                execution = prepared.enqueue(source, out=destination, stream=stream.value)
                            self.assertEqual(failure.exception.code, 3)
                        finally:
                            if execution is not None:
                                execution.close()
                        self.assertEqual(destination.download(stream), before)
            output = owners.enter_context(closing(DeviceArray(runtime, (3, 4, 10), (1, 30, 3), 120)))
            with prepared.enqueue(device, out=output, stream=stream.value) as execution:
                self.assertEqual(execution.wait().receipt.path, "cuda-direct-bip")
            self.assertEqual(output.download(stream), bytes(range(120)))

    def test_foreign_context_source_and_destination_keep_typed_refusal(self) -> None:
        runtime = Runtime()
        stream = runtime.stream()
        self.addCleanup(lambda: runtime._check(runtime.runtime.cudaStreamDestroy(stream),
                                               "cudaStreamDestroy"))
        foreign = ct.c_void_p()
        runtime._check(runtime.driver.cuCtxCreate_v2(ct.byref(foreign), 0, 0), "cuCtxCreate")
        foreign_array = None
        try:
            foreign_array = DeviceArray(runtime, (3, 4, 10), (1, 30, 3), 120)
            runtime._check(runtime.driver.cuCtxSetCurrent(runtime.context), "cuCtxSetCurrent")
            with closing(DeviceArray(runtime, (3, 4, 10), (1, 30, 3), 120)) as device, \
                    cugeo.raster.cuda.CudaLayoutCopy((3, 4, 10), np.uint8,
                                                   context=runtime.context) as prepared:
                device.upload(bytes(range(120)), stream)
                for source, destination in ((foreign_array, device), (device, foreign_array)):
                    with self.subTest(source_is_foreign=source is foreign_array):
                        with self.assertRaises(cugeo.raster.CugeoRasterError) as failure:
                            prepared.enqueue(source, out=destination, stream=stream.value)
                        self.assertEqual(failure.exception.code, 5)
                        self.assertEqual(device.download(stream), bytes(range(120)))
        finally:
            runtime._check(runtime.driver.cuCtxSetCurrent(foreign), "cuCtxSetCurrent")
            if foreign_array is not None:
                foreign_array.close()
            runtime._check(runtime.driver.cuCtxSetCurrent(runtime.context), "cuCtxSetCurrent")
            runtime._check(runtime.driver.cuCtxDestroy_v2(foreign), "cuCtxDestroy")

    def test_pool_and_adjacent_vmm_mappings_remain_device_memory(self) -> None:
        import cupy as cp
        from python_tests.cuda_vmm import VirtualMemory

        runtime = Runtime()
        expected = np.arange(120, dtype=np.uint8).reshape(3, 4, 10)
        with cp.cuda.Stream(non_blocking=True) as stream, ExitStack() as owners:
            pool = cp.cuda.MemoryAsyncPool()
            owners.callback(pool.free_all_blocks)
            with cp.cuda.using_allocator(pool.malloc):
                pool_source = cp.asarray(expected)
                pool_destination = cp.empty_like(pool_source)
            memory = [owners.enter_context(VirtualMemory(
                cp, stream, mappings=((0, 1), (1, 1)))) for _ in range(2)]
            pitch = memory[0].granularity
            vmm_arrays = [m.array((3, 4, 10), np.uint8, strides=(10, pitch // 3, 1))
                          for m in memory]
            vmm_arrays[0][...] = cp.asarray(expected)
            prepared = owners.enter_context(cugeo.raster.cuda.CudaLayoutCopy(
                expected.shape, expected.dtype, context=runtime.context))
            for source, destination, route in (
                (pool_source, pool_destination, "cuda-direct-bsq"),
                (vmm_arrays[0], vmm_arrays[1], "cuda-generic-strided"),
            ):
                with self.subTest(route=route), prepared.enqueue(
                    source, out=destination, stream=stream) as execution:
                    self.assertEqual(execution.wait().receipt.path, route)
                    np.testing.assert_array_equal(cp.asnumpy(destination), expected)
            del pool_source, pool_destination

    def test_live_conversion_retention_concurrency_and_early_close(self) -> None:
        runtime = Runtime()
        stream = runtime.stream()
        second_stream = runtime.stream()
        source = DeviceArray(runtime, (3, 2, 2), (1, 6, 3), 12)
        destination = DeviceArray(runtime, (3, 2, 2), (4, 2, 1), 12)
        readback = DeviceArray(runtime, (3, 2, 2), (1, 6, 3), 12)
        original = bytes([1, 11, 21, 2, 12, 22, 3, 13, 23, 4, 14, 24])
        source.upload(original)
        expected = bytes([1, 2, 3, 4, 11, 12, 13, 14, 21, 22, 23, 24])
        prepared = cugeo.raster.cuda.CudaLayoutCopy(
            (3, 2, 2), np.uint8, context=runtime.context
        )
        concurrent = cugeo.raster.cuda.CudaLayoutCopy(
            (3, 2, 2), np.uint8, context=runtime.context
        )

        producer_zero = DeviceArray(
            runtime, (3, 2, 2), (1, 6, 3), 12, producer_stream=0
        )
        with self.assertRaisesRegex(ValueError, "stream 0"):
            prepared.enqueue(
                producer_zero,


                out=destination,
                stream=int(stream.value or 0),
            )

        execution = prepared.enqueue(
            source,


            out=destination,
            stream=int(stream.value or 0),
        )
        result = execution.wait()
        self.assertIs(result.array, destination)
        self.assertEqual(destination.download(), expected)

        read_after_completion = concurrent.enqueue(
            destination,


            out=readback,
            stream=int(second_stream.value or 0),
        )
        read_after_completion.wait()
        self.assertEqual(readback.download(), original)
        read_after_completion.close()

        write_after_completion = concurrent.enqueue(
            readback,


            out=source,
            stream=int(second_stream.value or 0),
        )
        write_after_completion.wait()
        self.assertEqual(source.download(), original)
        write_after_completion.close()
        execution.close()

        repeated = prepared.enqueue(
            source,


            out=destination,
            stream=int(stream.value or 0),
        )
        repeated.close()

        allocation = prepared.allocate_bip(
            row_pitch_alignment_bytes=16, capacity_bytes=32
        )
        direct = prepared.enqueue(
            source,


            out=allocation,
            stream=int(stream.value or 0),
        )
        with self.assertRaisesRegex(cugeo.raster.CugeoRasterError, "in-flight"):
            allocation.close()
        direct.wait()
        with self.assertRaises(cugeo.raster.CugeoRasterError):
            allocation.close()
        direct.close()
        allocation.close()

        prepared.close()
        concurrent.close()
        producer_zero.close()
        source.close()
        destination.close()
        readback.close()
        runtime._check(runtime.runtime.cudaStreamDestroy(stream), "cudaStreamDestroy")
        runtime._check(
            runtime.runtime.cudaStreamDestroy(second_stream), "cudaStreamDestroy"
        )


if __name__ == "__main__":
    unittest.main()
