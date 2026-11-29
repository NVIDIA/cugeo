# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cugeo.raster.windows import Window as _WindowValue

import ctypes as ct
from contextlib import ExitStack
import hashlib
import json
import os
import pathlib
import unittest

import numpy as np

import cugeo.raster
from cugeo.raster.lowlevel import RasterSource

from python_tests.test_device_read_gpu import (
    _CallerChain, _DeviceArray, _Stream, FIXTURE, FROZEN_ORACLE_SHA256,
)


RUN_GPU = os.environ.get("CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU") == "1"
DATA = pathlib.Path(__file__).parents[1] / "tests/data/nvtiff_c1"
ORACLE = json.loads((DATA / "oracle_windows_v1.json").read_text())
SENTINEL = 0xA5


class _C1DeviceArray:
    def __init__(self, cuda, stream, width, height, pitch=None):
        self._cuda = cuda
        self._stream = stream
        cuda.cudaStreamSynchronize.argtypes = [ct.c_void_p]
        cuda.cudaStreamSynchronize.restype = ct.c_int
        self.width = width
        self.height = height
        self.pitch = width * 2 if pitch is None else pitch
        self.extent_bytes = self.pitch * height
        pointer = ct.c_void_p()
        if cuda.cudaMalloc(ct.byref(pointer), self.extent_bytes) != 0:
            raise RuntimeError("cudaMalloc failed")
        self.pointer = pointer.value
        if cuda.cudaMemset(pointer, SENTINEL, self.extent_bytes) != 0:
            raise RuntimeError("cudaMemset failed")
        if cuda.cudaDeviceSynchronize() != 0:
            raise RuntimeError("cudaDeviceSynchronize failed")
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": (height, width),
            "typestr": "<u2",
            "data": (self.pointer, False),
            "strides": (self.pitch, 2),
            "stream": stream.ptr,
        }

    def raw(self):
        # docs/array-contract.md: host consumers must join the selected stream.
        if self._cuda.cudaStreamSynchronize(ct.c_void_p(self._stream.ptr)) != 0:
            raise RuntimeError("cudaStreamSynchronize failed")
        storage = (ct.c_ubyte * self.extent_bytes)()
        if self._cuda.cudaMemcpy(storage, ct.c_void_p(self.pointer), self.extent_bytes, 2):
            raise RuntimeError("cudaMemcpy device-to-host failed")
        return bytes(storage)

    def pixels(self):
        raw = self.raw()
        for row in range(self.height):
            padding = raw[row * self.pitch + self.width * 2 : (row + 1) * self.pitch]
            if padding != bytes([SENTINEL]) * len(padding):
                raise AssertionError("nvTIFF modified destination row padding")
        view = np.ndarray(
            (self.height, self.width), dtype="<u2", buffer=raw, strides=(self.pitch, 2)
        )
        return view.copy()

    def untouched(self):
        return self.raw() == bytes([SENTINEL]) * self.extent_bytes

    def close(self):
        if self.pointer:
            if self._cuda.cudaFree(ct.c_void_p(self.pointer)) != 0:
                raise RuntimeError("cudaFree failed")
            self.pointer = 0


def _digest(values):
    return hashlib.sha256(values.astype("<u2", copy=False).tobytes(order="C")).hexdigest()


class _GpuTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cuda = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDART", "libcudart.so"))
        cls.driver = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDA_DRIVER", "libcuda.so.1"))
        for name, argtypes in {
            "cudaSetDevice": [ct.c_int],
            "cudaStreamCreateWithFlags": [ct.POINTER(ct.c_void_p), ct.c_uint],
            "cudaStreamDestroy": [ct.c_void_p],
            "cudaMalloc": [ct.POINTER(ct.c_void_p), ct.c_size_t],
            "cudaMemset": [ct.c_void_p, ct.c_int, ct.c_size_t],
            "cudaMemcpy": [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int],
            "cudaFree": [ct.c_void_p],
            "cudaDeviceSynchronize": [],
        }.items():
            getattr(cls.cuda, name).argtypes = argtypes
            getattr(cls.cuda, name).restype = ct.c_int
        for name, argtypes in {
            "cuCtxGetCurrent": [ct.POINTER(ct.c_void_p)],
            "cuCtxSetCurrent": [ct.c_void_p],
            "cuCtxCreate_v2": [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int],
            "cuCtxPopCurrent_v2": [ct.POINTER(ct.c_void_p)],
            "cuCtxDestroy_v2": [ct.c_void_p],
        }.items():
            getattr(cls.driver, name).argtypes = argtypes
            getattr(cls.driver, name).restype = ct.c_int

    def setUp(self):
        self.assertEqual(self.cuda.cudaSetDevice(0), 0)
        context = ct.c_void_p()
        self.assertEqual(self.driver.cuCtxGetCurrent(ct.byref(context)), 0)
        self.assertTrue(context.value)
        self.context = context.value

    def _own(self, owner):
        self.addCleanup(owner.close)
        return owner

    def _stream(self):
        return self._own(_Stream(self.cuda))

    def _array(self, stream, width, height, pitch=None):
        return self._own(_C1DeviceArray(self.cuda, stream, width, height, pitch))


@unittest.skipUnless(
    RUN_GPU,
    "set CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU=1 with a visible GPU/nvTIFF build",
)
class NvTiffC1GpuTests(_GpuTestCase):
    def test_ordinary_reader_matches_frozen_gdal_windows_tight_and_pitched(self):
        stream = self._stream()
        for name, fixture in ORACLE["fixtures"].items():
            path = DATA / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), fixture["sha256"])
            with cugeo.raster.open(path) as dataset:
                for label, expected in fixture["windows"].items():
                    x, y, width, height = expected["window"]
                    for pitch in (None, width * 2 + 34):
                        with self.subTest(fixture=name, window=label, pitch=pitch):
                            output = self._array(stream, width, height, pitch)
                            actual, receipt = dataset.read(
                                indexes=1,
                                window=cugeo.raster.windows.Window(x, y, width, height),
                                out=output,
                                stream=stream,
                                return_receipt=True,
                            )
                            self.assertIs(actual, output)
                            self.assertEqual(_digest(output.pixels()), expected["sha256"])
                            self.assertEqual(
                                receipt.route,
                                "direct-nvtiff" if (x, y, width, height) ==
                                (0, 0, dataset.width, dataset.height) else "native-tiff+cuda-masks",
                            )
                            self.assertEqual(receipt.codec, "nvtiff")
                            self.assertEqual(receipt.output_residency, "cuda-device")
                            self.assertFalse(receipt.fallback)

    def test_repeated_ordinary_reads_reuse_one_dataset(self):
        stream = self._stream()
        expected = ORACLE["fixtures"]["deflate_tile256_p2.tif"]["windows"]["tile_crossing_roi"]
        x, y, width, height = expected["window"]
        with cugeo.raster.open(DATA / "deflate_tile256_p2.tif") as dataset:
            for _ in range(4):
                output = self._array(stream, width, height)
                dataset.read(
                    indexes=1,
                    window=cugeo.raster.windows.Window(x, y, width, height),
                    out=output,
                    stream=stream, return_receipt=True,
                )
                self.assertEqual(_digest(output.pixels()), expected["sha256"])

    def test_preflight_rejections_leave_destination_untouched(self):
        stream = self._stream()
        with cugeo.raster.open(DATA / "deflate_tile16_p2.tif") as dataset:
            output = self._array(stream, 8, 8)
            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                dataset.read(indexes=1, window=cugeo.raster.windows.Window(.25, 0, 9, 8),
                    resampling=cugeo.raster.enums.Resampling.bilinear, out=output, stream=stream)
            self.assertEqual(caught.exception.code, 2)
            self.assertTrue(output.untouched())
            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                dataset.read(indexes=1, window=cugeo.raster.windows.Window(0, .25, 8, 9),
                    resampling=cugeo.raster.enums.Resampling.bilinear, out=output, stream=stream)
            self.assertEqual(caught.exception.code, 2)
            self.assertTrue(output.untouched())
            expected = ORACLE["fixtures"]["deflate_tile16_p2.tif"]["windows"]["odd_roi"]
            x, y, width, height = expected["window"]
            output = self._array(stream, width, height, width * 2 + 34)
            actual, receipt = dataset.read(
                indexes=1, window=cugeo.raster.windows.Window(x, y, width, height),
                out=output, stream=0, return_receipt=True,
            )
            self.assertIs(actual, output)
            self.assertEqual(_digest(output.pixels()), expected["sha256"])
            self.assertEqual(receipt.route, "native-tiff+cuda-masks")
            self.assertEqual(receipt.codec, "nvtiff")
            self.assertEqual(receipt.output_residency, "cuda-device")
            self.assertFalse(receipt.fallback)
        with cugeo.raster.open(DATA / "deflate_tile16_p2_miniswhite.tif") as dataset:
            output = self._array(stream, 8, 8)
            with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                dataset.read(indexes=1, window=_WindowValue(0, 0, 8, 8),
                             out=output, stream=stream)
            self.assertEqual(caught.exception.code, 2)
            self.assertTrue(output.untouched())
        for name in (
            "deflate_tile16_p1.tif",
            "lzw_tile16_p2.tif",
            "deflate_tile16_p2_miniswhite.tif",
        ):
            with self.subTest(fixture=name):
                output = self._array(stream, 8, 8)
                with self.assertRaises(cugeo.raster.UnsupportedError) as caught:
                    RasterSource(DATA / name).read_device_into_nvtiff(
                        output, stream=stream.ptr, window=_WindowValue(0, 0, 8, 8)
                    )
                self.assertEqual(caught.exception.code, 2)
                self.assertTrue(output.untouched())

    def test_route_remains_exact_after_a_corrupt_tile(self):
        stream = self._stream()
        with cugeo.raster.open(DATA / "deflate_tile16_p2_corrupt.tif") as dataset:
            output = self._array(stream, 32, 16)
            try:
                dataset.read(
                    indexes=1, window=cugeo.raster.windows.Window(0, 0, 32, 16), out=output, stream=stream
                )
            except cugeo.raster.CugeoRasterError:
                pass
        expected = ORACLE["fixtures"]["deflate_tile16_p2.tif"]["windows"]["full"]
        with cugeo.raster.open(DATA / "deflate_tile16_p2.tif") as dataset:
            output = self._array(stream, 83, 71)
            dataset.read(indexes=1, out=output, stream=stream)
            self.assertEqual(_digest(output.pixels()), expected["sha256"])

    def test_prepared_reuse_one_in_flight_and_concurrent_owners(self):
        first_stream = self._stream()
        second_stream = self._stream()
        windows = ORACLE["fixtures"]["deflate_tile256_p2.tif"]["windows"]
        source = RasterSource(DATA / "deflate_tile256_p2.tif")
        first = self._own(source.prepare_nvtiff(stream=first_stream.ptr))
        second = self._own(source.prepare_nvtiff(stream=second_stream.ptr))
        for label, expected in windows.items():
            x, y, width, height = expected["window"]
            with self.subTest(window=label):
                left = self._array(first_stream, width, height, width * 2 + 6)
                right = self._array(second_stream, width, height)
                window = _WindowValue(x, y, width, height)
                with ExitStack() as executions:
                    left_execution = executions.enter_context(first.decode_into(left, window=window))
                    blocked = self._array(first_stream, width, height)
                    with self.assertRaises(cugeo.raster.CugeoRasterError) as caught:
                        with first.decode_into(blocked, window=window):
                            pass
                    self.assertEqual(caught.exception.code, 7)
                    right_execution = executions.enter_context(second.decode_into(right, window=window))
                    left_execution.wait()
                    right_execution.wait()
                self.assertTrue(blocked.untouched())
                self.assertEqual(_digest(left.pixels()), expected["sha256"])
                self.assertEqual(_digest(right.pixels()), expected["sha256"])
                retry = self._array(first_stream, width, height)
                with first.decode_into(retry, window=window) as execution:
                    execution.wait()
                self.assertEqual(_digest(retry.pixels()), expected["sha256"])

    def test_scalar_prepared_caller_ordering_and_stream_lifetime(self):
        # On-demand GPU tier via tools/test-gpu.sh. Frozen GDAL 3.8.4 pixels
        # check both caller dependencies without a decode wait before consume.
        from cugeo.raster.io import nvtiff
        original = self.context
        context = ct.c_void_p()
        self.assertEqual(self.driver.cuCtxCreate_v2(ct.byref(context), 0, 0), 0)
        self.context = context.value

        def restore():
            self.assertEqual(self.driver.cuCtxDestroy_v2(context), 0)
            self.assertEqual(self.driver.cuCtxSetCurrent(ct.c_void_p(original)), 0)
            self.context = original

        self.addCleanup(restore)
        # Async resources prevent SDK cudaMalloc from supplying an implicit barrier.
        resources = tuple(self._own(cugeo.raster.cuda.MemoryResource.cuda_async_pool(
            cuda_context=self.context, device_ordinal=0, capacity_bytes=256 << 20,
            record_capacity=1024, residency=residency,
        )) for residency in ("cuda-device", "pinned-host"))
        nvtiff.configure_default_pool(device_resource=resources[0], pinned_resource=resources[1], slots=1)
        self.addCleanup(nvtiff.shutdown_default_pool)
        c1 = ORACLE["fixtures"]["deflate_tile256_p2.tif"]["windows"]["full"]
        c3_window = next(iter(FROZEN_ORACLE_SHA256))
        for bands, path, window, digest in (
            (1, DATA / "deflate_tile256_p2.tif", tuple(c1["window"]), c1["sha256"]),
            (3, FIXTURE, c3_window, FROZEN_ORACLE_SHA256[c3_window]),
        ):
            for reuse in (False, True):
                with self.subTest(bands=bands, prepared=reuse):
                    stream = self._stream()
                    x, y, width, height = window
                    output = (self._array(stream, width, height, width * 2 + 34)
                              if bands == 1 else self._own(_DeviceArray(
                                  self.cuda, stream, window, width * 6 + 34)))
                    source = RasterSource(path)
                    prepared = self._own(source.prepare_nvtiff(stream=stream.ptr)) if reuse else None
                    chain = _CallerChain(self, stream, output)
                    chain.produce()
                    execution = self._own(
                        prepared.decode_into(output, window=cugeo.raster.windows.Window(*window)) if reuse else
                        source.read_device_into_nvtiff(output, stream=stream.ptr, window=cugeo.raster.windows.Window(*window))
                    )
                    raw = chain.consume()
                    if prepared:
                        prepared.close()
                    execution.wait()
                    stream.close()
                    execution.close()
                    pixels = np.ndarray((height, width, bands), dtype="<u2", buffer=raw,
                                        strides=(output.pitch, bands * 2, 2))
                    self.assertEqual(_digest(pixels), digest)
                    for row in range(height):
                        padding = raw[row * output.pitch + width * bands * 2:(row + 1) * output.pitch]
                        self.assertEqual(padding, b"\xa5" * len(padding))

    def test_execution_outlives_prepared_close(self):
        stream = self._stream()
        expected = ORACLE["fixtures"]["deflate_tile16_p2.tif"]["windows"]["odd_roi"]
        x, y, width, height = expected["window"]
        prepared = RasterSource(DATA / "deflate_tile16_p2.tif").prepare_nvtiff(stream=stream.ptr)
        output = self._array(stream, width, height)
        execution = self._own(prepared.decode_into(output, window=_WindowValue(x, y, width, height)))
        prepared.close()
        execution.wait()
        execution.close()
        self.assertEqual(_digest(output.pixels()), expected["sha256"])

    def test_prepared_context_mismatch_is_rejected_without_mutation(self):
        stream = self._stream()
        prepared = self._own(
            RasterSource(DATA / "deflate_tile16_p2.tif").prepare_nvtiff(stream=stream.ptr)
        )
        output = self._array(stream, 8, 8)
        other = ct.c_void_p()
        self.assertEqual(self.driver.cuCtxCreate_v2(ct.byref(other), 0, 0), 0)
        popped = ct.c_void_p()
        self.assertEqual(self.driver.cuCtxPopCurrent_v2(ct.byref(popped)), 0)
        self.assertEqual(popped.value, other.value)
        try:
            self.assertEqual(self.driver.cuCtxSetCurrent(other), 0)
            with self.assertRaises(cugeo.raster.CugeoRasterError):
                prepared.decode_into(output, window=_WindowValue(0, 0, 8, 8))
        finally:
            self.assertEqual(self.driver.cuCtxSetCurrent(ct.c_void_p(self.context)), 0)
            self.assertEqual(self.driver.cuCtxDestroy_v2(other), 0)
        self.assertTrue(output.untouched())


if __name__ == "__main__":
    unittest.main()
